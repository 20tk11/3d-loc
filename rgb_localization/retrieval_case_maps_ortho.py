#!/usr/bin/env python3
"""Sequential case retrieval: top 100 across all embeddings, top 10 PDF, GPS arrow maps."""
import argparse
import csv
import io
import json
import math
import re
import tarfile
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.utils import ImageReader
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / 'training'))
from models.tile_transformer import TileTransformerEncoder

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}
GPS_RE = re.compile(r'lat(-?\d+(?:\.\d+)?)_lon(-?\d+(?:\.\d+)?)', re.I)
AZ_RE = re.compile(r'(?:azimut|azimuth|azim|azi|yaw|heading)[_=-]?(-?\d+(?:\.\d+)?)', re.I)
STEP_RE = re.compile(r'single_step(\d+)', re.I)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case-dir', required=True, help='Directory containing single_step000... images')
    p.add_argument('--embedding-dir', default='embeddings')
    p.add_argument('--image-dir', default='Kaunas-30')
    p.add_argument('--checkpoint', default='checkpoints/best.pt')
    p.add_argument('--output-dir', default=None, help='Default: results/<case-folder-name>')
    p.add_argument('--search-device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--top-k', type=int, default=100)
    p.add_argument('--pdf-top', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--max-images', type=int, default=None)
    p.add_argument('--map-size-m', type=float, default=200, help='Map side length in metres (default 200)')
    p.add_argument('--no-ortho', action='store_true', help='Disable satellite basemap (works offline)')
    p.add_argument('--ortho-zoom', type=int, default=19, help='Satellite tile zoom, default 19')
    return p.parse_args()


def gps(name):
    # Extract GPS ONLY from the image filename,
    # never from its parent directory.
    filename = Path(str(name).replace("\\", "/")).name

    m = GPS_RE.search(filename)

    return (
        (float(m.group(1)), float(m.group(2)))
        if m else (None, None)
    )


def azimuth(name):
    m = AZ_RE.search(str(name))
    return float(m.group(1)) % 360 if m else None


def haversine(a, b, c, d):
    if None in (a, b, c, d):
        return None
    p1, p2 = math.radians(a), math.radians(c)
    dp, dl = p2 - p1, math.radians(d - b)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 12742000 * math.asin(min(1, math.sqrt(x)))


def model_from_checkpoint(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt.get('cfg', {})
    if not isinstance(cfg, dict):
        cfg = vars(cfg) if hasattr(cfg, '__dict__') else {}
    model = TileTransformerEncoder(
        embed_dim=int(cfg.get('embed_dim', 512)),
        num_layers=int(cfg.get('num_layers', 4)),
        num_heads=int(cfg.get('num_heads', 8)),
        out_dim=int(cfg.get('out_dim', 512)),
        max_tokens=4096,
    )
    model.load_state_dict(ckpt['model_state'], strict=True)
    return model.to(device).eval()


def image_files(folder):
    files = [p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    def key(p):
        m = STEP_RE.search(p.name)
        return (int(m.group(1)) if m else 10**12, p.name.lower(), str(p))
    return sorted(files, key=key)


def read_image(path):
    with Image.open(path) as im:
        return im.convert('RGB').copy()


def image_tensor(im):
    return transforms.functional.to_tensor(im)



def load_database(paths):
    """Load embeddings and preserve their original directory/image paths."""
    matrices, locations = [], []

    for pt in tqdm(paths, desc='Load embedding database', unit='pt'):
        data = torch.load(pt, map_location='cpu', weights_only=False)

        embs = data['embeddings'].float()
        filenames = data['filenames']
        relative_paths = data.get('relative_paths', filenames)
        folder = str(data.get('folder', pt.stem))

        if embs.ndim != 2 or len(relative_paths) != embs.shape[0]:
            raise ValueError(f'Invalid embeddings/paths in {pt}')

        matrices.append(embs)

        for relative_path in relative_paths:
            # Preserve folder and image path
            member = (Path(folder) / str(relative_path)).as_posix()
            locations.append((folder, member))

    matrix = torch.cat(matrices, dim=0).contiguous()

    print(
        f'Database loaded: {matrix.shape[0]:,} vectors x '
        f'{matrix.shape[1]} dimensions, '
        f'{matrix.numel() * matrix.element_size() / (1024**3):.2f} GiB'
    )

    return matrix, locations



def scan_database(matrix, locations, device, k, q, chunk_size=250_000):
    """Exact cosine search; GPU copies chunks if DB is CPU-resident."""
    candidates = []
    for start in range(0, matrix.shape[0], chunk_size):
        block = matrix[start:start + chunk_size].to(device)
        sims = (q @ block.T).flatten()
        values, indices = torch.topk(sims, min(k, sims.numel()))
        candidates.extend((float(score), start + int(idx)) for score, idx in
                          zip(values.cpu().tolist(), indices.cpu().tolist()))
    top = sorted(candidates, key=lambda x: x[0], reverse=True)[:k]
    return [(score, idx, *locations[idx]) for score, idx in top], len(locations)


class ImageCache:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.index = {}

        print(f"Indexing images recursively in {self.folder} ...")

        for path in tqdm(self.folder.rglob('*'), desc='Index images'):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                relative = path.relative_to(self.folder).as_posix()

                # Match using relative path
                self.index[relative] = path

                # Also match using filename only
                self.index.setdefault(path.name, path)

        print(f"Indexed {len(self.index):,} image references")

    def image(self, tar_name, member):

        member = str(member).replace("\\", "/").removeprefix("./")

        if member in self.index:
            actual_path = self.index[member]

            print(f"[IMAGE EXACT MATCH] {member}")
            print(f"    Loaded from: {actual_path}")

            return read_image(actual_path)

        name = Path(member).name

        if name in self.index:
            actual_path = self.index[name]

            print(f"[WARNING: FILENAME-ONLY MATCH]")
            print(f"    Requested: {member}")
            print(f"    Loaded:    {actual_path}")

            return read_image(actual_path)

        print(f"[IMAGE NOT FOUND] {member}")

        raise FileNotFoundError(f"Image not found: {member}")

    def close(self):
        pass


def draw_fit(pdf, im, x, y, w, h):
    im = im.copy()
    im.thumbnail((900, 700))
    iw, ih = im.size
    s = min(w / iw, h / ih)
    dw, dh = iw * s, ih * s
    pdf.drawImage(ImageReader(im), x + (w - dw) / 2, y + (h - dh) / 2,
                  width=dw, height=dh)


def short(s, n=48):
    s = str(s)
    return s if len(s) <= n else '...' + s[-n + 3:]


def write_pdf(pdf_path, records, tar_dir, top_n):
    pw, ph = landscape(A3)
    pdf = canvas.Canvas(str(pdf_path), pagesize=(pw, ph))
    pdf.setTitle('Semantic retrieval: top matches')
    cache = ImageCache(tar_dir)
    try:
        for rec in tqdm(records, desc='Render PDF', unit='page'):
            query = rec['query']
            results = rec['matches'][:top_n]
            pdf.setFont('Helvetica-Bold', 15)
            pdf.drawString(25, ph - 30, f"Query {rec['index']:03d}: {short(query['name'], 110)}")
            pdf.setFont('Helvetica', 9)
            pdf.drawString(25, ph - 47,
                           f"GPS {query['lat']}, {query['lon']}  |  azimuth {query['azimuth']} deg  |  "
                           f"database {rec['database_embeddings']:,} embeddings")
            query_w = 300
            try:
                draw_fit(pdf, read_image(Path(query['path'])), 22, ph - 405, query_w, 320)
            except Exception as exc:
                pdf.drawString(25, ph - 90, f'Query image error: {short(exc)}')
            pdf.setFont('Helvetica-Bold', 12)
            pdf.drawString(25, ph - 420, 'QUERY')
            pdf.setFont('Helvetica', 8)
            pdf.drawString(25, ph - 435, short(query['name'], 52))
            left = 345
            cols, rows = 5, 2
            gap = 10
            cw = (pw - left - 22 - gap * (cols - 1)) / cols
            row_h = (ph - 105) / rows
            for j, r in enumerate(results):
                col, row = j % cols, j // cols
                x = left + col * (cw + gap)
                y = ph - 95 - (row + 1) * row_h
                img_y = y + 62
                try:
                    draw_fit(pdf, cache.image(r['tar'], r['member']), x, img_y, cw, row_h - 68)
                except Exception as exc:
                    pdf.setFont('Helvetica', 7)
                    pdf.drawString(x, img_y + 10, f'Image unavailable: {short(exc, 26)}')
                pdf.setFont('Helvetica-Bold', 9)
                pdf.drawString(x, y + 48, f"#{j+1}  cosine={r['cosine']:.6f}")
                pdf.setFont('Helvetica', 8)
                dist = 'N/A' if r['distance_m'] is None else f"{r['distance_m']:.1f} m"
                az = 'N/A' if r['azimuth'] is None else f"{r['azimuth']:.1f} deg"
                pdf.drawString(x, y + 35, f'GPS distance: {dist}  az: {az}')
                pdf.drawString(x, y + 22, f"lat={r['lat']} lon={r['lon']}")
                pdf.drawString(x, y + 9, short(r['member'], 29))
            pdf.showPage()
    finally:
        cache.close()
        pdf.save()


def ortho_background(ax, lat, lon, half, zoom, cache):
    """ESRI World Imagery tiles, drawn in query-centred local metre coordinates."""
    import requests
    from PIL import Image
    from io import BytesIO
    zoom = max(1, min(20, zoom))
    n = 2 ** zoom
    lat = max(-85.05112878, min(85.05112878, lat))
    def tilexy(la, lo):
        x = (lo + 180.0) / 360.0 * n
        y = (1.0 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2.0 * n
        return x, y
    # Approximate lat/lon bounds for the square. Tile edges are projected to local metres.
    lat_delta = (half + 30) / 111320
    lon_delta = (half + 30) / (111320 * math.cos(math.radians(lat)))
    x1, y1 = tilexy(lat + lat_delta, lon - lon_delta)
    x2, y2 = tilexy(lat - lat_delta, lon + lon_delta)
    xmin, xmax = int(math.floor(x1)), int(math.floor(x2))
    ymin, ymax = int(math.floor(y1)), int(math.floor(y2))
    if (xmax-xmin+1)*(ymax-ymin+1) > 100:
        raise RuntimeError('Too many satellite tiles; lower --ortho-zoom')
    url = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{}/{}/{}'
    for ty in range(ymin, ymax+1):
        for tx in range(xmin, xmax+1):
            key = (zoom, tx, ty)
            if key not in cache:
                resp = requests.get(url.format(zoom,ty,tx), timeout=12,
                                    headers={'User-Agent':'UAV-research-visualization/1.0'})
                resp.raise_for_status()
                cache[key] = Image.open(BytesIO(resp.content)).convert('RGB').copy()
            def merc_lon(x):
                return x / n * 360.0 - 180.0
            def merc_lat(y):
                return math.degrees(math.atan(math.sinh(math.pi * (1 - 2*y/n))))
            west, east = merc_lon(tx), merc_lon(tx+1)
            north, south = merc_lat(ty), merc_lat(ty+1)
            extent = [(west-lon)*111320*math.cos(math.radians(lat)),
                      (east-lon)*111320*math.cos(math.radians(lat)),
                      (south-lat)*111320, (north-lat)*111320]
            ax.imshow(cache[key], extent=extent, origin='upper', zorder=0, alpha=.82)

def get_map_center(rec):
    q = rec["query"]

    # Use query GPS when available
    if q["lat"] is not None and q["lon"] is not None:
        return q["lat"], q["lon"], True

    # Otherwise use first retrieved image with GPS
    for match in rec["matches"]:
        if match["lat"] is not None and match["lon"] is not None:
            return match["lat"], match["lon"], False

    return None, None, False

def write_map(path, rec, map_size_m, use_ortho=True, ortho_zoom=19, tile_cache=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    q = rec['query']
    matches = rec['matches']
    lat0, lon0, query_has_gps = get_map_center(rec)

    if lat0 is None or lon0 is None:
        print("WARNING: No GPS in query or retrieval results")
        return False
    def xy(lat, lon):
        return ((lon-lon0)*111320*math.cos(math.radians(lat0)), (lat-lat0)*111320)
    half = map_size_m/2 if map_size_m > 0 else 100
    inside = [(i, r, *xy(r['lat'],r['lon'])) for i,r in enumerate(matches)
              if r['lat'] is not None and r['lon'] is not None]
    visible = [(i,r,x,y) for i,r,x,y in inside if -half <= x <= half and -half <= y <= half]
    missing = len(matches)-len(inside)
    outside = len(inside)-len(visible)
    fig, (ax_q, ax_m) = plt.subplots(2,1,figsize=(12,15),dpi=170)
    tile_cache = tile_cache if tile_cache is not None else {}
    ortho_ok = False
    if use_ortho:
        try:
            for ax in (ax_q,ax_m):
                ortho_background(ax, lat0, lon0, half, ortho_zoom, tile_cache)
            ortho_ok = True
        except Exception as exc:
            print(f'WARNING: satellite imagery unavailable for {q["name"]}: {exc}; plain map used')
    def setup(ax):
        ax.set_xlim(-half,half)
        ax.set_ylim(-half,half)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('East / West from query (m)')
        ax.set_ylabel('North / South from query (m)')
        ax.grid(True,alpha=.3,color='white' if ortho_ok else 'gray',linewidth=.7)
        ax.tick_params(labelsize=9)
    setup(ax_q)
    setup(ax_m)
    arrow_len = max(4,min(9,half*.075))
    def arrow(ax,x,y,az,color,label=None,z=3):
        ax.scatter([x],[y],s=30,c=[color],edgecolors='black',linewidths=.5,zorder=z)
        if az is not None:
            rad=math.radians(az)
            dx,dy=arrow_len*math.sin(rad),arrow_len*math.cos(rad)
            ax.annotate('',xy=(x+dx,y+dy),xytext=(x,y),
                        arrowprops=dict(arrowstyle='-|>',color=color,lw=2.1,mutation_scale=15),zorder=z)
        if label:
            ax.annotate(label,(x,y),xytext=(5,5),textcoords='offset points',
                        fontsize=8,color='white' if ortho_ok else 'black',weight='bold',
                        bbox=dict(facecolor='black' if ortho_ok else 'white',alpha=.6,pad=1,edgecolor='none'),zorder=z+1)
    if query_has_gps:
        arrow(ax_q, 0, 0, q['azimuth'], '#1674ff', 'QUERY', z=20)
    else:
        arrow(ax_q, 0, 0, None, '#ff9900', 'TOP-1 GPS CENTER', z=20)
    ax_q.set_title(f"QUERY | {q['name']}\nGPS {lat0:.7f}, {lon0:.7f} | azimuth {q['azimuth']}",fontsize=10)
    # Render lower ranks first so best-ranked arrows remain visible.
    for i,r,x,y in reversed(visible):
        t=i/max(1,len(matches)-1)
        color=(.5+.5*t,1.-t,0.)
        arrow(ax_m,x,y,r['azimuth'],color,str(i+1) if i<10 else None,z=3+(len(matches)-i)/len(matches))
    ax_m.scatter([0],[0],marker='+',s=160,c='cyan',linewidths=2,zorder=30)
    ax_m.set_title(f'TOP {len(matches)} | visible {len(visible)} | outside 200 m area: {outside} | missing GPS: {missing}\n'
                   'Rank 1 = lime; last rank = red | cyan cross = query',fontsize=10)
    cmap=LinearSegmentedColormap.from_list('rank',[(.5,1,0),(1,0,0)])
    sm=ScalarMappable(norm=Normalize(vmin=1,vmax=max(2,len(matches))),cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm,ax=[ax_q,ax_m],shrink=.65,pad=.04,label='Similarity rank (1 = best)')
    fig.suptitle(f"Case retrieval - query {rec['index']:03d} | {map_size_m:g} x {map_size_m:g} m | "
                 f"{'ESRI World Imagery' if ortho_ok else 'No satellite background'}",fontsize=13,weight='bold')
    fig.subplots_adjust(left=.12,right=.83,top=.92,bottom=.06,hspace=.3)
    fig.savefig(path,bbox_inches='tight')
    plt.close(fig)
    return True

def write_large_map(path, rec, use_ortho=True, ortho_zoom=15, tile_cache=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable

    q = rec["query"]
    matches = rec["matches"]

    lat0, lon0, query_has_gps = get_map_center(rec)

    if lat0 is None or lon0 is None:
        print("WARNING: No GPS in query or retrieval results")
        return False

    half = 2500.0

    def xy(lat, lon):
        return (
            (lon - lon0) * 111320 * math.cos(math.radians(lat0)),
            (lat - lat0) * 111320
        )

    inside = [
        (i, r, *xy(r["lat"], r["lon"]))
        for i, r in enumerate(matches)
        if r["lat"] is not None and r["lon"] is not None
    ]

    visible = [
        (i, r, x, y)
        for i, r, x, y in inside
        if -half <= x <= half and -half <= y <= half
    ]

    # Large image, approximately 6000 x 6000 pixels
    fig, ax = plt.subplots(figsize=(30, 30), dpi=200)

    tile_cache = tile_cache if tile_cache is not None else {}
    ortho_ok = False

    if use_ortho:
        try:
            ortho_background(ax, lat0, lon0, half, ortho_zoom, tile_cache)
            ortho_ok = True
        except Exception as exc:
            print(f"WARNING: 5km satellite imagery unavailable: {exc}")

    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("East / West from query (m)")
    ax.set_ylabel("North / South from query (m)")
    ax.grid(True, alpha=0.25)

    # Fixed physical arrow length, not proportional to map size.
    # The original 200m map uses approximately 7.5m arrows.
    arrow_len = 7.5

    def arrow(x, y, az, color, label=None, z=3):
        ax.scatter(
            [x], [y],
            s=8,
            c=[color],
            edgecolors="black",
            linewidths=0.25,
            zorder=z
        )

        if az is not None:
            rad = math.radians(az)
            dx = arrow_len * math.sin(rad)
            dy = arrow_len * math.cos(rad)

            ax.annotate(
                "",
                xy=(x + dx, y + dy),
                xytext=(x, y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    lw=0.7,
                    mutation_scale=5
                ),
                zorder=z
            )

        if label:
            ax.annotate(
                label, (x, y),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=5,
                color="white" if ortho_ok else "black",
                bbox=dict(
                    facecolor="black" if ortho_ok else "white",
                    alpha=0.6,
                    pad=0.5,
                    edgecolor="none"
                ),
                zorder=z + 1
            )

    # Draw worst-ranked first, best-ranked last
    for i, r, x, y in reversed(visible):
        t = i / max(1, len(matches) - 1)
        color = (0.5 + 0.5 * t, 1.0 - t, 0.0)

        arrow(
            x, y,
            r["azimuth"],
            color,
            str(i + 1) if i < 10 else None,
            z=3 + (len(matches) - i) / len(matches)
        )

    # Query location
    if query_has_gps:
        arrow(0, 0, q["azimuth"], "#1674ff", "QUERY", z=20)
    else:
        arrow(0, 0, None, "#ff9900", "TOP-1 GPS CENTER", z=20)

    ax.scatter(
        [0], [0],
        marker="+",
        s=70,
        c="cyan",
        linewidths=1,
        zorder=30
    )

    ax.set_title(
        f"Query {rec['index']:03d} | 5 x 5 km | "
        f"Top {len(matches)} matches | "
        f"Visible {len(visible)} | "
        f"GPS {lat0:.7f}, {lon0:.7f}",
        fontsize=14
    )

    cmap = LinearSegmentedColormap.from_list(
        "rank", [(0.5, 1, 0), (1, 0, 0)]
    )

    sm = ScalarMappable(
        norm=Normalize(vmin=1, vmax=max(2, len(matches))),
        cmap=cmap
    )
    sm.set_array([])

    fig.colorbar(
        sm,
        ax=ax,
        shrink=0.6,
        pad=0.02,
        label="Similarity rank (1 = best)"
    )

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return True

def main():
    args = parse_args()
    case = Path(args.case_dir)
    if not case.is_dir():
        raise NotADirectoryError(case)
    files = image_files(case)
    if args.max_images is not None:
        files = files[:args.max_images]
    if not files:
        raise ValueError(f'No images found in {case}')
    if args.top_k < 1 or args.pdf_top < 1 or args.batch_size < 1:
        raise ValueError('top-k, pdf-top, batch-size must be positive')
    out = Path(args.output_dir) if args.output_dir else Path('results') / case.name

    maps_dir = out / 'maps'
    maps_5km_dir = out / 'maps_5km'

    top10_dir = out / 'top10_images'

    maps_dir.mkdir(parents=True, exist_ok=True)
    maps_5km_dir.mkdir(parents=True, exist_ok=True)
    top10_dir.mkdir(parents=True, exist_ok=True)

    db_files = sorted(Path(args.embedding_dir).glob('*.pt'))
    if not db_files:
        raise FileNotFoundError(f'No .pt embeddings found in {args.embedding_dir}')
    encoder_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    search_device = torch.device(args.search_device)
    if search_device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    model = model_from_checkpoint(args.checkpoint, encoder_device)
    database, locations = load_database(db_files)
    if args.search_device == 'cuda':
        try:
            database = F.normalize(database.to(search_device), p=2, dim=1)
            print('Entire database resident on GPU; no repeated PCIe transfers.')
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise RuntimeError('Database does not fit in GPU VRAM. Use --search-device cpu.')
    else:
        database = F.normalize(database, p=2, dim=1)
    print(f'Case: {case} | {len(files)} images | {len(db_files)} embedding files')
    print(f'Encoder: {encoder_device} | search: {search_device} | output: {out}')
    print('Searching all database embeddings for each query (includes exact matches).')
    records = []
    tile_cache = {}
    image_cache = ImageCache(Path(args.image_dir))
    with torch.inference_mode():
        for i, path in enumerate(tqdm(files, desc='Case images', unit='image'), 1):
            start = time.perf_counter()
            im = read_image(path)
            x = image_tensor(im).unsqueeze(0).to(encoder_device)
            vec = F.normalize(model(x).float(), dim=1)
            if search_device != encoder_device:
                vec = vec.to(search_device)
            if encoder_device.type == 'cuda':
                torch.cuda.synchronize()
            encode_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            best, db_size = scan_database(database, locations, search_device, args.top_k, vec)
            print(f"\n{'=' * 90}")
            print(f"QUERY: {path.name}")
            print(f"{'=' * 90}")

            for rank, (sim, db_index, folder, member) in enumerate(best[:10], 1):
                print(
                    f"#{rank:02d} | cosine={sim:.6f} | "
                    f"GPS={gps(member)} | "
                    f"azimuth={azimuth(member)}"
                )
                print(f"     folder: {folder}")
                print(f"     member: {member}")
            if search_device.type == 'cuda':
                torch.cuda.synchronize()
            search_ms = (time.perf_counter() - start) * 1000
            qlat, qlon = gps(path.name)
            qaz = azimuth(path.name)
            if qlat is None:
                print(f'WARNING: query GPS missing from filename: {path.name}')
            if qaz is None:
                print(f'WARNING: query azimuth missing from filename: {path.name}')
            matches = []
            for rank, (sim, db_index, tar, member) in enumerate(best, 1):
                lat, lon = gps(member)

                if lat is None or lon is None:
                    print(
                        f"WARNING: Image filename has no GPS: {member}"
                    )
                matches.append(dict(
                    rank=rank,
                    cosine=min(1.0, max(-1.0, sim)),
                    db_index=db_index,
                    tar=tar,
                    member=member,
                    lat=lat,
                    lon=lon,
                    azimuth=azimuth(member),
                    distance_m=haversine(qlat, qlon, lat, lon)
                ))
            rec = dict(index=i, query=dict(path=str(path), name=path.name, lat=qlat, lon=qlon, azimuth=qaz),
                       matches=matches, database_embeddings=db_size,
                       embedding_ms=round(encode_ms, 3), search_ms=round(search_ms, 3))
            records.append(rec)
            save_top_matches(
                rec,
                image_cache,
                top10_dir,
                query_embedding=vec,
                database=database,
                count=min(10, args.top_k)
            )
            map_file = maps_dir / f'{i:03d}_{path.stem}_arrows.png'

            write_map(
                map_file,
                rec,
                args.map_size_m,
                not args.no_ortho,
                args.ortho_zoom,
                tile_cache
            )

            # New high-resolution 5 x 5 km map
            large_map_file = maps_5km_dir / f'{i:03d}_{path.stem}_5km.png'

            write_large_map(
                large_map_file,
                rec,
                use_ortho=not args.no_ortho,
                ortho_zoom=15,
                tile_cache=tile_cache
            )
            print(f"[{i}/{len(files)}] {path.name}: encode={encode_ms:.1f}ms search={search_ms:.1f}ms top1={matches[0]['cosine']:.6f}")
    json_path = out / 'retrieval_top100.json'
    with json_path.open('w', encoding='utf-8') as f:
        json.dump(records, f, indent=2)
    csv_path = out / 'retrieval_top100.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query_index', 'query_file', 'rank', 'cosine', 'distance_m', 'lat', 'lon', 'azimuth',
                    'tar', 'member', 'embedding_ms', 'search_ms'])
        for rec in records:
            for r in rec['matches']:
                w.writerow([rec['index'], rec['query']['name'], r['rank'], r['cosine'], r['distance_m'],
                            r['lat'], r['lon'], r['azimuth'], r['tar'], r['member'],
                            rec['embedding_ms'], rec['search_ms']])
    pdf_path = out / 'retrieval_top10.pdf'
    write_pdf(pdf_path, records, Path(args.image_dir), min(args.pdf_top, args.top_k, 10))
    print(
        f"\nDone."
        f"\nPDF: {pdf_path}"
        f"\nCSV: {csv_path}"
        f"\nJSON: {json_path}"
        f"\n200m maps: {maps_dir}"
        f"\n5km maps: {maps_5km_dir}"
    )

def save_top_matches(rec, cache, root, query_embedding, database, count=10):
    """Save the actual retrieved database images, ordered by cosine rank."""
    query = rec['query']
    safe_stem = re.sub(r'[^A-Za-z0-9._-]+', '_', Path(query['name']).stem)
    query_dir = root / f"{rec['index']:03d}_{safe_stem}"
    query_dir.mkdir(parents=True, exist_ok=True)

    query_image = read_image(Path(query['path']))
    query_image.save(query_dir / 'query.png')

    # Save the normalized query embedding
    query_vector = query_embedding.detach().cpu().numpy().reshape(-1)

    np.save(query_dir / 'query_embedding.npy', query_vector)

    print(f"[QUERY EMBEDDING SAVED] shape={query_vector.shape}")

    manifest = {'query': query, 'matches': []}

    for result in rec['matches'][:count]:
        rank = result['rank']
        destination = query_dir / f"rank_{rank:02d}.png"
        entry = dict(result)

        # Save the exact normalized database embedding for this result
        db_index = result['db_index']

        embedding_vector = (
            database[db_index]
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        embedding_filename = f"rank_{rank:02d}_embedding.npy"

        np.save(query_dir / embedding_filename, embedding_vector)

        entry['embedding_file'] = embedding_filename
        entry['embedding_dimensions'] = int(embedding_vector.shape[0])

        print(
            f"[EMBEDDING SAVED] "
            f"rank={rank:02d} "
            f"db_index={db_index} "
            f"shape={embedding_vector.shape}"
        )

        try:
            image = cache.image(result['tar'], result['member'])
            image.save(destination)
            entry['saved_file'] = destination.name
            print(f"[TOP-10 SAVED] query={rec['index']:03d} rank={rank:02d}: {destination}")
        except (FileNotFoundError, OSError) as exc:
            entry['saved_file'] = None
            entry['save_error'] = str(exc)
            print(f"[WARNING] Cannot save query={rec['index']:03d} rank={rank}: {exc}")

        manifest['matches'].append(entry)

    (query_dir / 'matches.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8'
    )

    return query_dir

if __name__ == '__main__':
    main()

