"""Run DJI preprocessing and full-gallery retrieval with two heading maps."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    # Avoid loading a second OpenMP runtime through Conda's NumPy/MKL.
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / 'training'))
from models.tile_transformer import TileTransformerEncoder
from retrieval_case_maps_ortho import gps, azimuth, haversine, ortho_background


def prepare(images, out, config, legacy, device):
    from pipeline.preprocessing import read_metadata, dewarp, crop_to_vfov
    seg = config["segmentation"]
    sys.path.insert(0, str((legacy / seg["source_dir"]).resolve()))
    from infer_location import IMAGE_SIZE, LocationImages, save_prediction
    from pipeline.segmentation import load_configured_model

    vfov = float(config["target_vfov_deg"])
    if not 0 < vfov < 180:
        raise ValueError("Invalid target_vfov_deg")
    exiftool = config["exiftool"]
    if (legacy / exiftool).is_file():
        exiftool = str(legacy / exiftool)
    items = []
    for image in tqdm(images, desc="DJI dewarp and VFOV"):
        folder = out / image.stem
        folder.mkdir()
        info = read_metadata(image, exiftool)
        rgb, intrinsics = dewarp(image, folder / "dewarped.png", info)
        cropped = folder / f"rgb_{vfov:g}vfov.png"
        crop_to_vfov(rgb, intrinsics, vfov, cropped, info)
        (folder / "camera.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        items.append((image, folder, info, cropped, folder / "rgb_semantic.png"))

    model, _ = load_configured_model((legacy / seg["checkpoint"]).resolve(strict=True), device)
    sources = [item[3] for item in items]
    loader = DataLoader(LocationImages(sources, IMAGE_SIZE), batch_size=4,
                        pin_memory=device.type == "cuda")
    for pixels, indices in tqdm(loader, desc="Segment RGB"):
        logits = model(pixel_values=pixels.to(device)).logits
        labels = F.interpolate(logits, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                               align_corners=False).argmax(dim=1).cpu().numpy()
        for i, label in zip(indices.tolist(), labels):
            save_prediction(label.astype("uint8"), sources[i], items[i][4],
                            "color", seg.get("full_size", False))
    return items


def gallery_manifest(gallery, checkpoint):
    path = gallery / "embedding_run.json"
    if not path.is_file():
        print("No gallery manifest. Make sure the query checkpoint matches the gallery.", flush=True)
        return {}
    meta = json.loads(path.read_text(encoding="utf-8"))
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if meta["checkpoint_sha256"] != digest:
        raise ValueError("Query checkpoint does not match the embedding gallery.")
    return meta


def encode_queries(items, checkpoint, device, meta):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt.get("cfg", {})
    model = TileTransformerEncoder(
        embed_dim=int(cfg.get("embed_dim", 512)), num_layers=int(cfg.get("num_layers", 4)),
        num_heads=int(cfg.get("num_heads", 8)), out_dim=int(cfg.get("out_dim", 512)),
        max_tokens=int(cfg.get("max_tokens", 4096)),
    )
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device, memory_format=torch.channels_last).eval()
    size = tuple(reversed(cfg.get("image_size", (1024, 1024))))
    rows = []
    amp = device.type == "cuda" and meta.get("amp", False)
    for _, _, _, _, mask in tqdm(items, desc="Embed queries"):
        with Image.open(mask) as image:
            mask_rgb = image.convert("RGB")
            if mask_rgb.size != size:
                mask_rgb = mask_rgb.resize(size, Image.Resampling.NEAREST)
            pixels = to_tensor(mask_rgb).unsqueeze(0).to(device, memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, enabled=amp):
            embedding = model(pixels)
        rows.append(F.normalize(embedding.float(), dim=1))
    return torch.cat(rows)


def search(shards, queries, k=100):
    """Scan every gallery vector once, retaining the best k per query."""
    best = [[] for _ in queries]
    for shard in tqdm(shards, desc="Search gallery", unit="cell"):
        data = torch.load(shard, map_location="cpu", weights_only=True)
        matrix = data["embeddings"]
        names = data.get("relative_paths", data["filenames"])
        folder = str(data.get("folder", shard.stem))
        if matrix.ndim != 2 or matrix.shape != (len(names), queries.shape[1]):
            raise ValueError(f"Embedding shape or path count mismatch in {shard}")
        for offset in range(0, len(names), 32768):
            vectors = F.normalize(matrix[offset:offset+32768].to(queries.device, torch.float32), dim=1)
            scores, indices = (queries @ vectors.T).topk(min(k, len(vectors)), dim=1)
            for dst, vals, ids in zip(best, scores.tolist(), indices.tolist()):
                dst.extend((max(-1., min(1., score)), folder, names[offset+i])
                           for score, i in zip(vals, ids))
                dst.sort(key=lambda hit: -hit[0])
                del dst[k:]
    if not best[0]:
        raise ValueError("No vectors in the embedding gallery")
    return best


def match_records(matches, lat, lon):
    rows = []
    for rank, (score, folder, path) in enumerate(matches, 1):
        mlat, mlon = gps(path)
        rows.append(dict(rank=rank, cosine=score, folder=folder, relative_path=path,
                         latitude=mlat, longitude=mlon, azimuth_deg=azimuth(path),
                         distance_m=haversine(lat, lon, mlat, mlon),
                         east_m=None if mlon is None else (mlon-lon)*111320*math.cos(math.radians(lat)),
                         north_m=None if mlat is None else (mlat-lat)*111320))
    return rows


COLORS = LinearSegmentedColormap.from_list("cosine", ["#e31a1c", "#ffba08", "#7cff00"])


def draw_map(dest, image, rows, lat, lon, yaw, half, cache, ortho=True):
    fig, (ax, inset) = plt.subplots(1, 2, figsize=(12, 9), width_ratios=(4, 1), layout="constrained")
    try:
        if ortho:
            ortho_background(ax, lat, lon, half, 19 if half == 150 else 15, cache)
        else:
            ax.set_facecolor("#ebedf0")
        norm = Normalize(min(r["cosine"] for r in rows), max(r["cosine"] for r in rows))
        length = half * .10

        def arrow(x, y, heading, color):
            angle = math.radians(heading)
            ax.annotate("", (x+length*math.sin(angle), y+length*math.cos(angle)), xytext=(x,y),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6), zorder=4)

        visible = 0
        for row in reversed(rows):
            x, y = row["east_m"], row["north_m"]
            if x is None or y is None or abs(x) > half or abs(y) > half:
                continue
            visible += 1
            color = COLORS(.5 if norm.vmin == norm.vmax else norm(row["cosine"]))
            ax.scatter(x, y, s=22, color=color, edgecolors="black", linewidths=.6, zorder=3)
            if row["azimuth_deg"] is not None:
                arrow(x, y, row["azimuth_deg"], color)

        ax.scatter(0, 0, marker="*", color="cyan", edgecolor="black", s=170, zorder=5, label="Query")
        if yaw is not None:
            arrow(0, 0, yaw, "cyan")
        ax.set(xlim=(-half,half), ylim=(-half,half), aspect="equal",
               xlabel="East of query (m)", ylabel="North of query (m)",
               title=f"{image.stem} | ±{half} m | {visible}/{len(rows)} matches in view")
        ax.grid(alpha=.22)
        ax.legend(loc="lower left")
        if norm.vmin == norm.vmax:
            ax.text(.99,.01,f"All cosine scores = {norm.vmin:.6f}",ha="right",va="bottom",
                    transform=ax.transAxes,bbox=dict(facecolor="white",alpha=.85))
        else:
            fig.colorbar(ScalarMappable(norm=norm,cmap=COLORS), ax=ax, label="Cosine similarity")
        inset.set_title("Input RGB")
        with Image.open(image) as rgb:
            thumb = ImageOps.exif_transpose(rgb).convert("RGB")
            thumb.thumbnail((600,400))
            inset.imshow(thumb)
        inset.set_axis_off()
        if ortho:
            fig.text(.01,.005,"Imagery: Esri World Imagery",fontsize=7)
        fig.savefig(dest,dpi=170)
    finally:
        plt.close(fig)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--gallery-image-dir", type=Path, help="Image tree matching the embedding gallery; auto-detected if omitted")
    parser.add_argument("--no-report", action="store_true", help="Skip the top-10 PDF")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--legacy-dir", type=Path, default=HERE.parents[1] / "test-pipeline")
    parser.add_argument("--config", type=Path, help="Defaults to config.json in the legacy pipeline")
    parser.add_argument("--device", choices=("auto","cuda","cpu"), default="auto")
    parser.add_argument("--no-ortho", action="store_true", help="Draw maps without an online basemap")
    args = parser.parse_args()
    case = args.case_dir.resolve(strict=True)
    gallery = args.embedding_dir.resolve(strict=True)
    legacy = args.legacy_dir.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    out = args.output_dir.resolve()
    if out.is_relative_to(case) or out.is_relative_to(gallery):
        parser.error("Choose an output directory outside the images and embedding gallery")
    images = sorted(p for p in case.iterdir() if p.is_file() and p.suffix.lower() in {".jpg",".jpeg",".png"})
    shards = sorted(p for p in gallery.rglob("*.pt") if p.is_file())
    if not images or not shards:
        parser.error("Expected input images and .pt embedding files")
    if len({p.stem.casefold() for p in images}) != len(images):
        parser.error("Input image stems must be unique")
    meta = gallery_manifest(gallery, checkpoint)
    config = json.loads((args.config or legacy / "config.json").read_text(encoding="utf-8"))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    gallery_images = None
    if not args.no_report:
        source = args.gallery_image_dir or meta.get("input") or config.get("database", {}).get("images_dir")
        if not source:
            parser.error("--gallery-image-dir is required when the gallery image root cannot be auto-detected")
        source = Path(source)
        if not args.gallery_image_dir and not source.is_absolute():
            source = legacy / source
        gallery_images = source.resolve()
        if not gallery_images.is_dir():
            parser.error(f"Gallery image root not found: {gallery_images}. Set --gallery-image-dir.")
        from top10_report import draw_report
    out.mkdir(parents=True, exist_ok=False)
    run_info = {
        "queries": [str(p) for p in images], "gallery": str(gallery),
        "shards": [p.relative_to(gallery).as_posix() for p in shards],
        "checkpoint": str(checkpoint), "gallery_manifest": meta,
        "gallery_images": str(gallery_images) if gallery_images is not None else None,
        "target_vfov_deg": config["target_vfov_deg"], "ortho": not args.no_ortho,
    }
    (out / "run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    print(f"Processing {len(images)} queries against {len(shards)} gallery shards on {device}", flush=True)
    items = prepare(images, out, config, legacy, device)
    queries = encode_queries(items, checkpoint, device, meta)
    all_matches = search(shards, queries)
    cache = {}
    for (image, folder, info, _, mask), matches in zip(items, all_matches):
        lat, lon = (float(info["position"][key]) for key in ("latitude", "longitude"))
        heading = info["orientation"].get("render_azimuth_deg")
        rows = match_records(matches, lat, lon)
        with (folder / "top100.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        if gallery_images is not None:
            draw_report(str(folder / "top10_report.pdf"), image, mask, gallery_images, rows, lat, lon, heading)
    map_dirs = {half: out / str(half) for half in (150, 2000)}
    for directory in map_dirs.values():
        directory.mkdir()
    digits = max(2, len(str(len(items))))
    for sequence, ((image, _, info, _, _), matches) in enumerate(zip(items, all_matches), 1):
        lat, lon = (float(info["position"][key]) for key in ("latitude", "longitude"))
        heading = info["orientation"].get("render_azimuth_deg")
        rows = match_records(matches, lat, lon)
        name = f"{sequence:0{digits}d}_{image.stem}.png"
        for half, directory in map_dirs.items():
            draw_map(directory / name, image, rows, lat, lon, heading, half, cache, not args.no_ortho)
    print(f"Saved outputs to {out}", flush=True)


if __name__ == "__main__":
    main()
