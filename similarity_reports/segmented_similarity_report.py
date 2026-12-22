#!/usr/bin/env python3
"""Standalone PDF: segmented RGB vs saved top-10 matches and segmented 3D render.

Run from the project root (where models/ and checkpoints/ live):
  python segmented_similarity_report.py --query-dir "results/CASE/top10_images/001_QUERY"

Optional explicit paths: --segmented PATH --environment PATH --checkpoint PATH
Requires: torch torchvision pillow numpy scikit-image reportlab.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / 'training'))

import numpy as np
from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from skimage.metrics import structural_similarity


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--query-dir', type=Path, required=True, help='Existing top10_images/001_QUERY folder')
    p.add_argument('--segmented', type=Path, help='03_rgb_50vfov_segmented.png (auto-discovered if omitted)')
    p.add_argument('--environment', type=Path, help='Single environment image (legacy option)')
    p.add_argument('--environment-dir', type=Path, help='Directory containing ALL environment images to compare')
    p.add_argument('--checkpoint', type=Path, default=Path('checkpoints/2026-10-28 Ground Truth/best.pt'), help='Checkpoint used for retrieval')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--output', type=Path, help='Output PDF (default: QUERY_DIR/segmented_similarity_report.pdf)')
    return p.parse_args()


def find_image(query_dir, supplied, candidates, label):
    if supplied is not None:
        path = supplied.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'{label} not found: {path}')
        return path
    # Look in the query folder, case folder, and ancestor folders; do not recurse
    # into unrelated cases, to avoid silently comparing the wrong image.
    for directory in (query_dir, *query_dir.parents):
        for pattern in candidates:
            matches = sorted(p for p in directory.glob(pattern) if p.is_file())
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(f'Multiple {label} candidates in {directory}: {matches}; pass explicit path')
    raise FileNotFoundError(f'Could not locate {label}. Supply its path using the corresponding CLI option.')


def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB').copy()


def resolve_encoder_checkpoint(explicit):
    """Use the exact checkpoint path, without scanning other directories."""
    path = explicit.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    print(f'[CHECKPOINT] {path}')
    return path



def make_encoder(checkpoint, device):
    # Identical model configuration and preprocessing to retrieval_top10_with_embeddings.py.
    import torch
    from models.tile_transformer import TileTransformerEncoder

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
    # The supplied best.pt has keys: epoch, G, D, val.
    # Retrieval checkpoints may instead store model_state.
    if 'model_state' in ckpt:
        weights = ckpt['model_state']
    elif 'G' in ckpt:
        weights = ckpt['G']
        if isinstance(weights, torch.nn.Module):
            weights = weights.state_dict()
        elif isinstance(weights, dict):
            for nested_key in ('model_state', 'model_state_dict', 'state_dict'):
                if nested_key in weights and isinstance(weights[nested_key], dict):
                    weights = weights[nested_key]
                    break
    else:
        raise KeyError(f'No model weights found. Checkpoint keys: {list(ckpt)}')

    if not isinstance(weights, dict):
        raise TypeError(f'Checkpoint weights must be a state dict, got {type(weights).__name__}')
    if weights and all(str(k).startswith('module.') for k in weights):
        weights = {k.removeprefix('module.'): v for k, v in weights.items()}
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            'The G weights in checkpoints/best.pt do not match TileTransformerEncoder. '
            'The checkpoint was opened successfully, but its architecture must match '
            'the encoder that created the saved rank embeddings.\n' + str(exc)
        ) from exc
    return model.to(device).eval()


def encode(path, model, device):
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import to_tensor

    image = load_rgb(path)
    tensor = to_tensor(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        embedding = F.normalize(model(tensor).float(), p=2, dim=1)
    return embedding.squeeze(0).cpu().numpy().astype(np.float32)


def cosine(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f'Embedding dimension mismatch: {a.shape} vs {b.shape}')
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        raise ValueError('Zero-length embedding')
    return float(np.dot(a, b) / denom)


def ssim_rgb(reference, other):
    # Full-resolution SSIM in the reference image coordinate grid; no registration.
    if other.size != reference.size:
        other = other.resize(reference.size, Image.Resampling.BICUBIC)
    a = np.asarray(reference, dtype=np.uint8)
    b = np.asarray(other, dtype=np.uint8)
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def draw_image(pdf, image, x, y, width, height):
    # Downsample only for PDF layout, never for metric calculation.
    display = image.copy()
    display.thumbnail((1000, 800), Image.Resampling.LANCZOS)
    iw, ih = display.size
    scale = min(width / iw, height / ih)
    dw, dh = iw * scale, ih * scale
    pdf.drawImage(ImageReader(display), x + (width - dw) / 2,
                  y + (height - dh) / 2, width=dw, height=dh)


def render_pdf(output, reference, reference_path, rows, query_dir):
    pw, ph = landscape(A3)
    pdf = canvas.Canvas(str(output), pagesize=(pw, ph))
    pdf.setTitle('Segmented RGB: top 10 retrieval and environment comparisons')
    per_page = 4
    header = 100
    bottom = 32
    row_h = (ph - header - bottom) / per_page
    for i, item in enumerate(rows):
        pos = i % per_page
        if pos == 0:
            if i:
                pdf.showPage()
            pdf.setFont('Helvetica-Bold', 17)
            pdf.drawString(30, ph - 32, 'Segmented RGB similarity report')
            pdf.setFont('Helvetica', 10)
            pdf.drawString(30, ph - 52, f'Query folder: {query_dir.name[:125]}')
            pdf.drawString(30, ph - 68, f'Reference: {reference_path.name}')
            pdf.drawString(30, ph - 83, 'SSIM: RGB pixel structure after resizing match to reference size (no registration)')
        top = ph - header - pos * row_h
        image_y = top - row_h + 28
        image_h = row_h - 52
        pdf.setFont('Helvetica-Bold', 11)
        pdf.drawString(34, top - 12, '03 RGB segmented (reference)')
        label = item['label']
        if len(label) > 48:
            label = label[:45] + '...'
        pdf.drawString(330, top - 12, label)
        draw_image(pdf, reference, 34, image_y, 270, image_h)
        draw_image(pdf, item['image'], 330, image_y, 270, image_h)
        pdf.setFont('Helvetica-Bold', 14)
        pdf.drawString(630, top - 58, f"Cosine: {item['cosine_similarity']:.6f}")
        pdf.drawString(630, top - 87, f"SSIM: {item['ssim']:.6f}")
        pdf.setFont('Helvetica', 9)
        pdf.drawString(630, top - 110, f"Rank: {item['rank'] if item['rank'] is not None else 'Environment'}")
        pdf.setStrokeColorRGB(.8, .8, .8)
        pdf.line(30, top - row_h + 12, pw - 30, top - row_h + 12)
    pdf.save()


def main():
    import torch
    args = parse_args()
    query_dir = args.query_dir.expanduser().resolve()
    if not query_dir.is_dir():
        raise NotADirectoryError(query_dir)
    reference_path = find_image(query_dir, args.segmented,
                                ['03_rgb_50vfov_segmented.png'], 'segmented RGB')
    if args.environment_dir is not None:
        environment_dir = args.environment_dir.expanduser().resolve()
        if not environment_dir.is_dir():
            raise NotADirectoryError(f'Environment directory not found: {environment_dir}')
        extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
        environment_paths = sorted(
            (p for p in environment_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions),
            key=lambda p: p.name.lower()
        )
        if not environment_paths:
            raise ValueError(f'No images found in environment directory: {environment_dir}')
    else:
        environment_paths = [find_image(query_dir, args.environment,
                                       ['04_environment_50vfov_3env_seg.png',
                                        '04_environment_50vfov_3env_seg*.png',
                                        '04_environment_50vfov_3env_seg*.jpg'],
                                       'segmented 3D environment')]
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    device = 'cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (
        'cpu' if args.device == 'auto' else args.device)
    checkpoint = resolve_encoder_checkpoint(args.checkpoint)
    model = make_encoder(checkpoint, device)
    reference = load_rgb(reference_path)
    query_vector = encode(reference_path, model, device)
    np.save(query_dir / 'segmented_embedding.npy', query_vector)
    environment_embedding_dir = query_dir / 'environment_embeddings'
    environment_embedding_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rank in range(1, 11):
        image_path = query_dir / f'rank_{rank:02d}.png'
        vector_path = query_dir / f'rank_{rank:02d}_embedding.npy'
        if not image_path.is_file() or not vector_path.is_file():
            raise FileNotFoundError(f'Missing rank {rank:02d} image or embedding: {image_path} / {vector_path}')
        image = load_rgb(image_path)
        vector = np.load(vector_path, allow_pickle=False)
        rows.append(dict(rank=rank, label=f'Rank {rank:02d}', image=image,
                         image_path=str(image_path), embedding_path=str(vector_path),
                         cosine_similarity=cosine(query_vector, vector),
                         ssim=ssim_rgb(reference, image)))
    for env_index, environment_path in enumerate(environment_paths, 1):
        env_image = load_rgb(environment_path)
        env_vector = encode(environment_path, model, device)
        embedding_path = environment_embedding_dir / f'{env_index:03d}_{environment_path.stem}_embedding.npy'
        np.save(embedding_path, env_vector)
        rows.append(dict(rank=None, label=f'Environment {env_index:03d}: {environment_path.name}',
                         image=env_image, image_path=str(environment_path),
                         embedding_path=str(embedding_path),
                         cosine_similarity=cosine(query_vector, env_vector),
                         ssim=ssim_rgb(reference, env_image)))
    output = args.output or query_dir / 'segmented_similarity_report.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    render_pdf(output, reference, reference_path, rows, query_dir)
    metrics = [dict((k, v) for k, v in row.items() if k != 'image') for row in rows]
    (query_dir / 'segmented_similarity_metrics.json').write_text(
        json.dumps({'reference_image': str(reference_path),
                    'reference_embedding': str(query_dir / 'segmented_embedding.npy'),
                    'checkpoint': str(checkpoint), 'comparisons': metrics}, indent=2),
        encoding='utf-8')
    with (query_dir / 'segmented_similarity_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    for row in metrics:
        print(f"{row['label']:24} cosine={row['cosine_similarity']:.6f}  SSIM={row['ssim']:.6f}")
    print(f'Compared {len(environment_paths)} environment image(s) and 10 retrieval matches.')
    print(f'PDF: {output}')
    print(f'CSV/JSON: {query_dir / "segmented_similarity_metrics.csv"}')


if __name__ == '__main__':
    main()
