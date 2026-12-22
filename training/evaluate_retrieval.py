"""Compare trained encoders on identical, deterministic validation retrieval splits."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from datasets.folder_datasets import FolderTileDataset
from models.tile_transformer import TileTransformerEncoder


def split_indices(dataset, queries_per_cell, gallery_per_cell, seed):
    cells = defaultdict(list)
    for index, path in enumerate(dataset.samples):
        parts = path.relative_to(dataset.image_dir).parts
        if len(parts) < 2:
            raise ValueError(f"Expected an image inside a grid-cell folder: {path}")
        cells[parts[0]].append(index)

    queries, gallery = [], []
    rng = random.Random(seed)
    for cell, indices in sorted(cells.items()):
        indices = sorted(indices, key=lambda i: dataset.samples[i].relative_to(dataset.image_dir).as_posix())
        required = queries_per_cell + max(1, gallery_per_cell)
        if len(indices) < required:
            raise ValueError(f"Cell {cell} has {len(indices)} images but needs at least {required}")
        rng.shuffle(indices)
        queries.extend(indices[:queries_per_cell])
        stop = queries_per_cell + gallery_per_cell if gallery_per_cell else None
        gallery.extend(indices[queries_per_cell:stop])
    return queries, gallery


def load_encoder(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint.get("cfg", {})
    model = TileTransformerEncoder(
        embed_dim=int(config.get("embed_dim", 512)),
        num_layers=int(config.get("num_layers", 4)),
        num_heads=int(config.get("num_heads", 8)),
        out_dim=int(config.get("out_dim", 512)),
        max_tokens=int(config.get("max_tokens", 4096)),
    )
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


@torch.inference_mode()
def encode(model, loader, device, label):
    chunks = []
    for images, *_ in tqdm(loader, desc=label, leave=False):
        vectors = model(images.to(device, non_blocking=device.type == "cuda"))
        chunks.append(F.normalize(vectors.float(), dim=1).cpu())
    return torch.cat(chunks)


@torch.inference_mode()
def top1_indices(queries, gallery, device, query_chunk=128, gallery_chunk=8192):
    """Exact cosine search without storing the full score matrix."""
    matches = []
    for q in queries.split(query_chunk):
        q = q.to(device)
        best = torch.full((len(q),), float("-inf"), device=device)
        winners = torch.zeros(len(q), dtype=torch.long, device=device)
        offset = 0
        for g in gallery.split(gallery_chunk):
            score, index = (q @ g.to(device).T).max(dim=1)
            better = score > best
            winners = torch.where(better, index + offset, winners)
            best = torch.maximum(best, score)
            offset += len(g)
        matches.append(winners.cpu())
    return torch.cat(matches)


def gps_errors_m(dataset, query_ids, matched_ids):
    def coords(indices):
        return torch.deg2rad(torch.tensor([
            [dataset.metadata[i]["lat"], dataset.metadata[i]["lon"]]
            for i in indices
        ], dtype=torch.float64))

    query, match = coords(query_ids), coords(matched_ids)
    dlat, dlon = (match - query).unbind(dim=1)
    a = (dlat / 2).sin().square() + query[:, 0].cos() * match[:, 0].cos() * (dlon / 2).sin().square()
    return 2 * 6_371_000 * a.clamp(0, 1).sqrt().asin()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-dir", type=Path, required=True, help="Extracted validation cells only")
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--queries-per-cell", type=int, default=20)
    parser.add_argument("--gallery-per-cell", type=int, default=200, help="Use 0 for all non-query images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4, help="Embedding inference batch size")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    if args.queries_per_cell < 1 or args.gallery_per_cell < 0:
        parser.error("Use positive queries-per-cell and nonnegative gallery-per-cell")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use a positive batch size and nonnegative workers")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    dataset = FolderTileDataset(args.val_dir)
    query_ids, gallery_ids = split_indices(dataset, args.queries_per_cell, args.gallery_per_cell, args.seed)
    options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    query_loader = DataLoader(Subset(dataset, query_ids), **options)
    gallery_loader = DataLoader(Subset(dataset, gallery_ids), **options)
    report = {
        "seed": args.seed,
        "queries_per_cell": args.queries_per_cell,
        "gallery_per_cell": args.gallery_per_cell,
        "queries": len(query_ids),
        "gallery": len(gallery_ids),
        "models": [],
    }
    for checkpoint in args.checkpoints:
        model = load_encoder(checkpoint, device)
        query = encode(model, query_loader, device, f"{checkpoint.parent.name} queries")
        gallery = encode(model, gallery_loader, device, f"{checkpoint.parent.name} gallery")
        matched = [gallery_ids[i] for i in top1_indices(query, gallery, device).tolist()]
        errors = gps_errors_m(dataset, query_ids, matched)
        report["models"].append({
            "checkpoint": str(checkpoint),
            "mean_error_m": errors.mean().item(),
            "median_error_m": errors.quantile(0.5).item(),
            "p90_error_m": errors.quantile(0.9).item(),
            **{f"within_{r}m": (errors <= r).double().mean().item() for r in (25, 50, 100)},
        })
        del model, query, gallery
    output = json.dumps(report, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
