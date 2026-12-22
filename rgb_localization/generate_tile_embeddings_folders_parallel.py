#!/usr/bin/env python3
"""Embed extracted cell directories using the existing TAR embedding format."""

import argparse
import hashlib
import json
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / 'training'))
from models.tile_transformer import TileTransformerEncoder


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def put_event(events, stop, event):
    while not stop.is_set():
        try:
            events.put(event, timeout=0.2)
            return True
        except queue.Full:
            pass
    return False


def save_cell_embeddings(output, stem, chunks, names):
    if not chunks:
        raise RuntimeError(f"No images in cell {stem}")
    embeddings = torch.cat(chunks, dim=0)
    if embeddings.shape[0] != len(names):
        raise RuntimeError(f"Embedding count mismatch: {stem}")
    target = output / f"{stem}.pt"
    result = {
        "embeddings": embeddings,
        "filenames": [Path(n).name for n in names],
        "relative_paths": names,
        "folder": stem,
    }
    tmp = target.with_name(target.name + ".tmp")
    try:
        torch.save(result, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return embeddings.shape[0], target


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Parent of the cell directories")
    parser.add_argument("--checkpoint", type=Path, required=True, help="TileTransformer checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--decode-threads", type=int, default=12)
    parser.add_argument("--queue-batches", type=int, default=3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--normalize", action="store_true", help="Renormalize vectors in float32")
    parser.add_argument("--fp16-output", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.decode_threads, args.queue_batches) < 1:
        parser.error("Batch size, decode threads and queue size must be positive")
    return args


def load_pixels(path, destination, expected_size):
    with Image.open(path) as image:
        if image.size != expected_size:
            raise ValueError(f"{path}: image size {image.size}, expected {expected_size}")
        destination[:] = np.asarray(image.convert("RGB"), dtype=np.uint8)


def source_batches(cells, batch_size, expected_size, workers, pin_memory, events, stop):
    try:
        width, height = expected_size
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="image-decode") as pool:
            for cell in cells:
                if stop.is_set():
                    return
                paths = sorted(
                    (p for p in cell.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file()),
                    key=lambda p: p.relative_to(cell).as_posix(),
                )
                if not paths:
                    raise ValueError(f"No supported images in {cell}")
                source = iter(paths)
                while not stop.is_set() and (group := list(islice(source, batch_size))):
                    pixels = torch.empty((len(group), height, width, 3), dtype=torch.uint8,
                                         pin_memory=pin_memory)
                    views = pixels.numpy()
                    futures = [pool.submit(load_pixels, path, views[i], expected_size)
                               for i, path in enumerate(group)]
                    for future in futures:
                        future.result()
                    names = [p.relative_to(cell).as_posix() for p in group]
                    if not put_event(events, stop, ("batch", cell.name, pixels, names)):
                        return
                if not put_event(events, stop, ("end", cell.name)):
                    return
    except Exception as exc:
        put_event(events, stop, ("error", exc))
    finally:
        put_event(events, stop, ("done",))


def bind_output(output, root, checkpoint, args):
    """Refuse to mix embeddings from different inputs, weights, or precision settings."""
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    config = {
        "input": str(root),
        "checkpoint_sha256": digest,
        "device": args.device,
        "amp": args.device == "cuda" and not args.no_amp,
        "renormalize": args.normalize,
        "output_dtype": "float16" if args.fp16_output else "float32",
    }
    manifest = output / "embedding_run.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Different embedding settings or checkpoint in {output}. Use a new output directory.")
    else:
        if any(output.glob("*.pt")):
            raise ValueError(f"Existing .pt files have no run manifest in {output}. Use a new output directory.")
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)
            stream.write("\n")


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    root = args.input.resolve(strict=True)
    checkpoint_path = args.checkpoint.resolve(strict=True)
    output = args.output_dir.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    if output.is_relative_to(root):
        raise ValueError("Put the output outside the cell-folder root.")
    cells = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("row_"))
    if not cells:
        raise ValueError(f"No row_* cell folders directly under {root}")

    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment. Use a CUDA-enabled PyTorch environment.")
    amp = gpu and not args.no_amp
    output_dtype = torch.float16 if args.fp16_output else torch.float32

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = checkpoint.get("cfg", {})
    model = TileTransformerEncoder(
        embed_dim=int(cfg.get("embed_dim", 512)),
        num_layers=int(cfg.get("num_layers", 4)),
        num_heads=int(cfg.get("num_heads", 8)),
        out_dim=int(cfg.get("out_dim", 512)),
        max_tokens=int(cfg.get("max_tokens", 4096)),
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    epoch = checkpoint.get("epoch", "unknown")
    expected_size = tuple(reversed(cfg.get("image_size", (1024, 1024))))
    del checkpoint

    output.mkdir(parents=True, exist_ok=True)
    bind_output(output, root, checkpoint_path, args)
    pending = [cell for cell in cells if args.overwrite or not (output / (cell.name + ".pt")).exists()]
    print(f"Checkpoint epoch {epoch} | cells {len(cells)} | pending {len(pending)} | "
          f"device {device} | batch {args.batch_size} | decoders {args.decode_threads} | AMP {amp}",
          flush=True)
    if not pending:
        return

    model = model.to(device, memory_format=torch.channels_last).eval()
    events = queue.Queue(maxsize=args.queue_batches)
    stop = threading.Event()
    producer = threading.Thread(target=source_batches, args=(
        pending, args.batch_size, expected_size, args.decode_threads, gpu, events, stop
    ), daemon=True)
    producer.start()
    start = time.perf_counter()
    processed = 0
    chunks, names = [], []
    try:
        with tqdm(total=len(pending), desc="Cell embeddings", unit="cell", dynamic_ncols=True) as progress:
            while True:
                event = events.get()
                kind = event[0]
                if kind == "done":
                    break
                if kind == "error":
                    raise RuntimeError(f"Image decoding failed: {event[1]}") from event[1]
                if kind == "end":
                    save_cell_embeddings(output, event[1], chunks, names)
                    chunks.clear()
                    names.clear()
                    progress.update(1)
                    continue
                _, cell, pixels, filenames = event
                images = pixels.to(device, non_blocking=gpu).permute(0, 3, 1, 2).float().div_(255.0)
                with torch.autocast(device_type=device.type, enabled=amp):
                    vectors = model(images)
                if args.normalize:
                    vectors = F.normalize(vectors.float(), dim=1)
                chunks.append(vectors.to(dtype=output_dtype).cpu())
                names.extend(filenames)
                processed += len(filenames)
                progress.set_postfix(cell=cell, images=f"{processed:,}",
                                     rate=f"{processed / (time.perf_counter() - start):.1f}/s")
                del images, pixels, vectors, event
    finally:
        stop.set()
        producer.join(timeout=5)
    elapsed = time.perf_counter() - start
    print(f"Saved {processed:,} embeddings in {elapsed:.1f}s ({processed / elapsed:.1f} images/s)")


if __name__ == "__main__":
    run(arguments())
