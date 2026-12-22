#!/usr/bin/env python3
"""Bounded TAR embedding inference with parallel image decoding (no DataLoader).
One TAR at a time; a fixed thread pool decodes JPEGs, and a bounded queue
overlaps decoding with GPU inference. Completed TARs are saved atomically.
"""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import argparse
import io
import queue
import tarfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / 'training'))
from models.tile_transformer import TileTransformerEncoder

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--queue-batches", type=int, default=2)
    p.add_argument("--decode-threads", type=int, default=4)
    p.add_argument("--decode-ahead", type=int, default=128,
                   help="Maximum compressed images submitted for decoding but not yet collected")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--fp16-output", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-size-check", action="store_true")
    return p.parse_args()

def decode(data, name, expected_size):
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        if expected_size is not None and im.size != expected_size:
            raise ValueError(f"{name}: image size {im.size}, expected {expected_size}")
        return pil_to_tensor(im)

def put_event(events, stop, event):
    while not stop.is_set():
        try:
            events.put(event, timeout=0.2)
            return True
        except queue.Full:
            pass
    return False

def reader(tars, batch_size, expected_size, events, stop, decode_threads, decode_ahead):
    try:
        with ThreadPoolExecutor(max_workers=decode_threads, thread_name_prefix="jpeg") as pool:
            for tar_path in tars:
                if stop.is_set():
                    break
                outstanding = deque()
                batch, names = [], []

                def collect_one():
                    nonlocal batch, names
                    name, future = outstanding.popleft()
                    pixels = future.result()
                    batch.append(pixels)
                    names.append(name)
                    if len(batch) == batch_size:
                        tensor = torch.stack(batch)
                        if not put_event(events, stop, ("batch", tar_path.stem, tensor, names)):
                            return False
                        batch, names = [], []
                    return True

                with tarfile.open(tar_path, "r|*") as archive:
                    for member in archive:
                        if stop.is_set():
                            return
                        if not member.isfile() or Path(member.name).suffix.lower() not in EXTENSIONS:
                            continue
                        stream = archive.extractfile(member)
                        if stream is None:
                            continue
                        with stream:
                            compressed = stream.read()
                        outstanding.append((member.name, pool.submit(decode, compressed, member.name, expected_size)))
                        if len(outstanding) >= decode_ahead:
                            if not collect_one():
                                return
                    while outstanding and not stop.is_set():
                        if not collect_one():
                            return
                if batch and not stop.is_set():
                    tensor = torch.stack(batch)
                    if not put_event(events, stop, ("batch", tar_path.stem, tensor, names)):
                        return
                # Every batch is placed in the queue before the end marker.
                if not put_event(events, stop, ("end_tar", tar_path.stem)):
                    return
    except BaseException as exc:
        put_event(events, stop, ("error", exc))
    finally:
        put_event(events, stop, ("done",))

def save_tar(output, stem, chunks, names):
    if not chunks:
        raise RuntimeError(f"No images in TAR {stem}")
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

@torch.inference_mode()
def main():
    args = arguments()
    if min(args.batch_size, args.queue_batches, args.decode_threads, args.decode_ahead) < 1:
        raise ValueError("Batch, queue, thread, and decode-ahead settings must be positive")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    root = args.input.resolve()
    output = args.output_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    output.mkdir(parents=True, exist_ok=True)
    tars = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".tar")
    if len({p.stem for p in tars}) != len(tars):
        raise ValueError("Duplicate TAR stems")
    pending = [p for p in tars if args.overwrite or not (output / (p.stem + ".pt")).exists()]
    print(f"TARs found: {len(tars):,} | pending: {len(pending):,} | skipped: {len(tars)-len(pending):,}", flush=True)
    if not pending:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    print(f"Device: {device} | batch: {args.batch_size} | queued batches: {args.queue_batches} | decode threads: {args.decode_threads} | decode ahead: {args.decode_ahead} | AMP: {amp}", flush=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = checkpoint.get("cfg", {})
    model = TileTransformerEncoder(
        embed_dim=cfg.get("embed_dim", 512),
        num_layers=cfg.get("num_layers", 4),
        num_heads=cfg.get("num_heads", 8),
        out_dim=cfg.get("out_dim", 512),
        max_tokens=4096,
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device).eval()
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}", flush=True)
    expected_size = None if args.no_size_check else tuple(reversed(cfg.get("image_size", (1024, 1024))))

    events = queue.Queue(maxsize=args.queue_batches)
    stop = threading.Event()
    worker = threading.Thread(target=reader, args=(pending, args.batch_size, expected_size, events, stop,
                                                   args.decode_threads, args.decode_ahead), daemon=True)
    worker.start()
    chunks, names, current_stem = [], [], None
    started = time.perf_counter()
    processed = 0
    bar = tqdm(total=len(pending), desc="TARs saved", unit="tar", dynamic_ncols=True)
    try:
        while True:
            event = events.get()
            kind = event[0]
            if kind == "done":
                break
            if kind == "error":
                raise RuntimeError("TAR decoding failed") from event[1]
            if kind == "batch":
                _, stem, pixels, batch_names = event
                if current_stem is None:
                    current_stem = stem
                if stem != current_stem:
                    raise RuntimeError(f"TAR ordering error: {stem} != {current_stem}")
                images = pixels.to(device).float().div_(255.0)
                del pixels
                with torch.autocast(device_type=device.type, enabled=amp):
                    z = model(images)
                if args.normalize:
                    z = torch.nn.functional.normalize(z.float(), dim=1)
                chunks.append(z.to(dtype=torch.float16 if args.fp16_output else torch.float32).cpu())
                names.extend(batch_names)
                processed += len(batch_names)
                del images, z, batch_names, event
                bar.set_postfix(img=f"{processed:,}", rate=f"{processed/max(time.perf_counter()-started, 1e-9):.1f}/s")
            elif kind == "end_tar":
                stem = event[1]
                if current_stem is not None and current_stem != stem:
                    raise RuntimeError(f"TAR end ordering error: {stem}")
                count, target = save_tar(output, stem, chunks, names)
                chunks.clear()
                names.clear()
                current_stem = None
                bar.update(1)
                tqdm.write(f"Saved {count:,} embeddings -> {target.name}")
        if current_stem is not None:
            raise RuntimeError(f"Input ended before TAR {current_stem} was saved")
    finally:
        stop.set()
        worker.join(timeout=5)
        bar.close()
    print(f"Done: {processed:,} images in {time.perf_counter()-started:.1f}s", flush=True)

if __name__ == "__main__":
    main()
