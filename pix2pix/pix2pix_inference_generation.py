#!/usr/bin/env python3
"""Recursive Pix2Pix inference: one atomic TAR archive per image-containing leaf directory.

Example:
 python pix2pix_inference_rgb_tar.py --input data/Kaunas-30/train --checkpoint data/checkpoints/best.pt
Outputs one .tar per leaf folder, containing colored PNG semantic masks.
"""
import argparse
import math
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Full
from io import BytesIO
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader

CLASS_TO_COLOR = {
    0: (173, 216, 230), 1: (255, 255, 255),
    2: (255, 255, 0), 3: (255, 165, 0),
    4: (0, 0, 255), 5: (0, 128, 0), 255: (1, 1, 1),
}
PALETTE_4 = np.array([CLASS_TO_COLOR[i] for i in range(4)], dtype=np.uint8)


class Down(nn.Module):
    def __init__(self, cin, cout, norm=True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)]
        if norm:
            layers.append(nn.BatchNorm2d(cout))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, cin, cout, dropout=False):
        super().__init__()
        layers = [nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout)]
        if dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNetGenerator(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, ngf=64, img_size=1024):
        super().__init__()
        n = int(math.log2(img_size))
        assert 2 ** n == img_size, 'img-size must be a power of 2'
        chans = [min(ngf * 2 ** i, ngf * 8) for i in range(n)]
        self.downs = nn.ModuleList()
        prev = in_ch
        for i, c in enumerate(chans):
            self.downs.append(Down(prev, c, norm=(0 < i < n - 1)))
            prev = c
        rev = chans[::-1]
        self.ups = nn.ModuleList(
            Up(rev[i] if i == 0 else rev[i] * 2, rev[i + 1], dropout=(i < 3))
            for i in range(n - 1)
        )
        self.final = nn.Sequential(nn.ConvTranspose2d(chans[0] * 2, out_ch, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
        for up, skip in zip(self.ups, reversed(skips[:-1])):
            x = torch.cat([up(x), skip], dim=1)
        return self.final(x)


def rgb_to_class(mask):
    cls = np.zeros(mask.shape[:2], dtype=np.uint8)
    for i in (1, 2, 3):
        cls[np.all(mask == CLASS_TO_COLOR[i], axis=-1)] = i
    cls[np.all(mask == CLASS_TO_COLOR[255], axis=-1)] = 255
    return cls


def center_crop_square(arr):
    h, w = arr.shape[:2]
    if w > h:
        x0 = (w - h) // 2
        return arr[:, x0:x0 + h]
    if h > w:
        y0 = (h - w) // 2
        return arr[y0:y0 + w, :]
    return arr


def preprocess(path, size, crop_input=True):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'))
    if crop_input:
        rgb = center_crop_square(rgb)
    cls = rgb_to_class(rgb)
    cls = np.asarray(Image.fromarray(cls).resize((size, size), Image.Resampling.NEAREST))
    rgb_4 = np.empty((*cls.shape, 3), dtype=np.uint8)
    rgb_4[:] = CLASS_TO_COLOR[255]
    valid = cls != 255
    rgb_4[valid] = PALETTE_4[cls[valid]]
    tensor = torch.from_numpy(rgb_4.astype(np.float32) / 127.5 - 1.0)
    return tensor.permute(2, 0, 1).unsqueeze(0)



class MaskDataset(Dataset):
    """CPU preprocessing in separate DataLoader worker processes."""
    def __init__(self, paths, size, crop_input):
        self.paths = paths
        self.size = size
        self.crop_input = crop_input

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        tensor = preprocess(path, self.size, self.crop_input).squeeze(0)
        return tensor, path.stem + '.png'

def snap_to_classes(img, palette_t):
    d = ((img.float().unsqueeze(1) - palette_t[None, :, :, None, None]) ** 2).sum(2)
    return d.argmin(1)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)



EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
STOP = object()


def encode_png(filename, classes, compress):
    """Encode standard three-channel RGB PNG in a worker thread."""
    t0 = time.perf_counter()
    rgb = PALETTE_4[classes]
    image = Image.fromarray(rgb, mode='RGB')
    buffer = BytesIO()
    image.save(buffer, format='PNG', compress_level=compress)
    data = buffer.getvalue()
    return filename, data, (time.perf_counter() - t0) * 1000


def write_tar(archive_path, jobs):
    """Single TAR writer; ordered futures allow parallel PNG encoding."""
    temporary = archive_path.with_name(archive_path.name + '.partial')
    count = 0
    encode_ms = 0.0
    try:
        with tarfile.open(temporary, mode='w') as archive:
            while True:
                job = jobs.get()
                if job is STOP:
                    break
                filename, data, duration = job.result()
                info = tarfile.TarInfo(filename)
                info.size = len(data)
                info.mtime = 0
                info.mode = 0o644
                archive.addfile(info, BytesIO(data))
                encode_ms += duration
                count += 1
        byte_count = temporary.stat().st_size
        temporary.replace(archive_path)
        return count, byte_count, encode_ms
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Pix2Pix inference into one TAR per leaf directory')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).resolve().parents[2] / 'checkpoints/best.pt')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--img-size', type=int, default=1024)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--no-crop-input', action='store_true')
    parser.add_argument('--max-pending', type=int, default=12, help='Maximum outstanding PNG encoding jobs')
    parser.add_argument('--workers', type=int, default=6, help='Parallel PNG encoding threads')
    parser.add_argument('--loader-workers', type=int, default=6, help='Parallel image preprocessing processes')
    parser.add_argument('--batch-size', type=int, default=4, help='GPU inference batch size')
    parser.add_argument('--log-every', type=int, default=1000)
    parser.add_argument('--png-compress', type=int, default=1, help='PNG compression 0-9; 1 is fast')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0 or args.max_pending < 1 or args.workers < 1 or args.loader_workers < 0 or args.batch_size < 1 or args.log_every < 1:
        parser.error('Invalid runs/warmup/max-pending/log-every')
    if not 0 <= args.png_compress <= 9:
        parser.error('--png-compress must be 0..9')

    input_path = args.input.resolve()
    if not input_path.exists():
        parser.error(f'Input not found: {input_path}')
    output_dir = (args.output.resolve() if args.output else
                  input_path.parent / 'inference' / input_path.name if input_path.is_dir() else
                  input_path.parent / 'inference')
    if input_path.is_file():
        if input_path.suffix.lower() not in EXTENSIONS:
            parser.error('Unsupported image extension')
        images = [input_path]
        input_root = input_path.parent
    else:
        images = sorted(p for p in input_path.rglob('*') if p.is_file()
                        and p.suffix.lower() in EXTENSIONS and output_dir not in p.parents)
        input_root = input_path
    if not images:
        print('No images found.', flush=True)
        return

    groups = defaultdict(list)
    for path in images:
        groups[path.parent].append(path)
    groups = sorted(groups.items(), key=lambda item: str(item[0]))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda' and not args.no_amp
    model = UNetGenerator(img_size=args.img_size).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['G'])
    model.eval()
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    palette_t = torch.tensor(PALETTE_4, device=device, dtype=torch.float32) / 127.5 - 1.0

    first = preprocess(images[0], args.img_size, not args.no_crop_input).to(device)
    warm_batch = first.expand(args.batch_size, -1, -1, -1).contiguous()
    with torch.inference_mode():
        for _ in range(args.warmup):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                model(warm_batch)
        sync(device)
    del first, warm_batch

    total = len(images)
    saved = skipped = failed = disk_bytes = 0
    forward_ms = snap_ms = measured = 0
    loader_wait_ms = transfer_ms = 0.0
    encode_ms_total = 0.0
    start = time.perf_counter()
    next_log = args.log_every

    def report(label):
        elapsed = time.perf_counter() - start
        completed = saved + skipped + failed
        speed = saved / elapsed if elapsed else 0
        eta = (total - completed) / (completed / elapsed) / 60 if completed and elapsed else float('inf')
        print(f'{label} | Progress: {completed:,}/{total:,} ({100*completed/total:.1f}%) | '
              f'Saved: {saved:,} | Skipped: {skipped:,} | Failed: {failed:,} | '
              f'New TARs: {disk_bytes/1e9:.3f} GB | Elapsed: {elapsed/60:.2f} min | '
              f'Speed: {speed:.2f} saved img/s | ETA: {eta:.2f} min | '
              f'Forward: {forward_ms/measured if measured else 0:.2f} ms/img | '
              f'Forward+snap+CPU transfer: {snap_ms/measured if measured else 0:.2f} ms/img | '
              f'Loader wait: {loader_wait_ms/measured if measured else 0:.2f} ms/img | '
              f'Encode: {encode_ms_total/saved if saved else 0:.2f} ms/img (worker CPU time)', flush=True)

    print(f'[START] {total:,} images, {len(groups):,} leaf directories -> {output_dir}', flush=True)
    print(f'Device: {device} | AMP: {use_amp} | Batch: {args.batch_size} | Loader workers: {args.loader_workers} | Queue: {args.max_pending} | PNG workers: {args.workers} | PNG compression: {args.png_compress} | PNG mode: RGB', flush=True)

    # Parallel PNG encoding and one background TAR writer per leaf. Bounded backlog.
    with ThreadPoolExecutor(max_workers=1) as executor, ThreadPoolExecutor(max_workers=args.workers) as encoders:
        for index, (leaf, leaf_images) in enumerate(groups, 1):
            relative_leaf = leaf.relative_to(input_root)
            archive_path = output_dir / relative_leaf.parent / (leaf.name + '.tar') if relative_leaf != Path('.') else output_dir / (input_root.name + '.tar')
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            leaf_start = time.perf_counter()
            print(f'\n[START {index}/{len(groups)}] {relative_leaf} | {len(leaf_images):,} images | {archive_path}', flush=True)

            if archive_path.exists() and not args.overwrite:
                skipped += len(leaf_images)
                print(f'[DONE {index}/{len(groups)}] Skipped existing TAR | {len(leaf_images):,} images', flush=True)
                report('[OVERALL]')
                continue

            jobs = Queue(maxsize=args.max_pending)
            future = executor.submit(write_tar, archive_path, jobs)
            produced = 0
            outstanding = deque()
            inference_error = None
            try:
                dataset = MaskDataset(leaf_images, args.img_size, not args.no_crop_input)
                loader = DataLoader(
                    dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.loader_workers,
                    pin_memory=(device.type == 'cuda'),
                    prefetch_factor=2 if args.loader_workers else None,
                    persistent_workers=False,
                )
                iterator = iter(loader)
                while True:
                    wait_start = time.perf_counter()
                    try:
                        inp_cpu, member_names = next(iterator)
                    except StopIteration:
                        break
                    batch_count = inp_cpu.shape[0]
                    loader_wait_ms += (time.perf_counter() - wait_start) * 1000
                    transfer_start = time.perf_counter()
                    inp = inp_cpu.to(device, non_blocking=(device.type == 'cuda'))
                    del inp_cpu
                    with torch.inference_mode():
                        # Synchronize at batch boundaries for reliable forward timings.
                        sync(device)
                        t0 = time.perf_counter()
                        for _ in range(args.runs):
                            with torch.autocast(device_type=device.type, enabled=use_amp):
                                fake = model(inp)
                        sync(device)
                        t1 = time.perf_counter()
                        predicted = snap_to_classes(fake, palette_t)
                        # Moving to CPU synchronizes this batch's snapping and transfer.
                        classes_batch = predicted.to(dtype=torch.uint8).cpu().numpy()
                        t2 = time.perf_counter()
                    transfer_ms += (t0 - transfer_start) * 1000
                    forward_ms += (t1 - t0) * 1000 / args.runs
                    snap_ms += ((t1 - t0) / args.runs + (t2 - t1)) * 1000
                    measured += batch_count
                    for member_name, classes in zip(member_names, classes_batch):
                        while len(outstanding) >= args.max_pending:
                            if future.done():
                                future.result()
                            oldest = outstanding.popleft()
                            oldest.result()
                        encoded = encoders.submit(
                            encode_png, member_name, classes.copy(), args.png_compress
                        )
                        outstanding.append(encoded)
                        while True:
                            if future.done():
                                future.result()
                            try:
                                jobs.put(encoded, timeout=0.2)
                                break
                            except Full:
                                continue
                        produced += 1
                    del inp, fake, predicted, classes_batch
            except Exception as exc:
                inference_error = exc
            finally:
                if not future.done():
                    while True:
                        if future.done():
                            break
                        try:
                            jobs.put(STOP, timeout=0.2)
                            break
                        except Full:
                            continue
            try:
                written, archive_bytes, archive_encode_ms = future.result()
                if inference_error is not None:
                    # A partial archive is not a valid completed inference result.
                    archive_path.unlink(missing_ok=True)
                    raise inference_error
                if written != len(leaf_images):
                    archive_path.unlink(missing_ok=True)
                    raise RuntimeError(f'Expected {len(leaf_images)} members, got {written}')
                saved += written
                disk_bytes += archive_bytes
                encode_ms_total += archive_encode_ms
                print(f'[DONE {index}/{len(groups)}] {relative_leaf} | Saved: {written:,} | '
                      f'TAR: {archive_bytes/1e6:.1f} MB | Time: {time.perf_counter()-leaf_start:.2f} s | '
                      f'Speed: {written/(time.perf_counter()-leaf_start):.2f} img/s', flush=True)
            except Exception as exc:
                failed += len(leaf_images)
                print(f'[ERROR {index}/{len(groups)}] {relative_leaf}: {exc}', flush=True)
            if saved + skipped + failed >= next_log:
                report('[PROGRESS]')
                next_log = ((saved + skipped + failed) // args.log_every + 1) * args.log_every
            report('[OVERALL]')

    report('[FINISHED]')


if __name__ == '__main__':
    main()
