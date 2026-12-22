
from pathlib import Path
from io import BytesIO
import os
import tarfile

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from utils.metadata import parse_metadata_from_filename

IMAGE_EXTENSIONS = {
    '.jpg', '.jpeg', '.png', '.webp',
    '.bmp', '.tif', '.tiff'
}


def extract_archives(archive_paths, output_dir):
    """Extract explicitly configured TAR files, never consult JSON manifests."""
    archives = [Path(path) for path in archive_paths]
    output_dir = Path(output_dir)

    if not archives:
        raise ValueError("Specify at least one TAR archive")

    for archive in archives:
        if not archive.is_file():
            raise FileNotFoundError(f"TAR archive not found: {archive}")

    names = [p.name for p in archives]
    if len(names) != len(set(names)):
        raise ValueError("Archive filenames must be unique within each split")

    output_dir.mkdir(parents=True, exist_ok=True)

    for archive in archives:
        folder_name = archive.name

        for suffix in ('.tar.gz', '.tgz', '.tar'):
            if folder_name.endswith(suffix):
                folder_name = folder_name[:-len(suffix)]
                break

        destination = output_dir / folder_name
        marker = destination / '.extraction_complete'

        if (
            marker.exists()
            and marker.read_text().strip()
            == f'{archive.stat().st_size}:{archive.stat().st_mtime_ns}'
        ):
            print(f'Already extracted: {archive.name}')
            continue

        if destination.exists():
            import shutil
            shutil.rmtree(destination)

        destination.mkdir(parents=True)
        print(f'Extracting {archive.name} -> {destination}', flush=True)

        try:
            with tarfile.open(archive, 'r:*') as tar:
                root = destination.resolve()

                for member in tar:
                    target = (destination / member.name).resolve()

                    if (
                        not target.is_relative_to(root)
                        or not (member.isfile() or member.isdir())
                    ):
                        raise ValueError(f'Unsafe TAR member: {member.name}')

                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        source = tar.extractfile(member)

                        if source is None:
                            raise IOError(f'Unable to extract {member.name}')

                        with source, open(target, 'wb') as out:
                            import shutil
                            shutil.copyfileobj(source, out)

            marker.write_text(
                f'{archive.stat().st_size}:{archive.stat().st_mtime_ns}'
            )

        except Exception:
            import shutil
            shutil.rmtree(destination)
            raise

    return output_dir


class FolderTileDataset(Dataset):
    def __init__(
        self,
        image_dir,
        image_size=(224, 224),
        cache_in_ram=False,
    ):
        self.image_dir = Path(image_dir)
        self.cache_in_ram = cache_in_ram

        self.samples = sorted(
            p for p in self.image_dir.rglob('*')
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not self.samples:
            raise RuntimeError(f'No images found in {image_dir}')

        # Parse metadata once instead of repeating it every epoch.
        self.metadata = [
            parse_metadata_from_filename(p.name)
            for p in self.samples
        ]

        invalid = [
            str(p)
            for p, meta in zip(self.samples, self.metadata)
            if meta is None
        ]

        if invalid:
            raise ValueError(
                f'{len(invalid)} image filenames lack required GPS '
                f'metadata; first: {invalid[:3]}'
            )

        print(
            f'Found {len(self.samples):,} images in {image_dir}',
            flush=True,
        )

        self.base = transforms.ToTensor()

        # Optional compressed-image cache.
        self.image_cache = None

        if self.cache_in_ram:
            print(
                f'Loading {len(self.samples):,} images into CPU RAM...',
                flush=True,
            )

            self.image_cache = []
            total_bytes = 0

            for idx, path in enumerate(self.samples):
                with open(path, 'rb') as f:
                    data = f.read()

                self.image_cache.append(data)
                total_bytes += len(data)

                if (idx + 1) % 10000 == 0:
                    print(
                        f'Cached {idx + 1:,}/{len(self.samples):,} '
                        f'images ({total_bytes / 1024**3:.2f} GiB)',
                        flush=True,
                    )

            print(
                f'RAM cache ready: {len(self.image_cache):,} images, '
                f'{total_bytes / 1024**3:.2f} GiB',
                flush=True,
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path = self.samples[idx]

        if self.image_cache is not None:
            # Read compressed bytes from CPU RAM.
            with Image.open(BytesIO(self.image_cache[idx])) as image:
                img = image.convert('RGB')
        else:
            # Original behavior: read from disk.
            with Image.open(path) as image:
                img = image.convert('RGB')

        meta = self.metadata[idx]

        fields = (
            meta['lat'],
            meta['lon'],
            meta['angle'],
            meta['height'],
            meta['azimut'],
        )

        tensor = self.base(img)

        return tensor, str(path), *fields
