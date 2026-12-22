"""Three-cell sampling with an optional shared azimuth window."""

import math
import random
from collections import defaultdict


class GridBatchSampler:
    def __init__(self, dataset, batch_size, mode, seed):
        if batch_size < 3 or batch_size % 3:
            raise ValueError("Batch size must be a positive multiple of 3")
        if mode not in ("grid", "grid-azimuth"):
            raise ValueError(f"Unknown sampling mode: {mode}")

        self.seed = seed
        self.per_cell = batch_size // 3
        self.num_batches = math.ceil(len(dataset) / batch_size)
        cells = defaultdict(list)
        headings = defaultdict(lambda: defaultdict(list))
        for idx, (path, meta) in enumerate(zip(dataset.samples, dataset.metadata)):
            parts = path.relative_to(dataset.image_dir).parts
            if len(parts) < 2:
                raise ValueError(f"Expected image inside a grid-cell folder: {path}")
            cell = parts[0]
            cells[cell].append(idx)
            if mode == "grid-azimuth":
                azimuth = float(meta["azimut"]) % 360
                heading = round(azimuth / 15)
                if not math.isclose(azimuth, 15 * heading, abs_tol=1e-6):
                    raise ValueError(f"Expected azimuth in 15-degree steps: {path}")
                headings[cell][heading % 24].append(idx)

        self.pools = {}
        self.windows_by_cell = defaultdict(list)
        for start in range(24) if mode == "grid-azimuth" else (None,):
            pools = {}
            for cell, indices in cells.items():
                if start is not None:
                    indices = [
                        i for offset in range(3)
                        for i in headings[cell][(start + offset) % 24]
                    ]
                if len(indices) >= self.per_cell:
                    pools[cell] = indices
            if len(pools) >= 3:
                self.pools[start] = pools
                for cell in pools:
                    self.windows_by_cell[cell].append(start)

        missing = sorted(cells.keys() - self.windows_by_cell.keys())
        if not self.pools or missing:
            raise ValueError(
                f"{dataset.image_dir}: cannot cover every cell in {mode} mode "
                f"with three cells and {self.per_cell} distinct images each. "
                f"Ineligible cells ({len(missing)}): {', '.join(missing[:8])}"
            )
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch
        rng = random.Random(self.seed + epoch)
        order = list(self.windows_by_cell)
        rng.shuffle(order)
        remaining = set(order)
        self.plan = []
        # Cover the leftover cells as well, filling each triplet with distinct partners.
        for anchor in order:
            if anchor not in remaining:
                continue
            windows = self.windows_by_cell[anchor]
            coverage = {w: len(remaining.intersection(self.pools[w])) for w in windows}
            window = rng.choice([w for w in windows if coverage[w] == max(coverage.values())])
            partners = [c for c in self.pools[window] if c != anchor]
            rng.shuffle(partners)
            partners.sort(key=lambda c: c not in remaining)
            triplet = (anchor, *partners[:2])
            self.plan.append((window, triplet))
            remaining.difference_update(triplet)
        while len(self.plan) < self.num_batches:
            window = rng.choice(list(self.pools))
            self.plan.append((window, rng.sample(list(self.pools[window]), 3)))
        rng.shuffle(self.plan)

    def __len__(self):
        return len(self.plan)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch + 1_000_003)
        for window, triplet in self.plan:
            batch = [
                i for cell in triplet
                for i in rng.sample(self.pools[window][cell], self.per_cell)
            ]
            rng.shuffle(batch)
            yield batch
