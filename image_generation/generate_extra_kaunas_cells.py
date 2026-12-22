"""Plan or render a disjoint second round of Kaunas training and validation cells."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import sys

from pyproj import Transformer


CELL_ID = re.compile(r"row_(\d+)_cell_(\d+)(?:_.*)?$", re.IGNORECASE)
SPLITS = {"train": 124, "val": 31}
LAST_LEFT_COL = 24


def cell_id(cell):
    return int(cell["row"]), int(cell["col"])


def existing_ids(root):
    """Read directory names only. Do not list or open images in any cell."""
    ids = set()
    for alternatives in (("train",), ("val", "validation")):
        folders = [root / name for name in alternatives if (root / name).is_dir()]
        if not folders:
            raise FileNotFoundError(f"Expected {' or '.join(alternatives)} under {root}")
        for folder in folders:
            for path in folder.iterdir():
                match = CELL_ID.fullmatch(path.name)
                if match and path.is_dir():
                    ids.add(tuple(map(int, match.groups())))
    return ids


def make_plan(originals, excluded, seed):
    template = originals[0]
    cells = [c for source in originals for c in source["cells"]]
    if not cells:
        raise ValueError("Original grid manifests do not contain cells")
    fields = ("center", "grid_size", "cell_size_m", "points_per_cell_side", "coordinate_system")
    if any(source[key] != template[key] for source in originals for key in fields):
        raise ValueError("Original train and validation manifests use different grids")
    rows, cols = template["grid_size"]
    size = template["cell_size_m"]
    side = template["points_per_cell_side"]
    r0, c0 = cell_id(cells[0])
    bounds = cells[0]["corners"]
    origin_x = bounds["cell_min_x"] - c0 * size
    origin_y = bounds["cell_min_y"] - r0 * size
    project = Transformer.from_crs("EPSG:4326", "EPSG:32634", always_xy=True)
    unproject = Transformer.from_crs("EPSG:32634", "EPSG:4326", always_xy=True)

    def xy(row, col):
        return origin_x + col * size, origin_y + row * size

    def close(a, b):
        return all(math.isclose(x, y, rel_tol=0, abs_tol=0.01) for x, y in zip(a, b))

    step = size / side
    # Check every source cell before extrapolating its original grid geometry.
    for cell in cells:
        row, col = cell_id(cell)
        x, y = xy(row, col)
        corner = cell["corners"]
        if not close((x, y, x + size, y + size), tuple(corner[key] for key in
                     ("cell_min_x", "cell_min_y", "cell_max_x", "cell_max_y"))):
            raise ValueError(f"Unexpected grid geometry at {row}, {col}")
        lat, lon = cell["center"]
        if not close(project.transform(lon, lat), (x + size/2, y + size/2)):
            raise ValueError(f"Unexpected coordinate projection at {row}, {col}")
        if len(cell["points"]) != side**2 or any(
            not close(project.transform(lon, lat),
                      (x + (i % side + 0.5)*step, y + (i // side + 0.5)*step))
            for i, (lat, lon) in enumerate(cell["points"])
        ):
            raise ValueError(f"Unexpected within-cell sample layout at {row}, {col}")

    used = excluded | {cell_id(c) for c in cells}
    pool = [(r, c) for r in range(rows) for c in range(min(cols, LAST_LEFT_COL + 1))
            if (r, c) not in used]
    total = sum(SPLITS.values())
    if len(pool) < total:
        raise ValueError(f"Only {len(pool)} unused left-side cells remain, need {total}")
    selected = random.Random(seed).sample(pool, total)

    def latlon(x, y):
        lon, lat = unproject.transform(x, y)
        return [lat, lon]

    def make_cell(row, col):
        x, y = xy(row, col)
        return dict(row=row, col=col, cell_bounds_latlon=None,
                    corners=dict(cell_min_x=x, cell_min_y=y, cell_max_x=x+size, cell_max_y=y+size),
                    center=latlon(x+size/2, y+size/2),
                    points=[latlon(x+(i+0.5)*step, y+(j+0.5)*step)
                            for j in range(side) for i in range(side)])

    groups = {"train": selected[:SPLITS["train"]], "val": selected[SPLITS["train"]:]}
    return {
        split: {**template, "cells": [make_cell(*key) for key in sorted(keys)]}
        for split, keys in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-dir", type=Path,
                        default=Path(__file__).resolve().parents[3] / "data-gen")
    parser.add_argument("--existing-root", type=Path, required=True,
                        help="Existing Kaunas-30 folder containing train and val")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="Separate folder for the extra manifests and images")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--render", action="store_true", help="Render after writing the manifests")
    args = parser.parse_args()
    generator = args.generator_dir.resolve(strict=True)
    existing = args.existing_root.resolve(strict=True)
    output = args.output_root.resolve()
    if output.is_relative_to(existing) or existing.is_relative_to(output):
        parser.error("--output-root must be separate from the existing dataset")
    source = generator / "grid-settings"
    originals = [json.loads((source / f"Kaunas_left_{split}_grid.json").read_text(encoding="utf-8-sig"))
                 for split in SPLITS]
    plans = make_plan(originals, existing_ids(existing), args.seed)
    output.mkdir(parents=True, exist_ok=True)
    for split, plan in plans.items():
        dest = output / f"Kaunas_left_{split}_extra_grid.json"
        if dest.exists() and json.loads(dest.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Different selection already saved at {dest}. Use a new output root.")
        if not dest.exists():
            dest.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        count = len(plan["cells"])
        views = sum(len(c["points"]) for c in plan["cells"]) * 24
        print(f"{split}: {count} new cells, {views:,} planned renders -> {dest}", flush=True)
    if not args.render:
        return

    # The original renderer resolves its city assets relative to the generator.
    os.chdir(generator)
    sys.path.insert(0, str(generator))
    from lib.scene_rencerer import SceneRenderer
    renderer = SceneRenderer("Kaunas", str(output / "train"))
    renderer.buildEnvironment()
    for split, plan in plans.items():
        renderer.saveLocation = str(output / split)
        renderer.generate_images(grid=plan, min_col=0, max_col=LAST_LEFT_COL,
                                 height=100, angle=30, vfov=50, ground=0,
                                 workers=6, max_pending=12)


if __name__ == "__main__":
    main()
