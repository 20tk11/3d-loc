"""Render Kaunas semantic images from train and validation grid manifests."""
import argparse
import json
from contextlib import chdir
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-grid", type=Path, default=HERE / "grid-settings/Kaunas_left_train_grid.json")
    parser.add_argument("--val-grid", type=Path, default=HERE / "grid-settings/Kaunas_left_val_grid.json")
    parser.add_argument("--assets-dir", type=Path, default=HERE.parents[2] / "data-gen")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_root.resolve()
    assets = args.assets_dir.resolve(strict=True)
    plans = {
        split: json.loads(path.read_text(encoding="utf-8-sig"))
        for split, path in (("train", args.train_grid), ("val", args.val_grid))
    }

    from lib.scene_rencerer import SceneRenderer

    with chdir(assets):
        renderer = SceneRenderer("Kaunas", str(output / "train"))
        renderer.buildEnvironment()
        try:
            for split, grid in plans.items():
                renderer.saveLocation = str(output / split)
                renderer.generate_images(
                    grid=grid, min_col=0, max_col=24, height=100, angle=30,
                    vfov=50, ground=0, workers=6, max_pending=12,
                )
        finally:
            renderer.plotter.close()


if __name__ == "__main__":
    main()
