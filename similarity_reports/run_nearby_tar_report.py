"""Compare a DJI query to nearby gallery views stored in cell TARs."""
import argparse
import csv
import json
import math
import re
import tarfile
from pathlib import Path

from run_pipeline import HERE, ROOT
from pipeline.preprocessing import read_metadata, dewarp, crop_to_vfov
from pipeline.segmentation import segment
from pipeline.reporting import POSE, pose_errors, run_reports
from pipeline.similarity import make_encoder, encode, cosine, load_rgb, ssim_rgb

CENTER = re.compile(r"_lat(-?\d+(?:\.\d+)?)_lon(-?\d+(?:\.\d+)?)$", re.I)


def select_views(archive_dir, case, lat, lon, yaw, radius, cell_size):
    heading = yaw % 360
    headings = {math.floor(heading / 15) * 15, math.ceil(heading / 15) * 15 % 360}
    center_limit = radius + cell_size / math.sqrt(2) + 2
    selected = []
    for archive in sorted(archive_dir.glob("*.tar")):
        center = CENTER.search(archive.stem)
        if not center or pose_errors(lat, lon, yaw, *map(float, center.groups()), yaw)[0] > center_limit:
            continue
        with tarfile.open(archive, "r:*") as views:
            for member in views:
                name = Path(member.name).name
                match = POSE.search(Path(name).stem)
                if not member.isfile() or Path(name).suffix.lower() != ".png" or not match:
                    continue
                mlat, mlon, azimuth = map(float, match.groups())
                if azimuth % 360 not in headings:
                    continue
                d, x, y, daz = pose_errors(lat, lon, yaw, mlat, mlon, azimuth)
                if d > radius:
                    continue
                dest = case / "nearby" / archive.stem / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                stream = views.extractfile(member)
                if stream is None:
                    raise RuntimeError(f"Unable to read {member.name} in {archive}")
                with stream:
                    dest.write_bytes(stream.read())
                selected.append(dict(image_path=dest.relative_to(case).as_posix(), archive=archive.name,
                                     archive_member=member.name, distance_m=d, delta_x_m=x, delta_y_m=y,
                                     azimuth_deg=azimuth, delta_azimuth_deg=daz, within_10m=d <= 10))
    return sorted(selected, key=lambda row: (row["distance_m"], row["image_path"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--radius", type=float, default=20)
    parser.add_argument("--cell-size", type=float, default=100)
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.radius, args.cell_size)):
        parser.error("--radius and --cell-size must be finite and positive")

    import torch

    image = args.image.resolve(strict=True)
    archive_dir = args.archive_dir.resolve(strict=True)
    if not archive_dir.is_dir():
        raise NotADirectoryError(archive_dir)
    case = args.output_dir.resolve() / image.stem
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    segment_cfg = config["segmentation"]
    checkpoint = (args.checkpoint or ROOT / config["embedding"]["checkpoint"]).resolve(strict=True)
    info = read_metadata(image, config["exiftool"])
    lat, lon = (info["position"][key] for key in ("latitude", "longitude"))
    yaw = info["orientation"]["gimbal_yaw_deg"]

    case.mkdir(parents=True, exist_ok=False)
    rows = select_views(archive_dir, case, lat, lon, yaw, args.radius, args.cell_size)
    if not rows:
        raise ValueError(f"No qualifying views within {args.radius:g} metres")
    results = case / "results"
    prep = case / "tmp/01_preprocessing"
    mask = case / "tmp/02_segmentation/rgb_semantic.png"
    for folder in (results, prep, mask.parent):
        folder.mkdir(parents=True)
    vfov = float(config["target_vfov_deg"])
    rgb, intrinsics = dewarp(image, prep / "02_dewarped.png", info)
    cropped = prep / f"03_rgb_{vfov:g}vfov.png"
    crop_to_vfov(rgb, intrinsics, vfov, cropped, info)
    (results / "01_preprocessing.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")

    segment(cropped, mask, ROOT / segment_cfg["checkpoint"], ROOT / segment_cfg["source_dir"],
            segment_cfg["full_size"])
    device = config["embedding"]["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_encoder(checkpoint, device)
    query = encode(mask, model, device)
    reference = load_rgb(mask)
    group = f"{args.radius:g}"
    for i, row in enumerate(rows, 1):
        path = case / row["image_path"]
        row.update(kind="candidate", distance_group=group, gps_distance_rank=i,
                   cosine_similarity=cosine(query, encode(path, model, device)),
                   ssim=ssim_rgb(reference, load_rgb(path)))
    with (results / "candidate_similarity.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    run_reports(case, {**config, "candidate_folders": [group]}, candidate_only=True)


if __name__ == "__main__":
    main()
