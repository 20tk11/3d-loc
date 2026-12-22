"""Retrieve synthetic images within a radius of a DJI photograph."""
import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from geographiclib.geodesic import Geodesic

NUM = r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)'
PATTERN = re.compile(
    rf'lat(?P<lat>{NUM})_lon(?P<lon>{NUM})_angle(?P<angle>{NUM})_'
    rf'height(?P<height>{NUM})_azimut(?:h)?(?P<azimuth>{NUM})', re.I)


def read_metadata(image, exiftool):
    raw = json.loads(subprocess.run(
        [exiftool, '-j', '-n', '-G1', '-a', str(image)],
        capture_output=True, text=True, check=True).stdout)[0]

    def get(*tags):
        for tag in tags:
            if raw.get(tag) not in (None, ''):
                return float(raw[tag])
        return None

    def dji(tag):
        return get('XMP-drone-dji:' + tag, 'XMP:' + tag)

    lat = get('Composite:GPSLatitude', 'GPS:GPSLatitude')
    lon = get('Composite:GPSLongitude', 'GPS:GPSLongitude')
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError('Missing or invalid GPS coordinates in RGB image')
    return {
        'source_image': str(image), 'latitude': lat, 'longitude': lon,
        'absolute_altitude_m': dji('AbsoluteAltitude'),
        'relative_altitude_m': dji('RelativeAltitude'),
        'gimbal_yaw_deg': dji('GimbalYawDegree'),
        'gimbal_pitch_deg': dji('GimbalPitchDegree'),
        'gimbal_roll_deg': dji('GimbalRollDegree'),
        'flight_yaw_deg': dji('FlightYawDegree'),
        'flight_pitch_deg': dji('FlightPitchDegree'),
        'flight_roll_deg': dji('FlightRollDegree'),
        'raw_exiftool_metadata': raw,
    }


def retrieve(image, database, output_root, radius, exiftool):
    image, database, output_root = (p.resolve() for p in (image, database, output_root))
    if not image.is_file():
        raise FileNotFoundError(image)
    if not database.is_dir():
        raise NotADirectoryError(database)
    output = output_root / image.stem
    if output == database or database.is_relative_to(output):
        raise ValueError('Output must not contain the database')
    if output.exists():
        raise FileExistsError(f'{output} already exists; choose a new --output or rename the old results.')
    meta = read_metadata(image, exiftool)
    yaw = meta['gimbal_yaw_deg']
    if yaw is None or not math.isfinite(yaw):
        raise ValueError('Missing or invalid GimbalYawDegree')
    closest = (math.floor((yaw % 360) / 15 + 0.5) * 15) % 360
    selected = [(closest + offset) % 360 for offset in (-15, 0, 15)]
    meta.update(closest_azimuth_deg=closest, selected_azimuths_deg=selected)
    print(json.dumps({k: v for k, v in meta.items() if k != 'raw_exiftool_metadata'}, indent=2))

    @lru_cache(maxsize=200000)
    def distance(lat, lon):
        return Geodesic.WGS84.Inverse(meta['latitude'], meta['longitude'], lat, lon)['s12']

    bucket = f'0_{radius:g}m'
    folder = output / bucket
    folder.mkdir(parents=True)
    rows = []
    scanned = skipped = 0
    for root, dirs, files in os.walk(database):
        root = Path(root)
        dirs[:] = [d for d in dirs if (root / d).resolve() != output]
        for name in files:
            source = root / name
            if source.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp'}:
                continue
            scanned += 1
            match = PATTERN.fullmatch(source.stem)
            if not match:
                skipped += 1
                continue
            pose = {k: float(v) for k, v in match.groupdict().items()}
            lat, lon = pose['lat'], pose['lon']
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                skipped += 1
                continue
            if not any(math.isclose(pose['azimuth'] % 360, a, rel_tol=0, abs_tol=1e-8) for a in selected):
                continue
            d = distance(lat, lon)
            if d > radius:
                continue
            destination = folder / name
            # Preserve every image even when filenames repeat across grid cells.
            i = 1
            while destination.exists():
                destination = folder / f'{source.stem}__{i}{source.suffix}'
                i += 1
            shutil.copy2(source, destination)
            rows.append({'distance_m': d, 'distance_folder': bucket, **pose,
                         'azimuth_error_deg': (pose['azimuth'] - yaw + 180) % 360 - 180,
                         'source': str(source.relative_to(database)),
                         'saved_as': str(destination.relative_to(output))})
            if len(rows) % 1000 == 0:
                print(f'Copied {len(rows):,} images...')
    rows.sort(key=lambda r: (r['distance_m'], r['source']))
    with (output / 'retrieved_images.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['distance_m', 'distance_folder', 'lat', 'lon', 'angle', 'height', 'azimuth', 'azimuth_error_deg', 'source', 'saved_as'])
        writer.writeheader()
        writer.writerows(rows)
    meta.update(radius_m=radius, scanned_images=scanned, skipped_unparseable_images=skipped,
                retrieved_images=len(rows), distance_method='WGS84 horizontal geodesic')
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Scanned: {scanned:,}; skipped: {skipped:,}; copied: {len(rows):,}')
    print(f'Output: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('database', type=Path)
    parser.add_argument('--output', type=Path, default=Path('retrieved_images'))
    parser.add_argument('--radius', type=float, default=50.0)
    parser.add_argument('--exiftool', default='exiftool.bat' if os.name == 'nt' else 'exiftool')
    args = parser.parse_args()
    if not math.isfinite(args.radius) or not 0 <= args.radius <= 50:
        parser.error('--radius must be between 0 and 50')
    retrieve(args.image, args.database, args.output, args.radius, args.exiftool)


if __name__ == '__main__':
    main()
