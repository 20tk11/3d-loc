"""Stage 1: prepare the original DJI query for localization evaluation."""
import argparse
import json
import math
import os
import platform
import sys
from contextlib import chdir
from pathlib import Path
from datetime import datetime, timezone
if sys.platform == "win32":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import cv2
import numpy as np
import PIL
from pipeline.preprocessing import read_metadata, dewarp, crop_to_vfov

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'test-pipeline'
sys.path.append(str(HERE.parent / 'training'))

def preprocess_case(case, config_path):
    case = case.resolve(strict=True)
    if not case.is_dir():
        raise NotADirectoryError(case)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    vfov = float(config['target_vfov_deg'])
    if not math.isfinite(vfov) or not 0 < vfov < 180:
        raise ValueError('target_vfov_deg must be between 0 and 180')
    queries = [p for p in case.iterdir() if p.is_file() and
               p.stem.casefold() == case.name.casefold() and
               p.suffix.lower() in {'.jpg', '.jpeg'}]
    if len(queries) != 1:
        raise ValueError(f'Expected exactly one JPEG matching case name: {queries}')
    image = queries[0]
    groups = {name: case / name for name in config['candidate_folders']
              if (case / name).is_dir()}
    tmp = case / 'tmp'
    results = case / 'results'
    tmp.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    # Refuse to silently replace intermediate data or results from an earlier run.
    stage = tmp / '01_preprocessing'
    report = results / '01_preprocessing.json'
    if stage.exists() or report.exists():
        raise FileExistsError('Stage 1 outputs already exist. Archive or remove only '
                              'tmp/01_preprocessing and results/01_preprocessing.json before rerunning.')
    info = read_metadata(image, config['exiftool'])
    stage.mkdir()
    info['processing'] = {
        'status': 'running', 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'target_vfov_deg': vfov, 'undistortion_alpha': 0,
        'config': config, 'candidate_directories': {k: str(v) for k,v in groups.items()},
        'versions': {'python': platform.python_version(), 'opencv': cv2.__version__,
                     'numpy': np.__version__, 'pillow': PIL.__version__},
    }
    try:
        rgb, K = dewarp(image, stage / '02_dewarped.png', info)
        crop_to_vfov(rgb, K, vfov, stage / f'03_rgb_{vfov:g}vfov.png', info)
        info['processing']['status'] = 'completed'
    except Exception as exc:
        info['processing'].update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report.write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    print(f'Candidate folders: {list(groups)}')
    print(f'Prepared query: {info["vfov_matched_image"]["file"]}')
    print(f'Preprocessing report: {report}')
    return info

def run(case, config_path, reuse_preprocessing=False, similarity_only=False, reports_only=False, database_only=False):
    case = case.resolve(strict=True)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    from pipeline.reporting import run_reports
    from pipeline.database_retrieval import run_database
    def database_if_enabled():
        if config.get('database', {}).get('enabled', False):
            run_database(case, config, ROOT)
    if database_only:
        run_database(case, config, ROOT)
        return
    if reports_only:
        run_reports(case, config)
        database_if_enabled()
        return
    def path(value):
        return (ROOT / value).resolve()
    from pipeline.similarity import run_similarity, validate_similarity_inputs
    validate_similarity_inputs(case, config, ROOT, require_images=similarity_only)
    if similarity_only:
        run_similarity(case, config, ROOT)
        run_reports(case, config)
        database_if_enabled()
        return
    seg = config['segmentation']
    render = config['rendering']
    pix = config['pix2pix']
    for value in (seg['checkpoint'], render['geoid_file'], pix['checkpoint']):
        if not path(value).is_file():
            raise FileNotFoundError(path(value))
    if not (path(seg['source_dir']) / 'infer_location.py').is_file():
        raise FileNotFoundError(path(seg['source_dir']) / 'infer_location.py')
    tmp, results = case / 'tmp', case / 'results'
    stages = ['02_segmentation', '03_rendering', '04_pix2pix']
    for name in stages:
        if (tmp / name).exists() or (results / (name + '.json')).exists():
            raise FileExistsError(f'Archive existing outputs for {name} before rerunning')
    if reuse_preprocessing:
        info = json.loads((results / '01_preprocessing.json').read_text(encoding='utf-8'))
        if info['processing']['status'] != 'completed' or info['vfov_matched_image']['target_vfov_deg'] != float(config['target_vfov_deg']):
            raise ValueError('Existing preprocessing is incomplete or uses a different VFOV')
        source = tmp / '01_preprocessing' / f"03_rgb_{float(config['target_vfov_deg']):g}vfov.png"
        if not source.is_file() or Path(info['source_file']['path']).resolve().parent != case:
            raise ValueError('Existing preprocessing does not match this case')
    else:
        info = preprocess_case(case, config_path)
        source = Path(info['vfov_matched_image']['file'])
    from pipeline.segmentation import segment
    from pipeline.rendering import correct_altitude, render_environment
    from pipeline.pix2pix import transform
    def stage(name, action):
        folder = tmp / name
        folder.mkdir()
        report = {'status': 'running', 'config': config}
        try:
            report.update(action(folder))
            report['status'] = 'completed'
        except Exception as exc:
            report.update(status='failed', error=str(exc))
            raise
        finally:
            (results / (name + '.json')).write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    stage(stages[0], lambda folder: segment(source, folder / 'rgb_semantic.png', path(seg['checkpoint']), path(seg['source_dir']), seg['full_size']))
    def render_action(folder):
        correct_altitude(info, path(render['geoid_file']))
        cache = path(render['environment_cache'])
        cache.mkdir(parents=True, exist_ok=True)
        with chdir(path(render.get('assets_dir', '../../data-gen'))):
            render_environment(info, folder / 'ground_truth_render.png', render['city'], cache)
        return {'position': info['position'], 'orientation': info['orientation'], 'render': info['render']}
    stage(stages[1], render_action)
    stage(stages[2], lambda folder: transform(tmp / stages[1] / 'ground_truth_render.png', folder / 'ground_truth_pix2pix.png', path(pix['checkpoint']), pix))
    print('Stages 1–4 completed.')
    run_similarity(case, config, ROOT)
    run_reports(case, config)
    database_if_enabled()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Localization pipeline stages 1–8')
    parser.add_argument('case_dir', type=Path)
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    parser.add_argument('--reuse-preprocessing', action='store_true')
    parser.add_argument('--similarity-only', action='store_true', help='Reuse completed stages 1–4 and run stages 5–7')
    parser.add_argument('--reports-only', action='store_true', help='Generate PDFs from existing similarity CSV files')
    parser.add_argument('--database-only', action='store_true', help='Search database using existing query embedding')
    args = parser.parse_args()
    if sum((args.similarity_only, args.reuse_preprocessing, args.reports_only, args.database_only)) > 1:
        parser.error('Choose only one reuse option')
    run(args.case_dir, args.config.resolve(), args.reuse_preprocessing, args.similarity_only, args.reports_only, args.database_only)
