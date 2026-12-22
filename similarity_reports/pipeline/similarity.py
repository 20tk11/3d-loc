"""Original similarity functions from segmented_similarity_report.py and pipeline orchestration."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity

def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB').copy()


def resolve_encoder_checkpoint(explicit):
    """Use the exact checkpoint path, without scanning other directories."""
    path = explicit.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    print(f'[CHECKPOINT] {path}')
    return path


def make_encoder(checkpoint, device):
    # Identical model configuration and preprocessing to retrieval_top10_with_embeddings.py.
    import torch
    from models.tile_transformer import TileTransformerEncoder

    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt.get('cfg', {})
    if not isinstance(cfg, dict):
        cfg = vars(cfg) if hasattr(cfg, '__dict__') else {}
    model = TileTransformerEncoder(
        embed_dim=int(cfg.get('embed_dim', 512)),
        num_layers=int(cfg.get('num_layers', 4)),
        num_heads=int(cfg.get('num_heads', 8)),
        out_dim=int(cfg.get('out_dim', 512)),
        max_tokens=4096,
    )
    # The supplied best.pt has keys: epoch, G, D, val.
    # Retrieval checkpoints may instead store model_state.
    if 'model_state' in ckpt:
        weights = ckpt['model_state']
    elif 'G' in ckpt:
        weights = ckpt['G']
        if isinstance(weights, torch.nn.Module):
            weights = weights.state_dict()
        elif isinstance(weights, dict):
            for nested_key in ('model_state', 'model_state_dict', 'state_dict'):
                if nested_key in weights and isinstance(weights[nested_key], dict):
                    weights = weights[nested_key]
                    break
    else:
        raise KeyError(f'No model weights found. Checkpoint keys: {list(ckpt)}')

    if not isinstance(weights, dict):
        raise TypeError(f'Checkpoint weights must be a state dict, got {type(weights).__name__}')
    if weights and all(str(k).startswith('module.') for k in weights):
        weights = {k.removeprefix('module.'): v for k, v in weights.items()}
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            'The G weights in checkpoints/best.pt do not match TileTransformerEncoder. '
            'The checkpoint was opened successfully, but its architecture must match '
            'the encoder that created the saved rank embeddings.\n' + str(exc)
        ) from exc
    return model.to(device).eval()


def encode(path, model, device):
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import to_tensor

    image = load_rgb(path)
    tensor = to_tensor(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        embedding = F.normalize(model(tensor).float(), p=2, dim=1)
    return embedding.squeeze(0).cpu().numpy().astype(np.float32)


def cosine(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f'Embedding dimension mismatch: {a.shape} vs {b.shape}')
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        raise ValueError('Zero-length embedding')
    return float(np.dot(a, b) / denom)


def ssim_rgb(reference, other):
    # Full-resolution SSIM in the reference image coordinate grid; no registration.
    if other.size != reference.size:
        other = other.resize(reference.size, Image.Resampling.BICUBIC)
    a = np.asarray(reference, dtype=np.uint8)
    b = np.asarray(other, dtype=np.uint8)
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def validate_similarity_inputs(case, config, root, require_images=False):
    checkpoint = (root / config['embedding']['checkpoint']).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Encoder checkpoint missing: {checkpoint}')
    if not (root / 'models/tile_transformer.py').is_file():
        raise FileNotFoundError('Copy the original models directory into the project root')
    if config['embedding']['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError('embedding.device must be auto, cpu or cuda')
    outputs = [case / 'tmp/05_embeddings', *[case / 'results' / n for n in (
        '05_embeddings.json', '06_ssim.csv', '07_cosine.csv', 'baseline_similarity.csv', 'candidate_similarity.csv')]]
    for output in outputs:
        if output.exists():
            raise FileExistsError(f'Archive existing output before rerunning: {output}')
    if require_images:
        for name in ('02_segmentation', '03_rendering', '04_pix2pix'):
            report = json.loads((case / 'results' / (name + '.json')).read_text(encoding='utf-8'))
            if report['status'] != 'completed' or float(report['config']['target_vfov_deg']) != float(config['target_vfov_deg']):
                raise ValueError(f'Incomplete or incompatible stage: {name}')
        for name in ('02_segmentation/rgb_semantic.png', '04_pix2pix/ground_truth_pix2pix.png'):
            if not (case / 'tmp' / name).is_file():
                raise FileNotFoundError(case / 'tmp' / name)
    return checkpoint


def write_csv(path, rows, fields):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def run_similarity(case, config, root):
    import torch
    checkpoint = validate_similarity_inputs(case, config, root, require_images=True)
    requested = config['embedding']['device']
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    device = 'cuda' if requested == 'auto' and torch.cuda.is_available() else ('cpu' if requested == 'auto' else requested)
    query = case / 'tmp/02_segmentation/rgb_semantic.png'
    baseline = case / 'tmp/04_pix2pix/ground_truth_pix2pix.png'
    items = [('query', '', query), ('exact_pose', '', baseline)]
    for group in config['candidate_folders']:
        folder = case / group
        if folder.is_dir():
            items.extend(('candidate', group, p) for p in sorted(folder.rglob('*')) if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if len(items) == 2:
        raise ValueError('No candidate images found')
    model = make_encoder(checkpoint, device)
    output = case / 'tmp/05_embeddings'
    output.mkdir(parents=True)
    results = case / 'results'
    rows = []
    for index, (kind, group, image) in enumerate(items):
        vector = encode(image, model, device)
        destination = output / (str(index).zfill(8) + '.npy')
        np.save(destination, vector)
        rows.append(dict(kind=kind, distance_group=group, image_path=image.relative_to(case).as_posix(), embedding_path=destination.relative_to(case).as_posix()))
        print(f'[Embedding {index+1}/{len(items)}] {image.name}')
    del model
    (results / '05_embeddings.json').write_text(json.dumps(dict(status='completed', checkpoint=str(checkpoint), device=device, count=len(rows), items=rows), indent=2), encoding='utf-8')
    reference = load_rgb(query)
    comparisons = rows[1:]
    fields = ['kind', 'distance_group', 'image_path', 'embedding_path']
    for row in comparisons:
        row['ssim'] = ssim_rgb(reference, load_rgb(case / row['image_path']))
    write_csv(results / '06_ssim.csv', comparisons, fields + ['ssim'])
    query_vector = np.load(case / rows[0]['embedding_path'], allow_pickle=False)
    for row in comparisons:
        row['cosine_similarity'] = cosine(query_vector, np.load(case / row['embedding_path'], allow_pickle=False))
    write_csv(results / '07_cosine.csv', comparisons, fields + ['cosine_similarity'])
    fields += ['ssim', 'cosine_similarity']
    write_csv(results / 'baseline_similarity.csv', comparisons[:1], fields)
    write_csv(results / 'candidate_similarity.csv', comparisons[1:], fields)
    print(f'Stages 5–7 completed: {len(items)} embeddings, {len(comparisons)} comparisons per metric.')
