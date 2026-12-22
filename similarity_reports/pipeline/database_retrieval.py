"""Global exact cosine search using existing database vectors, one shard at a time."""
import csv
import heapq
import json
import math
from pathlib import Path
import numpy as np
from .similarity import cosine, load_rgb, ssim_rgb


def run_database(case, config, root):
    import torch
    from .reporting import run_reports
    settings = config['database']
    embeddings_dir = (root / settings['embeddings_dir']).resolve(strict=True)
    images_dir = (root / settings['images_dir']).resolve(strict=True)
    shards = sorted(embeddings_dir.rglob('*.pt'))
    if not shards:
        raise ValueError(f'No .pt shards in {embeddings_dir}')
    results = case / 'results'
    manifest = json.loads((results / '05_embeddings.json').read_text(encoding='utf-8'))
    queries = [r for r in manifest['items'] if r['kind'] == 'query']
    if manifest['status'] != 'completed' or len(queries) != 1:
        raise ValueError('Expected one completed query embedding')
    query = np.load(case / queries[0]['embedding_path'], allow_pickle=False).reshape(-1)
    reference = load_rgb(case / queries[0]['image_path'])
    heap = []
    count = 0
    for shard in shards:
        data = torch.load(shard, map_location='cpu', weights_only=True)
        vectors = data['embeddings'].detach().numpy()
        paths = data['relative_paths']
        names = data['filenames']
        folder = data['folder']
        if vectors.ndim != 2 or vectors.shape[1] != query.size or len(vectors) != len(paths) or len(paths) != len(names):
            raise ValueError(f'Invalid embedding alignment: {shard}')
        for index, (vector, relative, name) in enumerate(zip(vectors, paths, names)):
            # Preserve the existing scalar float32 cosine implementation exactly.
            score = cosine(query, vector)
            if not math.isfinite(score):
                raise ValueError(f'Non-finite score: {shard}, row {index}')
            count += 1
            item = (score, -count, str(folder), str(relative), str(name), str(shard), index)
            if len(heap) < 100:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
        print(f'[Database] {shard.name}: {len(vectors)} vectors; total {count}')
    rows = []
    for rank, (score, _, folder, relative, name, shard, index) in enumerate(sorted(heap, reverse=True), 1):
        image = (images_dir / folder / relative).resolve()
        if not image.is_relative_to(images_dir) or image.name != name:
            raise ValueError(f'Invalid image mapping: {folder}/{relative}, expected {name}')
        if not image.is_file():
            raise FileNotFoundError(f'Rank {rank}: {image}')
        rows.append(dict(rank=rank, image_path=str(image), cosine_similarity=score,
                         ssim=ssim_rgb(reference, load_rgb(image)), embedding_file=shard, embedding_index=index))
    if not rows:
        raise ValueError('No database embeddings found')
    path = results / 'database_top100.csv'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    run_reports(case, config, database_only=True)
    print(f'[Database] Compared {count} embeddings; reported {len(rows)} matches.')
