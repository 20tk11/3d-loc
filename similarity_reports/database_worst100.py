"""Search all saved embeddings for the 100 lowest cosine scores; report actual pair loss."""
import argparse
import csv
import heapq
import json
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "test-pipeline"
sys.path.append(str(HERE.parent / "training"))

import numpy as np
import torch
from pipeline.similarity import cosine, load_rgb, ssim_rgb
from pipeline.reporting import POSE, pose_errors
from losses.weighted_contrastive_loss import metadata_similarity_from_gps, weighted_contrastive_loss


def run(case, config, margin=1.0):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Image, Spacer, PageBreak
    case = Path(case).resolve(strict=True)
    results = case / 'results'
    settings = config['database']
    embeddings = (ROOT / settings['embeddings_dir']).resolve(strict=True)
    images = (ROOT / settings['images_dir']).resolve(strict=True)
    manifest = json.loads((results / '05_embeddings.json').read_text(encoding='utf-8'))
    queries = [r for r in manifest['items'] if r['kind'] == 'query']
    if manifest['status'] != 'completed' or len(queries) != 1:
        raise ValueError('Expected one completed query embedding')
    query = np.load(case / queries[0]['embedding_path'], allow_pickle=False).reshape(-1)
    query_path = case / queries[0]['image_path']
    reference = load_rgb(query_path)
    info = json.loads((results / '01_preprocessing.json').read_text(encoding='utf-8'))
    lat, lon = (float(info['position'][k]) for k in ('latitude', 'longitude'))
    yaw = float(info['orientation']['gimbal_yaw_deg'])
    out = results / 'database_worst100'
    if out.exists():
        raise FileExistsError(f'Archive existing output first: {out}')
    shards = sorted(embeddings.rglob('*.pt'))
    if not shards:
        raise ValueError('No embedding shards found')
    heap, count = [], 0
    for shard in shards:
        data = torch.load(shard, map_location='cpu', weights_only=True)
        vectors = data['embeddings'].detach().numpy()
        paths, names = data['relative_paths'], data['filenames']
        if vectors.ndim != 2 or vectors.shape[1] != query.size or len(vectors) != len(paths) or len(paths) != len(names):
            raise ValueError(f'Invalid embedding alignment: {shard}')
        for index, (vector, relative, name) in enumerate(zip(vectors, paths, names)):
            score = cosine(query, vector)
            if not math.isfinite(score):
                raise ValueError(f'Non-finite cosine: {shard}, {index}')
            count += 1
            key = (-score, -count)
            if len(heap) < 100 or key > heap[0][:2]:
                item = (*key, str(data['folder']), str(relative), str(name), str(shard), index, vector.copy())
                if len(heap) < 100:
                    heapq.heappush(heap, item)
                else:
                    heapq.heapreplace(heap, item)
        print(f'[SCAN] {shard.name}: {count:,} embeddings', flush=True)
    if not heap:
        raise ValueError('Empty database')
    rows = []
    with torch.inference_mode():
        for rank, (negative, _, folder, relative, name, shard, index, vector) in enumerate(sorted(heap, reverse=True), 1):
            image = (images / folder / relative).resolve(strict=True)
            if not image.is_relative_to(images) or image.name != name or not image.is_file():
                raise ValueError(f'Invalid image mapping: {image}')
            match = POSE.search(image.stem)
            if not match:
                raise ValueError(f'Cannot parse pose: {image}')
            a,b,c = map(float, match.groups())
            distance, dx, dy, da = pose_errors(lat,lon,yaw,a,b,c)
            args = [torch.tensor([v], dtype=torch.float32) for v in (lat,lon,yaw,a,b,c)]
            weight = metadata_similarity_from_gps(*args)
            loss = weighted_contrastive_loss(torch.tensor(query).float().reshape(1,-1), torch.tensor(vector).float().reshape(1,-1), weight, margin=margin).item()
            rows.append(dict(rank=rank, image_path=str(image), cosine_similarity=-negative,
                ssim=ssim_rgb(reference,load_rgb(image)), distance_m=distance, delta_x_m=dx,
                delta_y_m=dy, delta_azimuth_deg=da, metadata_weight=weight.item(),
                weighted_contrastive_loss=loss, embedding_file=shard, embedding_index=index))
    out.mkdir()
    with (out/'worst100_by_cosine.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    styles=getSampleStyleSheet()
    def picture(path):
        w,h=ImageReader(str(path)).getSize(); scale=min(365/w,270/h)
        return Image(str(path),width=w*scale,height=h*scale)
    story=[]
    for row in rows:
        if story: story.append(PageBreak())
        story.append(Paragraph(f'{escape(case.name)} | Lowest cosine similarity | {row["rank"]}/{len(rows)}',styles['Heading2']))
        story.append(Table([[Paragraph('Query: RGB segmentation',styles['Heading3']),Paragraph('Input: '+escape(Path(row['image_path']).name),styles['Heading3'])],[picture(query_path),picture(row['image_path'])]],colWidths=[390,390],style=[('VALIGN',(0,0),(-1,-1),'TOP'),('ALIGN',(0,1),(-1,-1),'CENTER')]))
        story.append(Spacer(1,12))
        keys=['cosine_similarity','ssim','distance_m','delta_x_m','delta_y_m','delta_azimuth_deg','metadata_weight','weighted_contrastive_loss']
        labels=['Cosine similarity','SSIM','Distance (m)','Delta X (m)','Delta Y (m)','Delta azimuth (deg)','Metadata weight','Weighted loss']
        cells=[]
        for i in range(0,len(keys),2):
            cells.append([labels[i],f'{row[keys[i]]:.6f}',labels[i+1],f'{row[keys[i+1]]:.6f}'])
        story.append(Table(cells,colWidths=[220,170,220,170],style=[('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#e7edf3')),('FONTSIZE',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
        story.append(Spacer(1,8)); story.append(Paragraph('Ranked by cosine ascending; loss and SSIM are diagnostic only. X = east, Y = north.',styles['Normal']))
    SimpleDocTemplate(str(out/'worst100_by_cosine.pdf'),pagesize=landscape(A4),leftMargin=30,rightMargin=30,topMargin=25,bottomMargin=25).build(story)
    (out/'summary.json').write_text(json.dumps(dict(compared=count,reported=len(rows),ranking='cosine ascending',margin=margin),indent=2),encoding='utf-8')
    print(f'[DONE] Compared {count:,}; reported {len(rows)}: {out}')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path)
    parser.add_argument('--config',type=Path,default=HERE/'config.json')
    parser.add_argument('--margin',type=float,default=1.0)
    args=parser.parse_args()
    if not math.isfinite(args.margin) or args.margin <= 0: parser.error('Margin must be positive and finite')
    run(args.case,json.loads(args.config.read_text(encoding='utf-8')),args.margin)
