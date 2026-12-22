"""Report one query against every candidate in a CSV, using the original training loss.
CSV columns: image_path, cosine_similarity, ssim (optional).
Cosine is used to reconstruct unit-vector pairs; no model inference is performed.
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.append(str(Path(__file__).resolve().parents[1] / 'training'))

import torch
from losses.weighted_contrastive_loss import (
    metadata_similarity_from_gps, relative_displacement,
    circular_azimuth_difference, azimuth_weight, sideways_weight,
    forward_backward_weight, weighted_contrastive_loss,
)

POSE = re.compile(r'lat(-?\d+(?:\.\d+)?)_lon(-?\d+(?:\.\d+)?).*?_azimut(-?\d+(?:\.\d+)?)', re.I)


def run_loss_reports(case, input_csv, margin=1.0, pages_per_pdf=250):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Image, Spacer, PageBreak
    from reportlab.lib.utils import ImageReader
    case = Path(case).resolve()
    query = case / 'tmp/02_segmentation/rgb_semantic.png'
    if not query.is_file():
        raise FileNotFoundError(query)
    info = json.loads((case / 'results/01_preprocessing.json').read_text(encoding='utf-8'))
    lat, lon = (float(info['position'][k]) for k in ('latitude', 'longitude'))
    yaw = float(info['orientation']['gimbal_yaw_deg'])
    if pages_per_pdf < 1 or not math.isfinite(margin) or margin <= 0:
        raise ValueError('Invalid margin or pages_per_pdf')
    out = case / 'results/loss_reports'
    out.mkdir(parents=True, exist_ok=False)
    styles = getSampleStyleSheet()
    def picture(path):
        w, h = ImageReader(str(path)).getSize()
        scale = min(365/w, 250/h)
        return Image(str(path), width=w*scale, height=h*scale)
    def scalar(x):
        return torch.tensor([x], dtype=torch.float32)
    def flush(story, part):
        dest = out / f'comparisons_{part:05d}.pdf'
        SimpleDocTemplate(str(dest), pagesize=landscape(A4), leftMargin=30, rightMargin=30, topMargin=25, bottomMargin=25).build(story)
        print('[PDF]', dest)
    story, count, part = [], 0, 1
    total_loss = 0.0
    with Path(input_csv).open(newline='', encoding='utf-8-sig') as src, (out/'all_loss_results.csv').open('w', newline='', encoding='utf-8') as dst, torch.inference_mode():
        reader = csv.DictReader(src)
        fields = ['sideways_m','forward_m','distance_m','azimuth_difference_deg','azimuth_weight','sideways_weight','forward_weight','metadata_weight','embedding_distance','weighted_contrastive_loss','minimum_loss','excess_loss']
        if not {'image_path','cosine_similarity'} <= set(reader.fieldnames or []):
            raise ValueError('CSV requires image_path and cosine_similarity')
        writer = csv.DictWriter(dst, fieldnames=list(reader.fieldnames)+[f for f in fields if f not in reader.fieldnames])
        writer.writeheader()
        entries = []
        for row in reader:
            image = case / row['image_path']
            if not image.is_file():
                raise FileNotFoundError(image)
            match = POSE.search(image.stem)
            if not match:
                raise ValueError(f'Cannot parse pose: {image}')
            a,b,c = map(float, match.groups())
            cosine = float(row['cosine_similarity'])
            if not math.isfinite(cosine) or abs(cosine)>1.00001:
                raise ValueError(f'Invalid cosine: {cosine}')
            cosine = max(-1., min(1., cosine))
            qlat, qlon, qyaw, ilat, ilon, iyaw = map(scalar, (lat,lon,yaw,a,b,c))
            side, forward = relative_displacement(qlat,qlon,ilat,ilon,qyaw)
            delta = circular_azimuth_difference(qyaw,iyaw)
            weight = metadata_similarity_from_gps(qlat,qlon,qyaw,ilat,ilon,iyaw)
            # Any two unit vectors with this cosine have the same contrastive loss.
            z1 = torch.tensor([[1.,0.]])
            z2 = torch.tensor([[cosine, math.sqrt(max(0.,1.-cosine*cosine))]])
            loss = weighted_contrastive_loss(z1,z2,weight,margin=margin).item()
            w = weight.item()
            minimum = .5*margin**2*w*(1-w)
            values = [side.item(),forward.item(),math.hypot(side.item(),forward.item()),delta.item(),azimuth_weight(delta).item(),sideways_weight(side.abs()).item(),forward_backward_weight(forward).item(),w,math.sqrt(max(0.,2.-2.*cosine)),loss,minimum,loss-minimum]
            row.update(dict(zip(fields,values)))
            entries.append((loss, row, image, cosine, values))
        entries.sort(key=lambda entry: (-entry[0], str(entry[2])))
        for loss, row, image, cosine, values in entries:
            writer.writerow(row)
            count += 1
            total_loss += loss
            if story:
                story.append(PageBreak())
            story.append(Paragraph(f'{escape(case.name)} | Loss rank {count} (highest first)',styles['Heading2']))
            story.append(Table([[Paragraph('Query',styles['Heading3']),Paragraph('Input: '+escape(image.name),styles['Heading3'])],[picture(query),picture(image)]],colWidths=[390,390],style=[('VALIGN',(0,0),(-1,-1),'TOP'),('ALIGN',(0,1),(-1,-1),'CENTER')]))
            story.append(Spacer(1,10))
            metrics = [('Cosine similarity',cosine),('SSIM',row.get('ssim') or 'N/A')]+list(zip(fields,values))
            cells = [[str(k).replace('_',' '),f'{v:.6f}' if isinstance(v,float) else str(v)] for k,v in metrics]
            if len(cells)%2: cells.append(['',''])
            half=len(cells)//2
            table=Table([cells[i]+cells[i+half] for i in range(half)],colWidths=[220,170,220,170])
            table.setStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#edf2f6')),('FONTSIZE',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),5)])
            story.append(table)
            if count % pages_per_pdf == 0:
                flush(story,part); story=[]; part+=1
        if story: flush(story,part)
    (out/'summary.json').write_text(json.dumps({'pairs':count,'sort_order':'weighted_contrastive_loss descending','mean_loss':total_loss/count if count else None,'margin':margin,'loss_source':'original training loss; unit vectors reconstructed from CSV cosine'},indent=2))
    print('[DONE]',count,'comparisons')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case',type=Path)
    parser.add_argument('input_csv',type=Path)
    parser.add_argument('--margin',type=float,default=1.)
    parser.add_argument('--pages-per-pdf',type=int,default=250)
    args=parser.parse_args()
    run_loss_reports(args.case,args.input_csv,args.margin,args.pages_per_pdf)
