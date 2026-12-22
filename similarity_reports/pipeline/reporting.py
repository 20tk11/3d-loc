"""PDF-only presentation of existing similarity results; no inference."""
import csv
import json
import math
import re
from pathlib import Path
from xml.sax.saxutils import escape

POSE = re.compile(r'lat(-?\d+(?:\.\d+)?)_lon(-?\d+(?:\.\d+)?).*?_azimut(-?\d+(?:\.\d+)?)', re.I)


def pose_errors(lat, lon, yaw, target_lat, target_lon, target_yaw):
    from geographiclib.geodesic import Geodesic
    inverse = Geodesic.WGS84.Inverse(lat, lon, target_lat, target_lon)
    distance = inverse['s12']
    bearing = math.radians(inverse['azi1'])
    return distance, distance * math.sin(bearing), distance * math.cos(bearing), (target_yaw - yaw + 180) % 360 - 180


def run_reports(case, config, database_only=False, *, candidate_only=False):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.lib.utils import ImageReader
    case = Path(case).resolve()
    results = case / 'results'
    query = case / 'tmp/02_segmentation/rgb_semantic.png'
    info = json.loads((results / '01_preprocessing.json').read_text(encoding='utf-8'))
    lat, lon = (float(info['position'][k]) for k in ('latitude', 'longitude'))
    yaw = float(info['orientation']['gimbal_yaw_deg'])
    def read(name):
        with (results / name).open(newline='', encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    if database_only:
        groups = {"database_top100": read("database_top100.csv")}
    else:
        candidates = read('candidate_similarity.csv')
        groups = {}
        if not candidate_only:
            baseline = read('baseline_similarity.csv')
            if len(baseline) != 1 or baseline[0]['kind'] != 'exact_pose':
                raise ValueError('Expected one exact-pose comparison')
            groups['ground_truth'] = baseline
        for group in config['candidate_folders']:
            rows = [r for r in candidates if r['distance_group'] == str(group)]
            if rows:
                groups[f'{group}m'] = rows
        if sum(len(r) for r in groups.values()) != len(candidates) + (0 if candidate_only else 1):
            raise ValueError('Candidate CSV contains unexpected distance groups')
    if not query.is_file():
        raise FileNotFoundError(query)
    prepared = {}
    for name, rows in groups.items():
        prepared[name] = []
        for row in rows:
            image = case / row['image_path']
            if not image.is_file():
                raise FileNotFoundError(image)
            if name == 'ground_truth':
                errors = (0., 0., 0., 0.)
            else:
                match = POSE.search(image.stem)
                if not match:
                    raise ValueError(f'Cannot parse candidate pose: {image.name}')
                errors = pose_errors(lat, lon, yaw, *map(float, match.groups()))
            scores = (float(row['cosine_similarity']), float(row['ssim']))
            if not all(math.isfinite(v) for v in (*scores, *errors)):
                raise ValueError(f'Non-finite metric: {image}')
            prepared[name].append((image, scores, errors))
    output = results / 'reports'
    output.mkdir(exist_ok=True)
    styles = getSampleStyleSheet()
    def picture(path):
        w, h = ImageReader(str(path)).getSize()
        scale = min(365/w, 290/h)
        return Image(str(path), width=w*scale, height=h*scale)
    for name, entries in prepared.items():
        orders = [('ssim', 1, 'SSIM descending'), ('similarity', 0, 'Cosine similarity descending')]
        if name == 'database_top100':
            orders = [('similarity', 0, 'Cosine similarity descending')]
        if name == 'ground_truth':
            orders = [('reference', 1, 'Exact pose')]
        for suffix, score_index, label in orders:
            entries = sorted(entries, key=lambda entry: (-entry[1][score_index], str(entry[0])))
            filename = name if name == 'ground_truth' else f'{name}_by_{suffix}'
            destination = output / (filename + '.pdf')
            temporary = output / (filename + '.tmp.pdf')
            story = []
            for i, (image, scores, errors) in enumerate(entries, 1):
                if i > 1:
                    story.append(PageBreak())
                story.append(Paragraph(f'{escape(case.name)} | {escape(name)} | {label} | {i}/{len(entries)}', styles['Heading2']))
                story.append(Table([[Paragraph('Query: RGB segmentation', styles['Heading3']), Paragraph('Input: '+escape(image.name), styles['Heading3'])], [picture(query), picture(image)]], colWidths=[390,390], style=[('VALIGN',(0,0),(-1,-1),'TOP'),('ALIGN',(0,1),(-1,-1),'CENTER')]))
                story.append(Spacer(1,12))
                values = [f'{scores[0]:.6f}', f'{scores[1]:.6f}', f'{errors[0]:.3f}', f'{errors[1]:+.3f}', f'{errors[2]:+.3f}', f'{errors[3]:+.3f}']
                t = Table([['Cosine similarity','SSIM','Distance (m)','Delta X (m)','Delta Y (m)','Delta azimuth (deg)'],values], colWidths=[130]*6)
                t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7edf3')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('ALIGN',(0,0),(-1,-1),'CENTER'),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8),('LINEBELOW',(0,1),(-1,1),.5,colors.grey)]))
                story.extend([t,Spacer(1,8),Paragraph('Input minus query; X = east, Y = north; azimuth = shortest signed difference. Distances use WGS84.', styles['Normal'])])
            try:
                SimpleDocTemplate(str(temporary), pagesize=landscape(A4), leftMargin=30,rightMargin=30,topMargin=25,bottomMargin=25).build(story)
                temporary.replace(destination)
            finally:
                if temporary.exists():
                    temporary.unlink()
            print(f'[PDF] {destination}')
