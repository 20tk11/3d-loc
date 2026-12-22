"""One-page visual report for the ten highest cosine matches."""
import math
from pathlib import Path

import numpy as np
from geographiclib.geodesic import Geodesic
from PIL import Image, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from skimage.metrics import structural_similarity


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def resolve_match(root, row):
    path = (root / row["folder"] / row["relative_path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Gallery image path escapes the image root: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Rank {row['rank']} gallery image missing: {path}. Check --gallery-image-dir.")
    return path


def match_stats(query_mask, candidate, row, lat, lon, yaw):
    comparison = candidate
    if candidate.size != query_mask.size:
        comparison = candidate.resize(query_mask.size, Image.Resampling.BICUBIC)
    ssim = structural_similarity(np.asarray(query_mask), np.asarray(comparison), channel_axis=2, data_range=255)
    distance = east = north = None
    if row["latitude"] is not None and row["longitude"] is not None:
        delta = Geodesic.WGS84.Inverse(lat, lon, row["latitude"], row["longitude"])
        distance = delta["s12"]
        bearing = math.radians(delta["azi1"])
        east, north = distance * math.sin(bearing), distance * math.cos(bearing)
    heading = row["azimuth_deg"]
    delta_yaw = None if yaw is None or heading is None else (heading - yaw + 180) % 360 - 180
    return ssim, distance, east, north, delta_yaw


def draw_image(pdf, image, x, y, w, h):
    image = image.copy()
    image.thumbnail((600, 600), Image.Resampling.LANCZOS)
    scale = min(w / image.width, h / image.height)
    iw, ih = image.width * scale, image.height * scale
    pdf.drawImage(ImageReader(image), x+(w-iw)/2, y+(h-ih)/2, iw, ih)


def draw_report(destination, query, mask, gallery_root, rows, lat, lon, yaw):
    width, height = landscape(A3)
    pdf = canvas.Canvas(destination, pagesize=(width, height))
    pdf.setTitle(f"{query.stem} | Top 10 cosine matches")
    pdf.setFont("Helvetica-Bold", 17)
    pdf.drawString(28, height-34, f"{query.stem} | Top {min(10, len(rows))} by cosine similarity")
    pdf.setFont("Helvetica", 9)
    pdf.drawString(28, height-51, "SSIM compares the query segmentation to the retrieved image. GPS offsets use WGS84.")
    query_rgb, query_mask = read_rgb(query), read_rgb(mask)
    w, h = (width-56)/4, (height-80)/3

    def fmt(value, pattern):
        return "n/a" if value is None else format(value, pattern)

    for i, row in enumerate([None, *rows[:10]]):
        x = 28+(i%4)*w
        y = height-63-(i//4+1)*h
        pdf.setStrokeColor(colors.HexColor("#cfd8e3"))
        pdf.roundRect(x+3,y+3,w-6,h-6,5)
        pdf.setFillColor(colors.black)
        pdf.setFont("Helvetica-Bold", 11)
        pdf.drawString(x+10,y+h-20,"Query RGB" if row is None else f"Rank {row['rank']}")
        if row is None:
            draw_image(pdf,query_rgb,x+10,y+65,w-20,h-94)
            pdf.setFont("Helvetica", 9)
            pdf.drawString(x+10,y+36,f"GPS {lat:.6f}, {lon:.6f}")
            pdf.drawString(x+10,y+20,f"Azimuth {fmt(yaw, '.1f')} deg")
            continue
        path = resolve_match(gallery_root, row)
        candidate = read_rgb(path)
        draw_image(pdf,candidate,x+10,y+70,w-20,h-99)
        ssim, distance, east, north, delta_yaw = match_stats(query_mask,candidate,row,lat,lon,yaw)
        pdf.setFont("Helvetica",8)
        text = path.name
        while len(text) > 5 and pdf.stringWidth(text,"Helvetica",8) > w-20:
            text = text[:-4] + "..."
        pdf.drawString(x+10,y+58,text)
        pdf.setFillColor(colors.HexColor("#e7edf3"))
        pdf.rect(x+8,y+9,w-16,43,fill=1,stroke=0)
        pdf.setFillColor(colors.black)
        pdf.setFont("Helvetica",9)
        pdf.drawString(x+13,y+40,f"Cosine {row['cosine']:.6f}    SSIM {ssim:.6f}")
        pdf.drawString(x+13,y+27,f"Distance {fmt(distance, '.3f')} m    dAz {fmt(delta_yaw, '+.3f')} deg")
        pdf.drawString(x+13,y+14,f"dX east {fmt(east, '+.3f')} m    dY north {fmt(north, '+.3f')} m")
    pdf.save()
