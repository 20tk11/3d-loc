"""Unmodified numerical preprocessing functions from supplied transform.py."""
import json
import math
import subprocess
from xml.etree import ElementTree
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ExifTags

def log(stage, **values):
    print(f"\n{'=' * 18} {stage} {'=' * 18}")
    for key, value in values.items():
        print(f"{key}: {value}")

def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Cannot write image: {path}")

def read_embedded_photo_metadata(image_path):
    with Image.open(image_path) as image:
        exif = image.getexif()
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        xmp = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
    raw = {"IFD0:Model": exif.get(272)}
    for tags, label in (((2, 1), "Latitude"), ((4, 3), "Longitude")):
        values, ref = tags
        if values in gps and ref in gps:
            sign = -1 if gps[ref] in ("S", "W") else 1
            raw["GPS:GPS" + label] = sign * sum(float(v) / 60**i for i, v in enumerate(gps[values]))
    if 6 in gps:
        raw["GPS:GPSAltitude"] = float(gps[6]) * (-1 if gps.get(5) in (1, b"\x01") else 1)
    if xmp:
        for node in ElementTree.fromstring(xmp.rstrip(b"\x00") if isinstance(xmp, bytes) else xmp).iter():
            for field, value in [*node.attrib.items(), (node.tag, node.text)]:
                if field.startswith("{http://www.dji.com/drone-dji/") and value:
                    raw["XMP-drone-dji:" + field.split("}", 1)[1]] = value
    return raw


def read_metadata(image_path, exiftool):
    with Image.open(image_path) as image:
        width, height = image.size

    command = [exiftool, '-j', '-n', '-G1', '-a', str(image_path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        raw = json.loads(result.stdout)[0]
    except FileNotFoundError:
        raw = read_embedded_photo_metadata(image_path)

    def get(*tags):
        for tag in tags:
            if tag in raw and raw[tag] not in (None, ''):
                return raw[tag]
        # Only accept unambiguous alternative group names.
        for tag in tags:
            suffix = tag.split(':')[-1]
            matches = [value for key, value in raw.items()
                       if key.split(':')[-1] == suffix and value not in (None, '')]
            if len(matches) == 1:
                return matches[0]
        return None

    def required(value, name):
        if value is None:
            matches = [k for k in raw if name.lower().replace(' ', '') in k.lower()]
            raise ValueError(f"Missing {name} in {image_path.name}. Related tags: {matches}. "
                             "Use an original DJI RGB JPEG with intact metadata.")
        return float(value)

    latitude = required(get('GPS:GPSLatitude', 'Composite:GPSLatitude'), 'GPSLatitude')
    longitude = required(get('GPS:GPSLongitude', 'Composite:GPSLongitude'), 'GPSLongitude')
    altitude_raw = required(get('XMP-drone-dji:AbsoluteAltitude', 'XMP:AbsoluteAltitude',
                                'GPS:GPSAltitude'), 'AbsoluteAltitude')
    yaw = required(get('XMP-drone-dji:GimbalYawDegree', 'XMP:GimbalYawDegree'), 'GimbalYawDegree')
    pitch = required(get('XMP-drone-dji:GimbalPitchDegree', 'XMP:GimbalPitchDegree'), 'GimbalPitchDegree')
    calibrated_focal = required(get('XMP-drone-dji:CalibratedFocalLength'), 'CalibratedFocalLength')
    cx = required(get('XMP-drone-dji:CalibratedOpticalCenterX'), 'CalibratedOpticalCenterX')
    cy = required(get('XMP-drone-dji:CalibratedOpticalCenterY'), 'CalibratedOpticalCenterY')
    dewarp_data = get('XMP-drone-dji:DewarpData')
    if not dewarp_data:
        raise ValueError('Missing DJI DewarpData: cannot safely undistort this image.')

    return {
        'source_file': {'name': image_path.name, 'path': str(image_path.resolve())},
        'original_image': {'width': width, 'height': height, 'aspect_ratio': width / height},
        'position': {
            'latitude': latitude, 'longitude': longitude,
            'absolute_altitude_original_m': altitude_raw,
            'relative_altitude_m': get('XMP-drone-dji:RelativeAltitude', 'XMP:RelativeAltitude'),
        },
        'orientation': {
            'gimbal_yaw_deg': yaw, 'gimbal_pitch_deg': pitch,
            'gimbal_roll_deg': get('XMP-drone-dji:GimbalRollDegree', 'XMP:GimbalRollDegree'),
            'flight_yaw_deg': get('XMP-drone-dji:FlightYawDegree'),
            'render_azimuth_deg': yaw, 'render_elevation_deg': -pitch,
        },
        'camera': {
            'model': get('IFD0:Model'),
            'focal_length_mm': get('ExifIFD:FocalLength'),
            'focal_length_35mm': get('ExifIFD:FocalLengthIn35mmFormat'),
            'calibrated_focal_length_px': calibrated_focal,
            'optical_center_x_px': cx, 'optical_center_y_px': cy,
            'dewarp_data': dewarp_data,
            'initial_K': [[calibrated_focal, 0.0, cx],
                          [0.0, calibrated_focal, cy], [0.0, 0.0, 1.0]],
            'initial_vfov_pinhole_estimate_deg': math.degrees(2 * math.atan(height / (2 * calibrated_focal))),
        },
        'raw_exiftool_metadata': raw,
    }

def fovs(K, width, height):
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    hfov = math.degrees(math.atan(cx / fx) + math.atan((width - cx) / fx))
    vfov = math.degrees(math.atan(cy / fy) + math.atan((height - cy) / fy))
    return hfov, vfov

def dewarp(image_path, output_path, info):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read {image_path}')
    h, w = image.shape[:2]
    camera = info['camera']
    K = np.array(camera['initial_K'], dtype=np.float64)
    parts = camera['dewarp_data'].split(';', 1)
    if len(parts) != 2:
        raise ValueError('Unexpected DJI DewarpData format (expected date;9 values).')
    values = [float(x.strip()) for x in parts[1].split(',')]
    if len(values) < 9:
        raise ValueError(f'Expected 9 DewarpData values, got {len(values)}')
    dist = np.asarray(values[4:9], dtype=np.float64)
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0)
    undistorted = cv2.undistort(image, K, dist, None, new_K)
    x, y, rw, rh = map(int, roi)
    if rw > 0 and rh > 0:
        undistorted = undistorted[y:y + rh, x:x + rw]
    else:
        x = y = 0
        rw, rh = w, h
    # Principal point must move with the ROI. The old script omitted this.
    adjusted_K = new_K.copy()
    adjusted_K[0, 2] -= x
    adjusted_K[1, 2] -= y
    dh, dw = undistorted.shape[:2]
    hfov, vfov = fovs(adjusted_K, dw, dh)
    save_image(output_path, undistorted)
    info['dewarped_image'] = {
        'file': str(output_path), 'width': dw, 'height': dh,
        'aspect_ratio': dw / dh, 'roi_xywh': [x, y, rw, rh],
        'new_camera_matrix_before_roi': new_K.tolist(),
        'camera_matrix_after_roi': adjusted_K.tolist(),
        'distortion_coefficients_k1_k2_p1_p2_k3': dist.tolist(),
        'hfov_deg': hfov, 'vfov_deg': vfov,
    }
    log('03 / DEWARP', input_size=f'{w} x {h}', roi_xywh=[x, y, rw, rh],
        output_size=f'{dw} x {dh}', distortion_coefficients=dist.tolist(),
        adjusted_camera_matrix=adjusted_K.tolist(), hfov_deg=hfov, vfov_deg=vfov,
        saved=output_path)
    return undistorted, adjusted_K

def crop_to_vfov(image, K, target_vfov, output_path, info):
    h, w = image.shape[:2]
    source_hfov, source_vfov = fovs(K, w, h)
    if not (0 < target_vfov <= source_vfov):
        raise ValueError(f'Cropping requires target VFOV <= source VFOV ({source_vfov:.6f} deg).')
    fy = float(K[1, 1])
    target_height = 2 * fy * math.tan(math.radians(target_vfov / 2))
    crop_h = min(h, max(1, round(target_height)))
    # Preserve source aspect ratio; the PyVista screenshot will use this exact crop size.
    crop_w = min(w, max(1, round(crop_h * w / h)))
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x0 = int(np.clip(round(cx - crop_w / 2), 0, w - crop_w))
    y0 = int(np.clip(round(cy - crop_h / 2), 0, h - crop_h))
    cropped = image[y0:y0 + crop_h, x0:x0 + crop_w]
    cropped_K = K.copy()
    cropped_K[0, 2] -= x0
    cropped_K[1, 2] -= y0
    actual_hfov, actual_vfov = fovs(cropped_K, crop_w, crop_h)
    save_image(output_path, cropped)
    info['vfov_matched_image'] = {
        'file': str(output_path), 'width': crop_w, 'height': crop_h,
        'aspect_ratio': crop_w / crop_h,
        'source_hfov_deg': source_hfov, 'source_vfov_deg': source_vfov,
        'target_vfov_deg': target_vfov,
        'actual_hfov_deg': actual_hfov, 'actual_vfov_deg': actual_vfov,
        'crop_xywh': [x0, y0, crop_w, crop_h],
        'camera_matrix_after_crop': cropped_K.tolist(),
        'principal_point_offset_from_image_center_px': [
            float(cropped_K[0, 2] - crop_w / 2),
            float(cropped_K[1, 2] - crop_h / 2),
        ],
    }
    log('04 / MATCH VFOV', source_vfov_deg=source_vfov,
        target_vfov_deg=target_vfov, actual_vfov_deg=actual_vfov,
        source_hfov_deg=source_hfov, actual_hfov_deg=actual_hfov,
        crop_xywh=[x0, y0, crop_w, crop_h], output_size=f'{crop_w} x {crop_h}',
        principal_point_px=[float(cropped_K[0, 2]), float(cropped_K[1, 2])],
        saved=output_path)
    return cropped
