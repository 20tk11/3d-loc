import cv2
import numpy as np
import pygeodesy
from pygeodesy.ellipsoidalKarney import LatLon
from lib.scene_renderer import SceneRenderer
from .preprocessing import log, save_image

def correct_altitude(info, geoid_file):
    geoid = pygeodesy.GeoidKarney(str(geoid_file))
    pos = info['position']
    geoid_height = float(geoid(LatLon(pos['latitude'], pos['longitude'])))
    corrected = pos['absolute_altitude_original_m'] - geoid_height
    pos['egm2008_geoid_undulation_m'] = geoid_height
    pos['render_altitude_geoid_corrected_m'] = corrected
    log('02 / GEOID', latitude=pos['latitude'], longitude=pos['longitude'],
        original_altitude_m=pos['absolute_altitude_original_m'],
        geoid_undulation_m=geoid_height, render_altitude_m=corrected)

def render_environment(info, output_path, city, environment_cache):
    pos = info['position']
    ori = info['orientation']
    match = info['vfov_matched_image']
    # This is the target FOV. Pixel rounding makes actual cropped FOV differ slightly.
    vfov = match['target_vfov_deg']
    renderer = SceneRenderer(city=city, saveLocation=str(environment_cache))
    try:
        renderer.buildEnvironment()
        # Render at same pixel dimensions/aspect as cropped photograph.
        renderer.plotter.window_size = [960, 720]
        rgb = renderer.create_mask(
            coords=(pos['latitude'], pos['longitude']),
            azimuth=ori['render_azimuth_deg'],
            elev_angle=ori['render_elevation_deg'],
            cam_height=pos['render_altitude_geoid_corrected_m'],
            vfov=vfov,
        )
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        if rgb.ndim != 3:
            raise RuntimeError(f'Unexpected screenshot shape: {rgb.shape}')
        if rgb.shape[2] == 4:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGR)
        else:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        save_image(output_path, bgr)
        cam = renderer.plotter.camera
        info['render'] = {
            'file': str(output_path), 'city': city,
            'width': int(bgr.shape[1]), 'height': int(bgr.shape[0]),
            'aspect_ratio': float(bgr.shape[1] / bgr.shape[0]),
            'vfov_deg': float(cam.view_angle),
            'latitude': pos['latitude'], 'longitude': pos['longitude'],
            'camera_height_m': pos['render_altitude_geoid_corrected_m'],
            'azimuth_deg': ori['render_azimuth_deg'],
            'elevation_deg': ori['render_elevation_deg'],
            'camera_position_projected': list(map(float, cam.position)),
            'camera_focal_point_projected': list(map(float, cam.focal_point)),
            'camera_view_up': list(map(float, cam.up)),
            'scene_bounds': list(map(float, renderer.plotter.bounds)),
            'projection_note': 'SceneRenderer uses symmetric VTK perspective frustum; off-axis principal-point shift is not applied.',
        }
        log('05 / 3D RENDER', coordinates=[pos['latitude'], pos['longitude']],
            height_m=pos['render_altitude_geoid_corrected_m'],
            azimuth_deg=ori['render_azimuth_deg'],
            elevation_deg=ori['render_elevation_deg'],
            vfov_deg=cam.view_angle, resolution=f'{bgr.shape[1]} x {bgr.shape[0]}',
            camera_position=cam.position, camera_focal_point=cam.focal_point,
            scene_bounds=renderer.plotter.bounds, saved=output_path)
    finally:
        renderer.plotter.close()
