import re
import math
import osmnx as ox
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree  # pyright: ignore[reportAttributeAccessIssue]
from shapely.geometry.base import BaseGeometry
from shapely.geometry import Point
from pathlib import Path
from geopy.distance import geodesic
import pyproj
import imageio.v3 as iio
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from datetime import datetime
import json
import random



class SceneRenderer:
    images = []

    def __init__(self, city, saveLocation):
        self.saveLocation = saveLocation
        self.city = city
        self.images = []
        self.images_nbytes = 0
        self.proj = pyproj.Transformer.from_crs(4326, 3346, always_xy=True)
        self.profile_totals = np.zeros(3, dtype=np.float64)
        self.profile_count = 0
        self._last_coords = None
        self._last_xy = None
        self._direction_cache = {}
        self._last_coords = None
        self._last_xy = (0.0, 0.0)
        self._direction_cache = {}

        # Setup, clipping, rendering, screenshot
        self.mask_times = np.zeros(4, dtype=np.float64)
        self.mask_count = 0

    def _to_float_maybe(self, v):
        """Return float from messy OSM value or None."""
        if v is None:
            return None
        if isinstance(v, (int, float)):
            # reject NaN/inf and non-positive
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                return None
            return float(v)

        s = str(v).strip().lower()
        if not s or s in ("none", "null", "nan"):
            return None

        # normalize common formatting
        s = s.replace(",", ".")  # "10,5" -> "10.5"
        s = (
            s.replace("meters", "m")
            .replace("meter", "m")
            .replace("metres", "m")
            .replace("metre", "m")
        )

        # extract first number (handles "10 m", "~10", "12;15", "8-10", "3 storeys")
        nums = re.findall(r"[-+]?\d*\.?\d+", s)
        if not nums:
            return None

        try:
            return float(nums[0])
        except ValueError:
            return None

    def build_terrain_tree(self, terrain):
        pts = terrain.points
        tree = cKDTree(pts[:, :2])
        return tree, pts[:, 2]

    def terrain_height_at_xy(self, tree, terrain_z, xy):
        _, idx = tree.query(xy)
        return terrain_z[idx]

    def get_city_centroid_W(self, country="Lithuania"):
        query = self.city if country is None else f"{self.city}, {country}"

        if self.city == "Klaipėda":
            return 55.704038, 21.167810
        if self.city == "Marijampolė":
            return 54.548870, 23.343090
        if self.city == "Tauragė":
            return 55.24841, 22.28568
        if self.city == "Telšiai":
            return 55.97554, 22.23763
        if self.city == "Utena":
            return 55.50146, 25.60657

        gdf = ox.geocode_to_gdf(query)
        gdf_proj = gdf.to_crs(gdf.estimate_utm_crs())
        geometry = gdf_proj.geometry.iloc[0]

        if not isinstance(geometry, BaseGeometry):
            raise TypeError("Expected a Shapely geometry")

        centroid = geometry.centroid

        centroid_wgs84 = gdf_proj.set_geometry([centroid], crs=gdf_proj.crs).to_crs(
            4326
        )
        point = centroid_wgs84.geometry.iloc[0]

        point = centroid_wgs84.geometry.iloc[0]

        if not isinstance(point, Point):
            raise TypeError("Expected a Shapely Point")

        if point.is_empty:
            raise ValueError("The centroid is empty")

        return float(point.y), float(point.x)

    def get_height(self, row, default_height=10.0, meters_per_level=3.0):
        # 1) explicit height (meters)
        h = self._to_float_maybe(row.get("height"))
        if h is not None and h > 0:
            return h

        # 2) building levels -> estimate height
        levels = self._to_float_maybe(row.get("building:levels"))
        if levels is not None and levels > 0:
            return levels * meters_per_level

        # 3) fallback
        return float(default_height)

    def clip_to_bounds(self, bounds, meshes, invert=False):
        clipped_meshes = []

        for mesh in meshes:
            clipped = mesh.clip_box(bounds, invert=invert)
            clipped_meshes.append(clipped.extract_surface(algorithm="dataset_surface"))
        # clipped_meshes = meshes.clip_box(bounds, invert=invert)
        return clipped_meshes

    def generate_env_model(self, coords, radius, azimuth=0, cache_dir="mesh_cache"):
        buildings = pv.read(f"meshes/{self.city}/buildings.vtp")
        # water = pv.read(f"meshes/{self.city}/water.vtp")
        # green = pv.read(f"meshes/{self.city}/green.vtp")
        terrain = pv.read(f"meshes/{self.city}/terrain.vts")
        roads = pv.read(f"meshes/{self.city}/roads.vtp")

        tmptree, tmpterrain_z = self.build_terrain_tree(terrain)
        std = self.terrain_height_at_xy(
            tmptree, tmpterrain_z, self.get_city_centroid_W()
        )
        self.height_adj = std

        print(self.height_adj)
        print(self.get_city_centroid_W())
        plotter = pv.Plotter(
            off_screen=True,
            window_size=[960, 720],
        )
        plotter.disable_anti_aliasing()
        plotter.disable_depth_peeling()  # pyright: ignore[reportCallIssue]

        plotter.set_background([170, 220, 220])  # pyright: ignore[reportArgumentType]

        plotter.add_mesh(
            buildings,
            scalars="surface_type",
            clim=[0, 1],
            cmap=["yellow", "orange"],
            show_edges=False,
            lighting=False,
            smooth_shading=False,
        )
        print("Buildings plotted")

        # if water is not None:
        #     plotter.add_mesh(
        #         water,
        #         color="blue",
        #         show_edges=False,
        #         lighting=False,
        #         smooth_shading=False,
        #     )

        # if green is not None:
        #     plotter.add_mesh(
        #         green,
        #         color="green",
        #         show_edges=False,
        #         lighting=False,
        #         smooth_shading=False,
        #     )

        plotter.add_mesh(
            terrain,
            cmap="terrain",
            color=[170, 220, 220],
            lighting=False,
            smooth_shading=True,
            show_edges=False,
        )
        plotter.add_mesh(
            roads, color="white", show_edges=False, lighting=False, smooth_shading=False
        )

        print("Roads+terrain plotted")
        plotter.remove_scalar_bar()  # pyright: ignore[reportCallIssue]
        return plotter

    def get_osm_data(self, coords, radius=300):
        buildings = ox.features_from_point(
            coords, dist=radius, tags={"building": True, "building:part": True}
        )
        print(f"Downloaded {len(buildings)} buildings")
        roads = ox.graph_from_point(coords, dist=radius, network_type="all")
        print(f"Downloaded {len(roads.edges)} roads")
        try:
            water = ox.features_from_point(
                coords, dist=radius, tags={"natural": "water", "landuse": "basin"}
            )
            print(f"Downloaded {len(water)} water bodies")
        except:
            water = None
        green_land = ox.features_from_point(
            coords,
            dist=radius,
            tags={
                "landuse": [
                    "grass",
                    "meadow",
                    "allotments",
                    "forest",
                    "greenery",
                    "cemetery",
                    "flowerbed",
                ],
                "landcover": ["grass", "trees"],
                "leisure": ["garden", "park", "pitch"],
            },
        )
        # landuse: "animal_keeping", "flowerbed", "village_green", "greenhouse_horticulture", "recreation_ground", "greenery", "orchard", "plant_nursery", "vineyard", "cemetery"

        print(f"Downloaded {len(green_land)} green lands")

        # epsg=3346
        buildings = buildings.to_crs(epsg=3346)
        buildings["height_m"] = buildings.apply(self.get_height, axis=1)
        roads = ox.project_graph(roads, to_crs="epsg:3346")
        if not water is None:
            water = water.to_crs(epsg=3346)
        green_land = green_land.to_crs(epsg=3346)

        return buildings, roads, water, green_land

    def split_mesh_to_cells(
        self, mesh, xmin, ymin, xmax, ymax, zmin, zmax, cell_size=100.0
    ):
        if mesh is None:
            return []

        # normalize to list
        if not isinstance(mesh, list):
            mesh = [mesh]

        x_edges = np.arange(xmin, xmax + cell_size, cell_size)
        y_edges = np.arange(ymin, ymax + cell_size, cell_size)

        parts = []

        for m in mesh:

            if m is None or m.n_points == 0 or m.n_cells == 0:
                continue

            for row in range(len(y_edges) - 1):
                for col in range(len(x_edges) - 1):

                    cxmin = x_edges[col]
                    cxmax = x_edges[col + 1]
                    cymin = y_edges[row]
                    cymax = y_edges[row + 1]

                    try:
                        clipped_parts = self.clip_to_bounds(
                            (cxmin, cxmax, cymin, cymax, zmin, zmax),
                            [m],
                        )

                        for part in clipped_parts:
                            if part.n_points == 0 or part.n_cells == 0:
                                continue

                            parts.append(part)

                    except Exception as e:
                        print(f"split_mesh_to_cells skip cell ({row},{col}): {e}")

        return parts

    def buildEnvironment(self):
        plotter = self.generate_env_model(
            coords=(self.get_city_centroid_W()), radius=4000
        )
        self.plotter = plotter

    def generate_single_image(
        self,
        lat,
        lon,
        height,
        angle,
        vfov,
        azimut=0.1,
        step_count=20,
        step_meters=10,
        ground=0,
    ):
        height_base = self.height_adj + height

        tmpangle = angle
        if angle == 90:
            tmpangle = 89.999999999

        root_dir = Path(f"{self.saveLocation}/{self.city.lower()}_single")
        root_dir.mkdir(parents=True, exist_ok=True)

        saved_paths = []

        for step in range(step_count + 1):  # includes start image
            distance_m = step * step_meters

            dest = geodesic(meters=distance_m).destination(
                point=(lat, lon), bearing=azimut
            )

            step_lat = dest.latitude
            step_lon = dest.longitude

            point_name = (
                f"single_step{step:03d}"
                f"_lat{step_lat:.5f}_lon{step_lon:.5f}"
                f"_angle{angle}_height{height}_vfov{vfov}"
                f"_azimut{azimut}_dist{distance_m}m_INTER1"
            )

            output_path = root_dir / f"{point_name}.png"

            img = self.create_mask(
                (step_lat, step_lon),
                azimut if ground == 0 else 0,
                tmpangle,
                height_base,
                vfov,
                point_name,
            )

            iio.imwrite(output_path, img)
            saved_paths.append(output_path)

            print(f"Saved screenshot {step}/{step_count}: {output_path}")

        return saved_paths

    def create_mask(
        self,
        coords,
        azimuth,
        elev_angle,
        cam_height,
        vfov,
        file_out=None,
    ):
        t0 = time.perf_counter()

        lat, lon = coords

        # Your loop renders 24 directions at the same location.
        # Transform that location only once.
        coords_key = (lat, lon)
        if coords_key != self._last_coords:
            self._last_xy = self.proj.transform(lon, lat)
            self._last_coords = coords_key

        cx, cy = self._last_xy

        # Reuse direction calculations across locations.
        direction_key = (azimuth % 360, elev_angle)
        direction = self._direction_cache.get(direction_key)

        if direction is None:
            az = math.radians(direction_key[0])
            el = math.radians(elev_angle)
            horizontal = 800.0 * math.cos(el)

            direction = (
                horizontal * math.sin(az),
                horizontal * math.cos(az),
                -800.0 * math.sin(el),
            )

            # Bound cache size if you later use random camera angles.
            if len(self._direction_cache) >= 1024:
                self._direction_cache.clear()

            self._direction_cache[direction_key] = direction

        dx, dy, dz = direction

        plotter = self.plotter
        camera = plotter.camera

        # Use VTK setters, then reset clipping once below.
        camera.SetPosition(cx, cy, cam_height)
        camera.SetFocalPoint(cx + dx, cy + dy, cam_height + dz)
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.SetViewAngle(float(vfov))

        # Tell PyVista this camera has been configured explicitly.
        camera.is_set = True

        t1 = time.perf_counter()

        plotter.renderer.ResetCameraClippingRange()
        t2 = time.perf_counter()

        plotter.render()
        t3 = time.perf_counter()

        img = plotter.screenshot(return_img=True)
        t4 = time.perf_counter()

        self.mask_times[0] += t1 - t0
        self.mask_times[1] += t2 - t1
        self.mask_times[2] += t3 - t2
        self.mask_times[3] += t4 - t3
        self.mask_count += 1

        if self.mask_count % 1000 == 0:
            ms = self.mask_times * (1000.0 / self.mask_count)
            print(
                f"create_mask: {ms.sum():.2f} ms/image | "
                f"setup: {ms[0]:.2f} | "
                f"clipping: {ms[1]:.2f} | "
                f"render: {ms[2]:.2f} | "
                f"capture: {ms[3]:.2f}"
            )

        return img

    def preprocess_training_subset(self, grid, subset, angle=30, height=100):
        """Match JSON2 samples to full-precision JSON1 points, preserving JSON2 order."""
        import re
        from pathlib import Path

        tar_re = re.compile(r"^row_(\d+)_cell_(\d+)_lat[^/\\]+\.tar$")
        image_re = re.compile(
            r"^lat(-?\d+(?:\.\d+)?)_lon(-?\d+(?:\.\d+)?)_"
            r"angle(-?\d+(?:\.\d+)?)_height(-?\d+(?:\.\d+)?)_"
            r"azimut(-?\d+(?:\.\d+)?)\.png$"
        )

        cells = {(int(c["row"]), int(c["col"])): c for c in grid["cells"]}
        point_index = {}
        for cell_key, cell in cells.items():
            index = {}
            for point in cell["points"]:
                lat, lon = point
                key = (f"{lat:.5f}", f"{lon:.5f}")
                index.setdefault(key, []).append((float(lat), float(lon)))
            point_index[cell_key] = index

        samples = []
        errors = []
        seen = set()
        for i, sample in enumerate(subset["samples"]):
            tar = Path(sample["tar"]).name
            filename = Path(sample["file"]).name
            tm = tar_re.fullmatch(tar)
            fm = image_re.fullmatch(filename)
            if tm is None or fm is None:
                errors.append(
                    f"Sample {i}: invalid tar/filename: {tar!r}, {filename!r}"
                )
                continue

            row, col = map(int, tm.groups())
            lat_s, lon_s, file_angle, file_height, az_s = fm.groups()
            if float(file_angle) != float(angle) or float(file_height) != float(height):
                errors.append(
                    f"Sample {i}: {filename} disagrees with constant angle={angle}, height={height}"
                )
                continue

            cell_key = (row, col)
            key = (f"{float(lat_s):.5f}", f"{float(lon_s):.5f}")
            matches = point_index.get(cell_key, {}).get(key, [])
            if len(matches) != 1:
                errors.append(
                    f"Sample {i}: expected 1 point in cell {cell_key}, got {len(matches)}: {filename}"
                )
                continue

            if filename in seen:
                errors.append(f"Sample {i}: duplicate output filename: {filename}")
                continue
            seen.add(filename)
            samples.append(
                {
                    "coordinates": matches[0],
                    "azimuth": float(az_s),
                    "filename": filename,
                    "row": row,
                    "col": col,
                }
            )

        if errors:
            raise ValueError(
                f"Failed to match {len(errors)} of {len(subset['samples'])} samples:\n"
                + "\n".join(errors[:10])
            )

        print(
            f"[PREPROCESS] Matched {len(samples):,} samples in "
            f"{len({(s['row'], s['col']) for s in samples}):,} cells",
            flush=True,
        )

        return samples

    def generate_images_from_subset(
        self,
        grid_json,
        subset_json,
        vfov=50,
        workers=6,
        max_pending=12,
        batch_size=2500,
        angle=30,
        height=100,
        validate_images=True,
    ):
        """Render JSON2 selections using JSON1 positions and original camera logic.

        Image filenames are unchanged. Samples stay in JSON2 order.
        The first rendered frame is validated before writing anything.
        """
        from concurrent.futures import ThreadPoolExecutor
        from collections import deque
        from pathlib import Path
        import json
        import time
        import numpy as np
        import imageio.v3 as iio

        if workers < 1 or max_pending < 1 or batch_size < 1:
            raise ValueError("workers, max_pending and batch_size must be positive")
        if getattr(self, "plotter", None) is None:
            raise RuntimeError(
                "Call buildEnvironment() before generate_images_from_subset()"
            )
        if not hasattr(self, "height_adj"):
            raise RuntimeError("self.height_adj is not set; check buildEnvironment()")

        def load_json(source):
            if isinstance(source, (str, Path)):
                with open(source, encoding="utf-8") as f:
                    return json.load(f)
            return source

        grid = load_json(grid_json)
        subset = load_json(subset_json)
        samples = self.preprocess_training_subset(
            grid, subset, angle=angle, height=height
        )
        total = len(samples)
        batches = (total + batch_size - 1) // batch_size
        root = Path(self.saveLocation)
        root.mkdir(parents=True, exist_ok=True)

        # Exactly the original camera convention: a single adjusted height.
        camera_height = float(self.height_adj) + float(height)
        render_angle = 89.999999999 if float(angle) == 90 else float(angle)
        print(
            f"[CAMERA] city={self.city} | reference_z={self.height_adj:.3f} | "
            f"camera_z={camera_height:.3f} | angle={render_angle} | vfov={vfov}",
            flush=True,
        )

        # Check first view before writing a dataset. A flat image is usually a bad scene/camera.
        if samples and validate_images:
            first = samples[0]
            x, y = self.proj.transform(first["coordinates"][1], first["coordinates"][0])
            xmin, xmax, ymin, ymax, _, _ = self.plotter.bounds
            if not (xmin <= x <= xmax and ymin <= y <= ymax):
                raise RuntimeError(
                    f"First sample ({x:.1f}, {y:.1f}) is outside loaded scene XY bounds "
                    f"{self.plotter.bounds}. Verify that Kaunas grid and meshes match."
                )
            preview = self.create_mask(
                first["coordinates"],
                first["azimuth"],
                render_angle,
                camera_height,
                vfov,
                Path(first["filename"]).stem,
            )
            rgb = np.asarray(preview)[..., :3].astype(np.float32)
            spread = float(rgb.std(axis=(0, 1)).max())
            print(f"[VALIDATION] First image channel std={spread:.3f}", flush=True)
            if spread < 2.0:
                raise RuntimeError(
                    f"First rendered image is nearly uniform (std={spread:.3f}). "
                    "Stopped before saving images. Check camera height, mesh bounds, "
                    "scene visibility, and rendering backend."
                )
            del preview

        pending = deque()
        saved = skipped = bytes_written = 0
        start = time.perf_counter()

        def write_png(path, img):
            temp = path.with_name(path.stem + ".partial.png")
            try:
                iio.imwrite(temp, img)
                nbytes = temp.stat().st_size
                temp.replace(path)
                return nbytes
            finally:
                temp.unlink(missing_ok=True)

        def collect_one():
            nonlocal saved, bytes_written
            future = pending.popleft()
            bytes_written += future.result()
            saved += 1
            if saved % 1000 == 0:
                report("[PROGRESS]")

        def report(label):
            elapsed = time.perf_counter() - start
            done = saved + skipped
            print(
                f"{label} {done:,}/{total:,} ({100 * done / total if total else 100:.1f}%) "
                f"| saved={saved:,} | skipped={skipped:,} "
                f"| new={bytes_written / 1e9:.3f} GB "
                f"| elapsed={elapsed / 60:.2f} min "
                f"| speed={saved / elapsed if elapsed else 0:.2f} img/s",
                flush=True,
            )

        print(
            f"[START] {total:,} images, {batches:,} batches -> {root.resolve()}",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for bi in range(batches):
                batch_dir = root / f"batch-{bi + 1}"
                batch_dir.mkdir(parents=True, exist_ok=True)
                batch = samples[bi * batch_size : (bi + 1) * batch_size]
                batch_start = time.perf_counter()
                saved_before, skipped_before = saved, skipped
                print(
                    f"[START BATCH {bi + 1}/{batches}] {len(batch):,} views", flush=True
                )

                for sample in batch:
                    path = batch_dir / sample["filename"]
                    if path.exists():
                        skipped += 1
                        continue

                    # Keep VTK/PyVista rendering on this thread; only PNG encoding is parallel.
                    img = self.create_mask(
                        sample["coordinates"],
                        sample["azimuth"],
                        render_angle,
                        camera_height,
                        vfov,
                        Path(sample["filename"]).stem,
                    )
                    if validate_images:
                        rgb = np.asarray(img)[..., :3].astype(np.float32)
                        spread = float(rgb.std(axis=(0, 1)).max())
                        if spread < 2.0:
                            while pending:
                                collect_one()
                            raise RuntimeError(
                                f"Nearly uniform render for {sample['filename']} "
                                f"(std={spread:.3f}) at {sample['coordinates']}. "
                                "Stopped generation."
                            )

                    pending.append(executor.submit(write_png, path, img.copy()))
                    if len(pending) >= max_pending:
                        collect_one()
                    del img

                while pending:
                    collect_one()
                print(
                    f"[DONE BATCH {bi + 1}/{batches}] "
                    f"saved={saved - saved_before:,} "
                    f"skipped={skipped - skipped_before:,} "
                    f"time={time.perf_counter() - batch_start:.2f}s",
                    flush=True,
                )
                report("[OVERALL]")

        report("[FINISHED]")
        return {
            "saved": saved,
            "skipped": skipped,
            "total_requested": total,
            "batches": batches,
            "png_bytes": bytes_written,
            "elapsed_seconds": time.perf_counter() - start,
            "output_dir": str(root),
        }

    def generate_images(
        self,
        grid,
        min_col,
        max_col,
        height,
        angle,
        vfov,
        ground,
        workers=6,
        max_pending=12,
    ):
        if ground not in (0, 1):
            raise ValueError("ground must be 0 or 1")
        if workers < 1 or max_pending < 1:
            raise ValueError("workers and max_pending must be positive")
        if min_col > max_col:
            raise ValueError("min_col must not exceed max_col")

        root_dir = Path(self.saveLocation)
        root_dir.mkdir(parents=True, exist_ok=True)

        cells = [cell for cell in grid["cells"] if min_col <= cell["col"] <= max_col]

        azimuths = range(0, 360, 15) if ground == 0 else (0,)
        total_views = sum(len(cell["points"]) for cell in cells) * len(azimuths)

        height_base = self.height_adj + height
        render_angle = 89.999999999 if angle == 90 else angle

        pending = deque()
        pending_paths = set()
        saved = skipped = disk_bytes = 0
        start_time = time.perf_counter()

        def report(label):
            elapsed = time.perf_counter() - start_time
            completed = saved + skipped
            percent = 100 * completed / total_views if total_views else 100
            speed = saved / elapsed if elapsed else 0.0

            print(
                f"{label} | "
                f"Progress: {completed:,}/{total_views:,} ({percent:.1f}%) | "
                f"Saved: {saved:,} | Skipped: {skipped:,} | "
                f"New PNGs: {disk_bytes / 1e9:.3f} GB | "
                f"Elapsed: {elapsed / 60:.2f} min | "
                f"Speed: {speed:.2f} saved img/s",
                flush=True,
            )

        def write_png(path, image):
            temporary = path.with_name(path.stem + ".partial.png")
            try:
                iio.imwrite(temporary, image)
                size = temporary.stat().st_size
                temporary.replace(path)
                return size
            finally:
                temporary.unlink(missing_ok=True)

        def collect_one():
            nonlocal saved, disk_bytes

            future, path = pending.popleft()
            disk_bytes += future.result()  # Raise if saving failed.
            pending_paths.remove(path)
            saved += 1

            if saved % 1000 == 0:
                report("[PROGRESS]")

        print(
            f"Output: {root_dir.resolve()}\n"
            f"Selected directories: {len(cells):,} | "
            f"Requested views: {total_views:,}",
            flush=True,
        )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for cell_index, cell in enumerate(cells, start=1):
                row, col = cell["row"], cell["col"]
                lat, lon = cell["center"]

                cell_dir = root_dir / (
                    f"row_{row}_cell_{col}" f"_lat{lat:.5f}_lon{lon:.5f}"
                )
                cell_dir.mkdir(parents=True, exist_ok=True)

                cell_start = time.perf_counter()
                saved_before = saved
                skipped_before = skipped
                cell_views = len(cell["points"]) * len(azimuths)

                print(
                    f"\n[START {cell_index}/{len(cells)}] "
                    f"Row {row}, column {col} | "
                    f"{cell_views:,} views | {cell_dir}",
                    flush=True,
                )

                for point in cell["points"]:
                    x, y = point[0], point[1]

                    for azimuth in azimuths:
                        name = f"lat{x:.5f}_lon{y:.5f}" f"_angle{angle}_height{height}"
                        if ground == 0:
                            name += f"_azimut{azimuth}"

                        path = cell_dir / f"{name}.png"

                        if path in pending_paths or path.exists():
                            skipped += 1
                            continue

                        # Collect finished writes and keep the queue bounded.
                        while pending and (
                            pending[0][0].done() or len(pending) >= max_pending
                        ):
                            collect_one()

                        img = self.create_mask(
                            (x, y),
                            azimuth,
                            render_angle,
                            height_base,
                            vfov,
                            name,
                        )

                        future = executor.submit(write_png, path, img.copy())
                        pending.append((future, path))
                        pending_paths.add(path)
                        del img

                # Finish this directory before reporting it as complete.
                while pending:
                    collect_one()

                print(
                    f"[DONE {cell_index}/{len(cells)}] "
                    f"Row {row}, column {col} | "
                    f"Saved: {saved - saved_before:,} | "
                    f"Skipped: {skipped - skipped_before:,} | "
                    f"Time: {time.perf_counter() - cell_start:.2f} s",
                    flush=True,
                )
                report("[OVERALL]")

        report("[FINISHED]")

        return {
            "saved": saved,
            "skipped": skipped,
            "directories_processed": len(cells),
            "png_bytes": disk_bytes,
            "elapsed_seconds": time.perf_counter() - start_time,
            "output_dir": str(root_dir),
        }

    def save_resolution_comparison(
        self,
        lat,
        lon,
        height=100,
        angle=30,
        vfov=50,
        azimuth=0,
    ):
        resolutions = [
            [320, 240],
            [480, 360],
            [640, 480],
            [960, 720],
            [1920, 1440],
        ]

        output_dir = Path(self.saveLocation) / "resolution_comparison"
        output_dir.mkdir(parents=True, exist_ok=True)

        original_size = list(self.plotter.window_size)
        original_scale = self.plotter.image_scale

        # Same height convention as your existing generator.
        camera_height = self.height_adj + height
        render_angle = 89.999999999 if angle == 90 else angle

        saved_paths = []

        try:
            # Ensure screenshot dimensions match the selected resolution.
            self.plotter.image_scale = 1

            for width, height_px in resolutions:
                self.plotter.window_size = [width, height_px]

                img = self.create_mask(
                    coords=(lat, lon),
                    azimuth=azimuth,
                    elev_angle=render_angle,
                    cam_height=camera_height,
                    vfov=vfov,
                )

                output_path = output_dir / f"view_{width}x{height_px}.png"
                iio.imwrite(output_path, img)
                saved_paths.append(output_path)

                print(
                    f"Saved: {output_path} | "
                    f"Resolution: {img.shape[1]}×{img.shape[0]} | "
                    f"PNG size: {output_path.stat().st_size / 1000:.1f} KB"
                )

        finally:
            self.plotter.window_size = original_size
            self.plotter.image_scale = original_scale

        return saved_paths

    def save_pose_comparison(
        self,
        *,
        lon,
        lat,
        height,
        vfov,
        angle,
        output_dir=None,
    ):
        """Save 111 views and metadata for controlled pose comparisons.

        Positions move along EPSG:3346 scene axes: right/left are +/-X,
        front/back are +/-Y, matching create_mask's azimuth-zero direction.
        Every displacement is measured from baseline, not the previous view.
        height follows the existing generator convention: camera Z equals
        self.height_adj + height and stays constant across all views.
        Uses the current plotter resolution. Does not fill self.images.
        """
        if getattr(self, "plotter", None) is None:
            raise RuntimeError("Call buildEnvironment() before save_pose_comparison()")
        if not all(math.isfinite(float(v)) for v in (lon, lat, height, vfov, angle)):
            raise ValueError("Camera parameters must be finite numbers")
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError("Invalid longitude or latitude")
        if not 0 < vfov < 180:
            raise ValueError("vfov must be between 0 and 180 degrees")
        if not 0 <= angle <= 90:
            raise ValueError("angle must be between 0 and 90 degrees downward")

        if output_dir is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_dir = Path(self.saveLocation) / f"pose_comparison_{stamp}"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        x0, y0 = self.proj.transform(lon, lat)
        inverse = pyproj.Transformer.from_crs(3346, 4326, always_xy=True)
        camera_z = float(self.height_adj + height)
        render_angle = 89.999999999 if angle == 90 else angle
        # (filename stem, azimuth, X offset in metres, Y offset in metres)
        views = [("baseline", 0, 0, 0)]
        for azimuth in (15, 30, 45, 60, 75, -15, -30, -45, -60, -75):
            views.append((f"azimut{azimuth}", azimuth, 0, 0))
        for direction, dx, dy, count in (
            ("right", 1, 0, 20),
            ("left", -1, 0, 20),
            ("front", 0, 1, 30),
            ("back", 0, -1, 30),
        ):
            for step in range(1, count + 1):
                distance = step * 10
                views.append(
                    (f"{direction}{distance}m", 0, dx * distance, dy * distance)
                )

        records = []
        saved_paths = []
        started = time.perf_counter()
        for index, (name, azimuth, dx, dy) in enumerate(views, start=1):
            x, y = x0 + dx, y0 + dy
            if dx == 0 and dy == 0:
                view_lon, view_lat = lon, lat
            else:
                view_lon, view_lat = inverse.transform(x, y)
            img = self.create_mask(
                (view_lat, view_lon),
                azimuth,
                render_angle,
                camera_z,
                vfov,
                name,
            )
            path = output_dir / f"{name}.png"
            iio.imwrite(path, img)
            records.append(
                {
                    "filename": path.name,
                    "latitude": float(view_lat),
                    "longitude": float(view_lon),
                    "x_m": float(x),
                    "y_m": float(y),
                    "offset_x_m": dx,
                    "offset_y_m": dy,
                    "azimuth_degrees": azimuth,
                    "azimuth_normalized_degrees": azimuth % 360,
                    "height_parameter_m": float(height),
                    "camera_z_m": camera_z,
                    "angle_degrees": float(angle),
                    "render_angle_degrees": float(render_angle),
                    "vfov_degrees": float(vfov),
                    "width_px": int(img.shape[1]),
                    "height_px": int(img.shape[0]),
                    "png_bytes": path.stat().st_size,
                }
            )
            saved_paths.append(path)
            del img
            print(f"Saved {index}/{len(views)}: {path.name}", flush=True)

        metadata = {
            "city": self.city,
            "scene_crs": "EPSG:3346",
            "movement_reference": "Baseline camera; right=+X, front=+Y",
            "height_reference": "Constant camera Z = self.height_adj + height",
            "views": records,
        }
        with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(
            f"Saved {len(saved_paths)} PNGs in {time.perf_counter()-started:.2f}s: {output_dir}"
        )
        return saved_paths

    def save_random_pose_comparison(
        self,
        *,
        lon=23.93266,
        lat=54.89931,
        height=100,
        vfov=50,
        angle=30,
        baseline_azimuth=0,
        seed=42,
        output_dir="data/test",
        assume_symmetric_weights=False,
        make_pdf=True,
    ):
        """Save baseline plus five combined pose changes.

        Angular magnitudes are integer degrees from 10 to 60 inclusive.
        Forward/backward magnitudes are 10..200 m in 10 m steps.
        Right/left magnitudes are 10..150 m in 10 m steps.
        Movement axes are relative to the BASELINE heading, not the new one.
        Camera Z stays self.height_adj + height for all images.

        Scores are heuristic products, not measured overlap. Set
        assume_symmetric_weights=True to reuse the right curve for left and
        the forward curve for backward. Those mirrored curves are unvalidated.
        """
        if getattr(self, "plotter", None) is None:
            raise RuntimeError("Call buildEnvironment() first")
        if not all(
            math.isfinite(float(v))
            for v in (lon, lat, height, vfov, angle, baseline_azimuth)
        ):
            raise ValueError("Camera parameters must be finite")
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError("Invalid longitude or latitude")
        if not (0 < vfov < 180 and 0 <= angle <= 90):
            raise ValueError("Require 0 < vfov < 180 and 0 <= angle <= 90")
        if output_dir is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_dir = Path(self.saveLocation) / f"random_pose_{stamp}"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        rng = random.Random(seed)

        # Ensure both directions are represented, then randomize their order.
        def signs():
            values = [1, -1] + [rng.choice((-1, 1)) for _ in range(3)]
            rng.shuffle(values)
            return values

        az_signs, side_signs, forward_signs = signs(), signs(), signs()
        variations = [(0, 0, 0)]
        for i in range(5):
            variations.append(
                (
                    az_signs[i] * rng.randint(10, 60),
                    side_signs[i] * rng.randrange(10, 151, 10),
                    forward_signs[i] * rng.randrange(10, 201, 10),
                )
            )

        x0, y0 = self.proj.transform(lon, lat)
        inverse = pyproj.Transformer.from_crs(3346, 4326, always_xy=True)
        theta = math.radians(baseline_azimuth)
        camera_z = float(self.height_adj + height)
        render_angle = 89.999999999 if angle == 90 else angle
        records, paths = [], []

        for i, (az_delta, right_m, forward_m) in enumerate(variations):
            # Rotate baseline-relative movement into scene X/Y coordinates.
            dx = right_m * math.cos(theta) + forward_m * math.sin(theta)
            dy = -right_m * math.sin(theta) + forward_m * math.cos(theta)
            if i == 0:
                view_lon, view_lat = lon, lat
                name = "baseline"
            else:
                view_lon, view_lat = inverse.transform(x0 + dx, y0 + dy)
                side = "right" if right_m > 0 else "left"
                travel = "front" if forward_m > 0 else "back"
                name = (
                    f"random{i:02d}_azimut{az_delta:+d}_"
                    f"{side}{abs(right_m)}m_{travel}{abs(forward_m)}m"
                )
            azimuth = (baseline_azimuth + az_delta) % 360
            img = self.create_mask(
                (view_lat, view_lon),
                azimuth,
                render_angle,
                camera_z,
                vfov,
                name,
            )
            path = output_dir / f"{name}.png"
            iio.imwrite(path, img)
            paths.append(path)

            # Previously fitted angular loss and rightward loss rates.
            w_azimuth = max(0.0, 1.0 - 0.01454 * abs(az_delta))
            w_side = (
                max(0.0, 1.0 - 0.004258 * abs(right_m))
                if right_m >= 0 or assume_symmetric_weights
                else None
            )
            w_forward = (
                float(
                    np.interp(
                        abs(forward_m),
                        [0, 10, 30, 50, 200],
                        [1.0, 0.8572, 0.6308, 0.5242, 0.1923],
                    )
                )
                if forward_m >= 0 or assume_symmetric_weights
                else None
            )
            score = (
                w_azimuth * w_side * w_forward
                if w_side is not None and w_forward is not None
                else None
            )
            records.append(
                {
                    "filename": path.name,
                    "latitude": float(view_lat),
                    "longitude": float(view_lon),
                    "x_m": float(x0 + dx),
                    "y_m": float(y0 + dy),
                    "camera_z_m": camera_z,
                    "height_parameter_m": float(height),
                    "vfov_degrees": float(vfov),
                    "angle_degrees": float(angle),
                    "render_angle_degrees": float(render_angle),
                    "azimuth_degrees": float(azimuth),
                    "azimuth_delta_degrees": az_delta,
                    "right_offset_m": right_m,
                    "forward_offset_m": forward_m,
                    "width_px": int(img.shape[1]),
                    "height_px": int(img.shape[0]),
                    "azimuth_weight": w_azimuth,
                    "sideways_weight": w_side,
                    "forward_backward_weight": w_forward,
                    "estimated_similarity": score,
                    "uses_mirrored_movement_curve": bool(
                        assume_symmetric_weights and (right_m < 0 or forward_m < 0)
                    ),
                    "right_curve_extrapolated_beyond_100m": abs(right_m) > 100,
                }
            )
            del img
            label = f"{score:.4f}" if score is not None else "uncalibrated direction"
            print(f"Saved {i+1}/6: {path.name} | Estimated weight: {label}")

        with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "city": self.city,
                    "seed": seed,
                    "scene_crs": "EPSG:3346",
                    "baseline_azimuth_degrees": baseline_azimuth,
                    "assume_symmetric_weights": assume_symmetric_weights,
                    "score_note": (
                        "Heuristic product of annotation-derived curves, not measured overlap. "
                        "Combined shifts and other scenes/camera settings are not calibrated. "
                        "The rightward curve extrapolates beyond its 100 m measurements. "
                        "The angular curve uses magnitude for both rotation directions."
                    ),
                    "views": records,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        if make_pdf:
            self.save_pose_comparison_pdf(output_dir)
        return paths

    def save_pose_comparison_pdf(self, output_dir, pdf_path=None):
        """Build a three-column PDF from existing PNGs and metadata.json.

        Requires reportlab: python -m pip install reportlab
        No scene loading or rendering is performed by this method.
        """
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import landscape, A4
            from reportlab.lib.styles import ParagraphStyle
            from reportlab.lib.utils import ImageReader
            from reportlab.platypus import (
                SimpleDocTemplate,
                Paragraph,
                Spacer,
                Table,
                TableStyle,
                Image as PDFImage,
                PageBreak,
            )
        except ImportError as exc:
            raise ImportError(
                "PDF creation requires reportlab. Run: python -m pip install reportlab"
            ) from exc
        from xml.sax.saxutils import escape

        output_dir = Path(output_dir)
        with (output_dir / "metadata.json").open(encoding="utf-8") as f:
            data = json.load(f)
        views = data["views"]
        if len(views) < 2:
            raise ValueError("Need a baseline and at least one shifted image")
        baseline = views[0]
        if pdf_path is None:
            pdf_path = output_dir / "comparison.pdf"
        pdf_path = Path(pdf_path)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)

        page_width, page_height = landscape(A4)
        margin = 25
        content_width = page_width - 2 * margin
        widths = [content_width * 0.335, content_width * 0.335, content_width * 0.33]
        text_style = ParagraphStyle(
            "details", fontName="Helvetica", fontSize=9, leading=11.5
        )
        small_style = ParagraphStyle("small", parent=text_style, fontSize=8, leading=10)
        title_style = ParagraphStyle(
            "title", parent=text_style, fontSize=16, leading=20, spaceAfter=5
        )
        header_style = ParagraphStyle(
            "header", parent=text_style, fontName="Helvetica-Bold"
        )

        def paragraph(text, style=text_style):
            return Paragraph(text, style)

        def number(value):
            return "N/A" if value is None else f"{value:.4f}"

        def picture(filename, column):
            path = output_dir / filename
            width, height = ImageReader(str(path)).getSize()
            scale = min((widths[column] - 12) / width, 174 / height)
            return PDFImage(str(path), width=width * scale, height=height * scale)

        def detail(view, index):
            right = view["right_offset_m"]
            forward = view["forward_offset_m"]
            side = "Right" if right >= 0 else "Left"
            travel = "Forward" if forward >= 0 else "Backward"
            notes = []
            if view.get("uses_mirrored_movement_curve"):
                notes.append("Left/backward curve assumed symmetric.")
            if view.get("right_curve_extrapolated_beyond_100m"):
                notes.append("Sideways curve extrapolated beyond 100 m.")
            if view["estimated_similarity"] is None:
                notes.append("N/A: movement direction is not calibrated.")
            text = (
                f"<b>Adjustment {index}</b><br/>"
                f"Azimuth change: {view['azimuth_delta_degrees']:+g} deg "
                f"(heading {view['azimuth_degrees']:g} deg)<br/>"
                f"{side}: {abs(right):g} m; {travel}: {abs(forward):g} m<br/>"
                f"Lat: {view['latitude']:.7f}; Lon: {view['longitude']:.7f}<br/><br/>"
                f"Azimuth weight: {number(view['azimuth_weight'])}<br/>"
                f"Sideways weight: {number(view['sideways_weight'])}<br/>"
                f"Forward/backward weight: {number(view['forward_backward_weight'])}<br/>"
                f"<b>Estimated similarity: {number(view['estimated_similarity'])}</b>"
            )
            if notes:
                text += "<br/><font size='8'>" + "<br/>".join(notes) + "</font>"
            return paragraph(text)

        story = []
        shifted = views[1:]
        for start in range(0, len(shifted), 2):
            if start:
                story.append(PageBreak())
            story.append(paragraph("Baseline and shifted view comparison", title_style))
            story.append(
                paragraph(
                    f"City: {escape(str(data.get('city', '')))} | "
                    f"Baseline lat {baseline['latitude']:.7f}, lon {baseline['longitude']:.7f} | "
                    f"Azimuth {baseline['azimuth_degrees']:g} deg<br/>"
                    f"Height parameter {baseline['height_parameter_m']:g} m; "
                    f"constant camera Z {baseline['camera_z_m']:.2f} m | "
                    f"Tilt {baseline['angle_degrees']:g} deg | "
                    f"Vertical FOV {baseline['vfov_degrees']:g} deg | "
                    f"Resolution {baseline['width_px']} x {baseline['height_px']}",
                    small_style,
                )
            )
            story.append(Spacer(1, 8))
            rows: list[list[PDFImage | Paragraph]] = [
                [
                    paragraph("Baseline", header_style),
                    paragraph("Shifted image", header_style),
                    paragraph("Shifts and weights", header_style),
                ]
            ]

            for offset, view in enumerate(shifted[start : start + 2]):
                rows.append(
                    [
                        picture(baseline["filename"], 0),
                        picture(view["filename"], 1),
                        detail(view, start + offset + 1),
                    ]
                )
            table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9EEF3")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CED6DE")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 8))
            story.append(
                paragraph(
                    "Estimated similarity = azimuth weight x sideways weight x "
                    "forward/backward weight. These are heuristic estimates, not measured overlap. "
                    "Combined shifts are unvalidated; the angular curve uses the same magnitude "
                    "for positive and negative rotations. Movement is relative to the baseline heading.",
                    small_style,
                )
            )

        def footer(canvas, doc):
            canvas.setFont("Helvetica", 8)
            canvas.drawRightString(page_width - margin, 13, f"Page {doc.page}")

        SimpleDocTemplate(
            str(pdf_path),
            pagesize=(page_width, page_height),
            leftMargin=margin,
            rightMargin=margin,
            topMargin=margin,
            bottomMargin=25,
            title="Baseline and shifted view comparison",
        ).build(story, onFirstPage=footer, onLaterPages=footer)
        print(f"Saved PDF: {pdf_path}")
        return pdf_path
