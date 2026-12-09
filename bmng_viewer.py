import io
import os
import sqlite3
import tkinter as tk
import warnings
from pathlib import Path
import json
from typing import Any, Callable

import mercantile
import numpy as np
import rasterio
from PIL import Image
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
import requests
from tkintermapview import TkinterMapView

# Suppress warnings when opening plain JPEGs before applying manual georeferencing
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

# --- Configuration ---
WORK_DIR = Path("./bmng_offline")
DB_PATH = WORK_DIR / "bmng_japan_taiwan.db"

# Custom server identifier stored in the SQLite DB and matched by TkinterMapView
TILE_SERVER_URL = "https://bmng.offline.local/{z}/{x}/{y}.jpg"
TILE_SIZE = 256
JPEG_QUALITY = 85  # Keeps DB compact (~350-500 MB vs ~1.5 GB for PNG)

# NASA BMNG (July 2004, Topography + Bathymetry)
BMNG_SOURCES = {
    "global": {
        "url": "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography-bathymetry/september/world.topo.bathy.200409.3x5400x2700.jpg",
        "filename": "world.topo.bathy.200407.3x5400x2700.jpg",
        "bounds": (-180.0, -90.0, 180.0, 90.0),  # (west, south, east, north)
    },
    "D1": {
        "url": "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography-bathymetry/september/world.topo.bathy.200409.3x21600x21600.D1.jpg",
        "filename": "world.topo.bathy.200407.3x21600x21600.D1.jpg",
        "bounds": (90.0, 0.0, 180.0, 90.0),  # East Asia & NW Pacific panel
    },
}

# Region of Interest for high-resolution tiles (Zoom 5-10)
ROI_BOUNDS = (101.25, 11.25, 157.5, 56.25)  # (west, south, east, north)


# ---------------------------------------------------------------------------
# 1. Download Blue Marble Next Generation Images
# ---------------------------------------------------------------------------
def download_bmng_images(output_dir: Path = WORK_DIR) -> dict[str, Path]:
    """Download the global BMNG image and full-resolution D1 panel."""
    output_dir.mkdir(parents=True, exist_ok=True)
    local_paths: dict[str, Path] = {}

    for key, info in BMNG_SOURCES.items():
        dest = output_dir / info["filename"]
        local_paths[key] = dest

        if dest.exists() and dest.stat().st_size > 0:
            print(f"[Skip] {dest.name} already exists.")
            continue

        print(f"[Download] Fetching {info['url']} ...")
        with requests.get(info["url"], stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            downloaded = 0

            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded / total * 100
                            print(f"\r  {dest.name}: {pct:5.1f}%", end="", flush=True)
        print(f"\n[Done] Saved {dest}")

    return local_paths


# ---------------------------------------------------------------------------
# 2. Initialize TkinterMapView SQLite Database Schema
# ---------------------------------------------------------------------------
def init_database(db_path: Path, max_zoom: int = 10) -> sqlite3.Connection:
    """Create the standard TkinterMapView offline SQLite schema."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS server (
            url VARCHAR(300) PRIMARY KEY NOT NULL,
            max_zoom INTEGER NOT NULL
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sections (
            position_a VARCHAR(100) NOT NULL,
            position_b VARCHAR(100) NOT NULL,
            zoom_a INTEGER NOT NULL,
            zoom_b INTEGER NOT NULL,
            server VARCHAR(300) NOT NULL,
            FOREIGN KEY(server) REFERENCES server(url),
            PRIMARY KEY (position_a, position_b, zoom_a, zoom_b, server)
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS tiles (
            zoom INTEGER NOT NULL,
            x INTEGER NOT NULL,
            y INTEGER NOT NULL,
            server VARCHAR(300) NOT NULL,
            tile_image BLOB NOT NULL,
            FOREIGN KEY(server) REFERENCES server(url),
            PRIMARY KEY (zoom, x, y, server)
        );
        """
    )

    cur.execute(
        "INSERT OR REPLACE INTO server (url, max_zoom) VALUES (?, ?);",
        (TILE_SERVER_URL, max_zoom),
    )
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# 3. Slice Images into Web Mercator Tiles & Store in SQLite
# ---------------------------------------------------------------------------
def slice_and_store_tiles(
    image_path: Path,
    image_bounds: tuple[float, float, float, float],
    target_bounds: tuple[float, float, float, float],
    zoom_levels: range,
    conn: sqlite3.Connection,
    batch_size: int = 500,
) -> None:
    """
    Reproject windowed slices of a Plate Carrée (EPSG:4326) image into
    256x256 Web Mercator (EPSG:3857) slippy-map tiles and insert into SQLite.
    """
    west, south, east, north = image_bounds
    t_west, t_south, t_east, t_north = target_bounds

    tiles = list(mercantile.tiles(t_west, t_south, t_east, t_north, zooms=zoom_levels))
    print(
        f"[Tile] Generating {len(tiles):,} tiles for zoom {zoom_levels.start}-{zoom_levels.stop - 1} "
        f"from {image_path.name}..."
    )

    cur = conn.cursor()
    batch: list[tuple[int, int, int, str, bytes]] = []

    with rasterio.open(image_path) as src:
        src_transform = from_bounds(west, south, east, north, src.width, src.height)

        for idx, tile in enumerate(tiles, start=1):
            ll = mercantile.bounds(tile)

            # Compute source pixel window with a 2-pixel pad for clean bilinear edges
            win = rasterio.windows.from_bounds(
                ll.west, ll.south, ll.east, ll.north, transform=src_transform
            )
            col_off = max(0, int(np.floor(win.col_off)) - 2)
            row_off = max(0, int(np.floor(win.row_off)) - 2)
            col_end = min(src.width, int(np.ceil(win.col_off + win.width)) + 2)
            row_end = min(src.height, int(np.ceil(win.row_off + win.height)) + 2)

            if col_end <= col_off or row_end <= row_off:
                continue

            read_win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
            src_data = src.read([1, 2, 3], window=read_win)
            win_transform = rasterio.windows.transform(read_win, src_transform)

            # Reproject source window to Web Mercator 256x256 tile
            xy = mercantile.xy_bounds(tile)
            dst_transform = from_bounds(
                xy.left, xy.bottom, xy.right, xy.top, TILE_SIZE, TILE_SIZE
            )
            dst_data = np.zeros((3, TILE_SIZE, TILE_SIZE), dtype=np.uint8)

            reproject(
                source=src_data,
                destination=dst_data,
                src_transform=win_transform,
                src_crs="EPSG:4326",
                dst_transform=dst_transform,
                dst_crs="EPSG:3857",
                resampling=Resampling.bilinear,
            )

            # Encode tile to JPEG bytes
            img = Image.fromarray(np.transpose(dst_data, (1, 2, 0)), mode="RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=JPEG_QUALITY)
            batch.append((tile.z, tile.x, tile.y, TILE_SERVER_URL, buf.getvalue()))

            if len(batch) >= batch_size:
                cur.executemany(
                    "INSERT OR REPLACE INTO tiles (zoom, x, y, server, tile_image) "
                    "VALUES (?, ?, ?, ?, ?);",
                    batch,
                )
                conn.commit()
                batch.clear()
                print(f"\r  Progress: {idx:,}/{len(tiles):,} tiles", end="", flush=True)

    if batch:
        cur.executemany(
            "INSERT OR REPLACE INTO tiles (zoom, x, y, server, tile_image) "
            "VALUES (?, ?, ?, ?, ?);",
            batch,
        )

    # Record covered section metadata (matches TkinterMapView OfflineLoader format)
    cur.execute(
        "INSERT OR REPLACE INTO sections (position_a, position_b, zoom_a, zoom_b, server) "
        "VALUES (?, ?, ?, ?, ?);",
        (
            f"{t_north}, {t_west}",
            f"{t_south}, {t_east}",
            zoom_levels.start,
            zoom_levels.stop - 1,
            TILE_SERVER_URL,
        ),
    )
    conn.commit()
    print(f"\r  Progress: {len(tiles):,}/{len(tiles):,} tiles — done.")


def build_offline_database() -> Path:
    """Run the full pipeline: download BMNG imagery, slice tiles, and build SQLite DB."""
    paths = download_bmng_images(WORK_DIR)
    conn = init_database(DB_PATH, max_zoom=10)

    try:
        # Global coverage for Zoom 0-4 (clamped to Web Mercator latitude limits)
        slice_and_store_tiles(
            image_path=paths["global"],
            image_bounds=BMNG_SOURCES["global"]["bounds"],
            target_bounds=(-180.0, -85.05112878, 180.0, 85.05112878),
            zoom_levels=range(0, 5),
            conn=conn,
        )

        # East Asia & NW Pacific (Japan / Taiwan) for Zoom 5-10
        slice_and_store_tiles(
            image_path=paths["D1"],
            image_bounds=BMNG_SOURCES["D1"]["bounds"],
            target_bounds=ROI_BOUNDS,
            zoom_levels=range(5, 11),
            conn=conn,
        )
    finally:
        conn.close()

    size_mb = DB_PATH.stat().st_size / (1024 * 1024)
    print(f"[Complete] Offline database ready at {DB_PATH} ({size_mb:.1f} MB)")
    return DB_PATH


# ---------------------------------------------------------------------------
# 4. Launch Offline TkinterMapView Window
# ---------------------------------------------------------------------------
def launch_offline_map(db_path: Path = DB_PATH) -> None:
    """Launch a Tkinter window displaying the offline BMNG map."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Offline tile database not found: {db_path}")

    root = tk.Tk()
    root.title("Offline BMNG Map — Japan & Taiwan")
    root.geometry("1100x750")

    map_widget = TkinterMapView(
        root,
        width=1100,
        height=750,
        corner_radius=0,
        database_path=str(db_path),
        use_database_only=True,
    )
    map_widget.pack(fill="both", expand=True)

    # Match the server URL stored in SQLite and cap zoom at 10
    map_widget.set_tile_server(TILE_SERVER_URL, max_zoom=10)

    # Center between Japan and Taiwan
    map_widget.set_position(31.5, 130.5)
    map_widget.set_zoom(5)

    root.mainloop()


def launch_offline_map_with_vectors(
    db_path: Path,
    tile_server_url: str = "https://bmng.offline.local/{z}/{x}/{y}.jpg",
    boundary_file: Path | None = None,
    markers_file: Path | None = None,
) -> None:
    root = tk.Tk()
    root.title("Offline BMNG Map — Japan & Taiwan + Vector Overlays")
    root.geometry("1100x780")

    status_var = tk.StringVar(value="Click any boundary or marker to inspect properties.")
    status_bar = tk.Label(root, textvariable=status_var, anchor="w", padx=8, pady=4)
    status_bar.pack(side="bottom", fill="x")

    map_widget = TkinterMapView(
        root,
        width=1100,
        height=740,
        corner_radius=0,
        database_path=str(db_path),
        use_database_only=True,
    )
    map_widget.pack(fill="both", expand=True)
    map_widget.set_tile_server(tile_server_url, max_zoom=10)
    map_widget.set_position(31.5, 130.5)
    map_widget.set_zoom(5)

    def handle_feature_click(map_obj: Any) -> None:
        props = getattr(map_obj, "data", {})
        status_var.set(f"Selected: {props}")

    # Load boundaries (GeoJSON or Shapefile)
    boundary_items: list[Any] = []
    if boundary_file and boundary_file.exists():
        boundary_items = add_vector_layer(
            map_widget,
            boundary_file,
            label_field="NAME",
            outline_color="#FFD166",
            fill_color=None,  # Hollow outline over BMNG satellite tiles
            border_width=0.2,
            on_click=handle_feature_click,
        )

    # Load point markers (GeoJSON or Shapefile)
    if markers_file and markers_file.exists():
        add_vector_layer(
            map_widget,
            markers_file,
            label_field="name",
            on_click=handle_feature_click,
        )

    # Optional: clear a loaded layer via button
    def clear_boundaries() -> None:
        for item in boundary_items:
            item.delete()
        boundary_items.clear()

    tk.Button(root, text="Clear Boundaries", command=clear_boundaries).place(x=12, y=12)

    root.mainloop()


# ---------------------------------------------------------------------------
# 5. Load and show vector data
# ---------------------------------------------------------------------------


def _flip_coords(ring: list[list[float]]) -> list[tuple[float, float]]:
    """Convert GeoJSON (lon, lat[, alt]) coordinates to TkinterMapView (lat, lon)."""
    return [(pt[1], pt[0]) for pt in ring]


def _load_features(file_path: Path) -> list[dict[str, Any]]:
    """Read features as GeoJSON dicts from either a GeoJSON file or an ESRI Shapefile."""
    suffix = file_path.suffix.lower()

    if suffix in {".geojson", ".json"}:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("type") == "FeatureCollection":
            return data.get("features", [])
        if data.get("type") == "Feature":
            return [data]
        return [{"type": "Feature", "geometry": data, "properties": {}}]

    if suffix == ".shp":
        import shapefile  # pyshp

        features = []
        with shapefile.Reader(str(file_path)) as sf:
            for sr in sf.iterShapeRecords():
                features.append(
                    {
                        "type": "Feature",
                        "geometry": sr.shape.__geo_interface__,
                        "properties": sr.record.as_dict(),
                    }
                )
        return features

    raise ValueError(f"Unsupported vector format: {file_path.suffix}")


def add_vector_layer(
    map_widget: TkinterMapView,
    file_path: str | Path,
    *,
    label_field: str | None = "name",
    outline_color: str = "#FFD166",
    fill_color: str | None = None,  # None keeps BMNG imagery visible underneath
    border_width: int = 0.2,
    line_color: str = "#06D6A0",
    line_width: int = 0.2,
    on_click: Callable[[Any], None] | None = None,
) -> list[Any]:
    """
    Overlay a local GeoJSON or Shapefile onto a TkinterMapView widget.
    Returns a list of created map objects (markers, paths, polygons) for layer management.
    """
    features = _load_features(Path(file_path))
    created_items: list[Any] = []

    for feat in features:
        geom = feat.get("geometry")
        if not geom:
            continue

        props = feat.get("properties") or {}
        label = str(props.get(label_field, "")) if label_field and label_field in props else ""
        gtype = geom["type"]
        coords = geom["coordinates"]

        if gtype == "Point":
            lon, lat = coords[0], coords[1]
            marker = map_widget.set_marker(
                lat,
                lon,
                text=label,
                command=on_click,
                data=props,
            )
            created_items.append(marker)

        elif gtype == "MultiPoint":
            for pt in coords:
                marker = map_widget.set_marker(
                    pt[1], pt[0], text=label, command=on_click, data=props
                )
                created_items.append(marker)

        elif gtype == "LineString":
            path = map_widget.set_path(
                _flip_coords(coords),
                color=line_color,
                width=line_width,
                name=label,
                command=on_click,
                data=props,
            )
            created_items.append(path)

        elif gtype == "MultiLineString":
            for line in coords:
                path = map_widget.set_path(
                    _flip_coords(line),
                    color=line_color,
                    width=line_width,
                    name=label,
                    command=on_click,
                    data=props,
                )
                created_items.append(path)

        elif gtype == "Polygon":
            # coords[0] is the exterior ring (Tkinter Canvas polygons do not cut interior holes)
            poly = map_widget.set_polygon(
                _flip_coords(coords[0]),
                outline_color=outline_color,
                fill_color=fill_color,
                border_width=border_width,
                name=label,
                command=on_click,
                data=props,
            )
            created_items.append(poly)

        elif gtype == "MultiPolygon":
            for polygon in coords:
                poly = map_widget.set_polygon(
                    _flip_coords(polygon[0]),
                    outline_color=outline_color,
                    fill_color=fill_color,
                    border_width=border_width,
                    name=label,
                    command=on_click,
                    data=props,
                )
                created_items.append(poly)

    return created_items

if __name__ == "__main__":
    if not DB_PATH.exists():
        build_offline_database()
    bf = Path("./bmng_offline/ne_50m_admin_0_countries/east_asia_admin.geojson") #Path("./bmng_offline/ne_50m_admin_0_countries/ne_50m_admin_0_countries_simplified.geojson")
    mf = None #Path("./bmng_offline/ne_110m_populated_places_simple/ne_110m_populated_places_simple.shp")
    launch_offline_map_with_vectors(DB_PATH, boundary_file=bf, markers_file=mf)
