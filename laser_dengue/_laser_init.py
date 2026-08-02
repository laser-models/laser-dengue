"""Fetch a real country's admin-N scenario from the AKS-hosted laser-init
microservices and return a GeoDataFrame ready to feed to laser-generic's Model.

Usage:
    from laser_dengue._laser_init import load_real_scenario
    gdf = load_real_scenario("LAO", level=1, year=2020)
    # gdf has columns: nodeid, name, gid, population, geometry

The service URLs default to the AKS-deployed endpoints listed below but
can be overridden via environment variables (``LASER_INIT_GADM_URL`` and
friends). The bundled cache under ``laser_dengue/data/<country>/`` means
users normally never call the services at all — the URLs only matter
when the cache is missing or needs refreshing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import shape

# AKS-deployed laser-init microservices (2026-07-14). Overridable via
# `LASER_INIT_<NAME>_URL` env vars so deployments can point at internal
# DNS names / HTTPS endpoints.
GADM_URL = os.environ.get("LASER_INIT_GADM_URL", "http://48.200.52.126")
GEOBOUNDARIES_URL = os.environ.get("LASER_INIT_GEOBOUNDARIES_URL", "http://4.149.210.205")
UNOCHA_URL = os.environ.get("LASER_INIT_UNOCHA_URL", "http://40.91.121.206")
WORLDPOP_URL = os.environ.get("LASER_INIT_WORLDPOP_URL", "http://4.155.140.158")


def _fetch_boundaries(iso: str, level: int, source: str = "gadm", timeout: int = 60) -> dict:
    """Return a raw GeoJSON FeatureCollection from a shapes microservice."""
    base = {"gadm": GADM_URL, "geoboundaries": GEOBOUNDARIES_URL, "unocha": UNOCHA_URL}[source]
    url = f"{base}/boundaries/{iso}/{level}"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _aggregate_population(
    iso: str, feature_collection: dict, year: int = 2020, timeout: int = 300
) -> dict[int, float]:
    """Post the FeatureCollection to worldpop-service, return {nodeid: population}."""
    url = f"{WORLDPOP_URL}/aggregate/{iso}"
    r = requests.post(
        url, params={"year": str(year)}, json=feature_collection, timeout=timeout, stream=True
    )
    r.raise_for_status()
    # Response is a streamed JSON object; requests handles it into one blob for us.
    text = r.text
    raw = json.loads(text)
    # Keys are string ints per the API contract; normalize.
    return {int(k): float(v) for k, v in raw.items()}


def load_real_scenario(
    iso: str,
    level: int = 1,
    year: int = 2020,
    source: str = "gadm",
    cache_dir: Path | None = None,
) -> gpd.GeoDataFrame:
    """Return a GeoDataFrame with columns: nodeid, name, gid, population, geometry.

    Ready to feed to `laser.generic.Model()` (has the columns Model expects).

    Args:
        iso:   ISO 3166-1 alpha-3 country code (e.g. "FJI", "SWZ", "LAO").
        level: admin level (0..5 depending on source).
        year:  WorldPop raster year (2000..2020 for gadm-service).
        source: "gadm" | "geoboundaries" | "unocha".
        cache_dir: if given, cache the raw boundaries + population JSON there.
    """
    fc = None
    pop_map = None

    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        b_path = cache_dir / f"{iso}_L{level}_{source}_boundaries.geojson"
        p_path = cache_dir / f"{iso}_L{level}_{source}_pop{year}.json"
        if b_path.exists():
            fc = json.loads(b_path.read_text())
        if p_path.exists():
            pop_map = {int(k): float(v) for k, v in json.loads(p_path.read_text()).items()}

    if fc is None:
        print(f"[laser_init_helper] fetching boundaries from AKS {source}-service: {iso} L{level}")
        fc = _fetch_boundaries(iso, level, source=source)
        if cache_dir is not None:
            b_path.write_text(json.dumps(fc))

    if pop_map is None:
        print(
            f"[laser_init_helper] aggregating WorldPop {year} from AKS worldpop-service ({len(fc['features'])} features)"
        )
        pop_map = _aggregate_population(iso, fc, year=year)
        if cache_dir is not None:
            p_path.write_text(json.dumps({str(k): v for k, v in pop_map.items()}))

    # Build a GeoDataFrame in nodeid order
    rows = []
    for feat in fc["features"]:
        props = feat["properties"]
        nid = int(props["nodeid"])
        rows.append(
            {
                "nodeid": nid,
                "name": props.get("name", f"node{nid}"),
                "gid": props.get("gid", ""),
                "population": int(round(pop_map.get(nid, 0))),
                "geometry": shape(feat["geometry"]),
            }
        )
    rows.sort(key=lambda r: r["nodeid"])

    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    return gdf
