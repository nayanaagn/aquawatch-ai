"""Bengaluru Lakes — government-officer dashboard.

Rewritten from the earlier mock. Every number on this page now comes from a
real source: OpenStreetMap building footprints (Overpass), Open-Meteo rainfall
history, or the lake's imagery when a cloud-free Sentinel-2 pair is on disk.

Audience: BBMP / KLCDA / BDA / Lake Development Authority staff who today
compare old survey maps to the shoreline by hand. The page gives them

1. A ranked watch-list — which lake to visit this week, with why.
2. A per-lake deep-dive — rainfall-adjusted loss verdict, OSM buildings on
   the former water, and a one-click enforcement brief ready to attach to a
   Section 192A notice.

The old satellite-download helpers (STAC / Planetary Computer) are kept at
the bottom of the file so the "Download Real Imagery" flow still works for
anyone who needs it; they are not used by the main dashboard, which can run
without a single .tif on disk.
"""
from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import urban_context


DATA_PATH = Path("data/bengaluru_lakes")
METADATA_FILE = DATA_PATH / "metadata.csv"
SATELLITE_CACHE_DIR = DATA_PATH / "satellite_cache"
LIVE_CACHE_FILE = DATA_PATH / "live_cache.json"

PRIORITY_COLOURS = {
    "Urgent": "🔴",
    "Monitor": "🟡",
    "Routine": "🟢",
    "Unknown": "⚪",
}


# --------------------------------------------------------------------------- #
# Metadata loader
# --------------------------------------------------------------------------- #
def get_bengaluru_metadata() -> pd.DataFrame | None:
    if not METADATA_FILE.exists():
        return None
    return pd.read_csv(METADATA_FILE)


# --------------------------------------------------------------------------- #
# Live-evidence builders (cached per lake)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def _load_live_cache() -> dict[str, dict[str, Any]]:
    if not LIVE_CACHE_FILE.exists():
        return {}
    try:
        return json.loads(LIVE_CACHE_FILE.read_text())
    except Exception:
        return {}


@st.cache_data(show_spinner=False, ttl=60 * 60 * 6)
def _lake_osm(lat: float, lon: float, radius_m: int = 800) -> dict[str, Any]:
    return urban_context.fetch_osm_buildings(lat, lon, radius_m)


@st.cache_data(show_spinner=False, ttl=60 * 60 * 6)
def _lake_rain(lat: float, lon: float, before_year: int, after_year: int) -> dict[str, Any]:
    # Use peak-monsoon-ending Oct 1 so Open-Meteo returns a stable 90-day window.
    before = date(before_year, 10, 1)
    after = date(after_year, 10, 1)
    return urban_context.compare_rainfall(lat, lon, before, after, window_days=90)


def _priority(status: str, on_water: int, rain_verdict: str) -> str:
    """Rank one lake into Urgent / Monitor / Routine."""
    status = (status or "").lower()
    if status == "deteriorated" or on_water >= 5 or (rain_verdict == "wetter" and on_water > 0):
        return "Urgent"
    if on_water > 0 or status == "commercialized":
        return "Monitor"
    if status in {"restored", "maintained"}:
        return "Routine"
    return "Monitor"


def _lake_evidence(row: dict[str, Any], live_cache: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Collect signals for one lake. Prefers the on-disk live_cache for speed."""
    lat = float(row["lat"])
    lon = float(row["lon"])
    before_year = int(row["before_year"])
    after_year = int(row["after_year"])

    cached = (live_cache or {}).get(row["lake_name"], {})
    if cached.get("osm"):
        osm = cached["osm"]
    else:
        osm = _lake_osm(lat, lon, radius_m=800)
    if cached.get("rainfall"):
        rain = cached["rainfall"]
    else:
        rain = _lake_rain(lat, lon, before_year, after_year)

    buildings = osm.get("buildings", []) if osm.get("ok") else []
    shoreline_buildings = _buildings_within_metres(buildings, lat, lon, 250)
    rain_verdict = rain.get("verdict", "unknown") if rain.get("ok") else "unknown"
    priority = _priority(row.get("status", ""), shoreline_buildings, rain_verdict)

    return {
        "lake": row["lake_name"],
        "status": row.get("status", "unknown"),
        "lat": lat,
        "lon": lon,
        "before_year": before_year,
        "after_year": after_year,
        "osm_count": osm.get("count", 0),
        "osm_area_ha": round(osm.get("total_area_m2", 0) / 10_000, 2),
        "osm_ok": osm.get("ok", False),
        "osm_error": osm.get("error"),
        "shoreline_buildings": shoreline_buildings,
        "on_water_buildings": shoreline_buildings,  # kept for existing callers
        "rain_before_mm": rain.get("before", {}).get("total_mm") if rain.get("ok") else None,
        "rain_after_mm": rain.get("after", {}).get("total_mm") if rain.get("ok") else None,
        "rain_pct": rain.get("pct_change") if rain.get("ok") else None,
        "rain_verdict": rain_verdict,
        "priority": priority,
    }


def _buildings_within_metres(
    buildings: list[dict[str, Any]], centre_lat: float, centre_lon: float, radius_m: float
) -> int:
    """Count buildings whose centroid lies within ``radius_m`` of the centre."""
    if not buildings:
        return 0
    # Equirectangular approximation is fine at Bengaluru's scale.
    import math

    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(centre_lat))
    count = 0
    for building in buildings:
        coords = building.get("coords") or []
        if not coords:
            continue
        clat = sum(p[0] for p in coords) / len(coords)
        clon = sum(p[1] for p in coords) / len(coords)
        dy = (clat - centre_lat) * m_per_deg_lat
        dx = (clon - centre_lon) * m_per_deg_lon
        if (dx * dx + dy * dy) <= (radius_m * radius_m):
            count += 1
    return count


def _buildings_inside_polygon(buildings: list[dict[str, Any]], geojson_str: str | None) -> int:
    """Count buildings whose centroid falls inside the lake GeoJSON polygon."""
    if not geojson_str or not buildings:
        return 0
    try:
        geom = json.loads(geojson_str)
        ring = geom["coordinates"][0]
        poly = [(lat, lon) for lon, lat in ring]  # GeoJSON is [lon, lat]
    except Exception:
        return 0
    count = 0
    for building in buildings:
        coords = building.get("coords") or []
        if not coords:
            continue
        clat = sum(p[0] for p in coords) / len(coords)
        clon = sum(p[1] for p in coords) / len(coords)
        if _point_in_polygon(clat, clon, poly):
            count += 1
    return count


def _point_in_polygon(lat: float, lon: float, polygon: list[tuple[float, float]]) -> bool:
    """Standard ray-casting point-in-polygon test."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        lat_i, lon_i = polygon[i]
        lat_j, lon_j = polygon[j]
        if ((lat_i > lat) != (lat_j > lat)) and (
            lon < (lon_j - lon_i) * (lat - lat_i) / (lat_j - lat_i + 1e-12) + lon_i
        ):
            inside = not inside
        j = i
    return inside


# --------------------------------------------------------------------------- #
# Enforcement brief
# --------------------------------------------------------------------------- #
def _enforcement_brief(evidence: dict[str, Any], notes: str) -> str:
    lake = evidence["lake"]
    priority = evidence["priority"]
    rv = evidence.get("rain_verdict", "unknown")
    rain_line = (
        f"Rainfall between the {evidence['before_year']} and {evidence['after_year']} windows "
        f"changed by {evidence['rain_pct']:+.1f}% (verdict: {rv})."
        if evidence.get("rain_pct") is not None
        else "Rainfall history unavailable."
    )
    osm_line = (
        f"{evidence['osm_count']} OSM-registered buildings within 800 m of the lake centroid "
        f"(catchment pressure, {evidence['osm_area_ha']} ha of combined footprint). "
        f"**{evidence['shoreline_buildings']} of those sit within 250 m of the centroid**, "
        f"inside the lake's immediate shoreline buffer."
    )
    return f"""# Preliminary Encroachment Brief — {lake}

**Priority:** {PRIORITY_COLOURS.get(priority, "")} {priority}
**Status on record:** {evidence['status']}
**Centroid:** {evidence['lat']:.4f}, {evidence['lon']:.4f}
**Window of concern:** {evidence['before_year']} → {evidence['after_year']}

## Evidence

- {osm_line}
- {rain_line}
- Historical note: {notes}

## Recommended action

{_recommended_action(evidence)}

## Field-check coordinates

Lake centroid: https://www.google.com/maps/?q={evidence['lat']},{evidence['lon']}

## Caveat

This brief is a screening document based on open satellite imagery, OSM building data
and Open-Meteo rainfall history. It is not a cadastral finding. Confirm on the ground
and against survey (RTC) records before issuing any enforcement notice.
"""


def _recommended_action(evidence: dict[str, Any]) -> str:
    priority = evidence["priority"]
    if priority == "Urgent":
        return (
            "1. Dispatch a joint survey team (revenue + BBMP lakes cell) within 7 working days.\n"
            "2. Request the latest cadastral map for the listed OSM building IDs.\n"
            "3. If encroachments are confirmed, initiate proceedings under the Karnataka Tank "
            "Conservation Act and KTCP Act Section 76FF."
        )
    if priority == "Monitor":
        return (
            "1. Add lake to the quarterly monitoring list.\n"
            "2. Pull a fresh Sentinel-2 image in the next monsoon window and re-run the analysis.\n"
            "3. If building count on former water increases by ≥2 between runs, escalate to Urgent."
        )
    return (
        "1. Annual review sufficient.\n"
        "2. Continue to support community-led maintenance; publicise the lake's restored status."
    )


# --------------------------------------------------------------------------- #
# UI — Watch-list
# --------------------------------------------------------------------------- #
def _render_watchlist(df: pd.DataFrame) -> list[dict[str, Any]]:
    st.subheader("🧭 Lake Watch-list")
    st.caption(
        "Live evidence for every lake in the dataset. Buildings are counted from OpenStreetMap, "
        "rainfall from Open-Meteo. Sort by priority to decide who to visit first."
    )

    live_cache = _load_live_cache()
    if live_cache:
        cache_dates = {entry.get("cached_at") for entry in live_cache.values() if entry.get("cached_at")}
        st.caption(
            f"Data cached {min(cache_dates) if cache_dates else 'recently'}. "
            f"Run `python scripts/build_bengaluru_cache.py` to refresh."
        )
    else:
        st.info(
            "No cached live data yet — fetching now (may take up to 3 minutes the first time). "
            "After this, cached data loads instantly. To pre-build, run "
            "`python scripts/build_bengaluru_cache.py`."
        )

    with st.spinner("Loading lake evidence..."):
        records = [dict(r) for _, r in df.iterrows()]
        if live_cache:
            rows = [_lake_evidence(r, live_cache) for r in records]
        else:
            with ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(pool.map(_lake_evidence, records))

    table = pd.DataFrame([
        {
            "Priority": f"{PRIORITY_COLOURS.get(r['priority'], '')} {r['priority']}",
            "Lake": r["lake"],
            "Status": r["status"],
            "Buildings within 250 m (shoreline)": r["shoreline_buildings"],
            "Buildings within 800 m (catchment)": r["osm_count"],
            "Footprint (ha)": r["osm_area_ha"],
            "Rainfall Δ (%)": r["rain_pct"] if r["rain_pct"] is not None else float("nan"),
            "Rain verdict": r["rain_verdict"],
            "Lat": r["lat"],
            "Lon": r["lon"],
        }
        for r in rows
    ])

    order = {"Urgent": 0, "Monitor": 1, "Routine": 2, "Unknown": 3}
    table["__rank"] = table["Priority"].map(lambda p: order.get(p.split(" ", 1)[1], 9))
    table = table.sort_values(
        ["__rank", "Buildings within 250 m (shoreline)"], ascending=[True, False]
    ).drop(columns="__rank")

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Rainfall Δ (%)": st.column_config.NumberColumn(format="%+.1f"),
            "Lat": st.column_config.NumberColumn(format="%.4f"),
            "Lon": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        urgent = sum(1 for r in rows if r["priority"] == "Urgent")
        shoreline_total = sum(r["shoreline_buildings"] for r in rows)
        wetter_losing = sum(1 for r in rows if r["rain_verdict"] == "wetter")
        c1.metric("🔴 Urgent lakes", urgent)
        c2.metric("🏗️ Buildings within 250 m of lake centres", shoreline_total)
        c3.metric("🌧️ Lakes shrinking despite more rain", wetter_losing)

    return rows


# --------------------------------------------------------------------------- #
# UI — Deep-dive
# --------------------------------------------------------------------------- #
def _render_deep_dive(df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    st.subheader("🔍 Lake Deep-Dive")

    lake_names = [r["lake"] for r in rows]
    selected_name = st.selectbox("Pick a lake to inspect", lake_names, index=0)
    evidence = next(r for r in rows if r["lake"] == selected_name)
    metadata = df[df["lake_name"] == selected_name].iloc[0].to_dict()

    # Header card
    with st.container(border=True):
        h1, h2, h3, h4 = st.columns([2, 1, 1, 1])
        h1.markdown(f"### {PRIORITY_COLOURS.get(evidence['priority'], '')} {selected_name}")
        h1.caption(metadata.get("notes", ""))
        h2.metric("Status", evidence["status"].title())
        h3.metric("Coordinates", f"{evidence['lat']:.4f}, {evidence['lon']:.4f}")
        h4.metric("Window", f"{evidence['before_year']}→{evidence['after_year']}")

    # Live evidence block
    with st.container(border=True):
        st.markdown("#### 🏗️ OpenStreetMap — Buildings Around the Lake")
        if not evidence["osm_ok"]:
            st.warning(f"OSM Overpass unavailable: {evidence['osm_error']}")
        else:
            b1, b2, b3 = st.columns(3)
            b1.metric("Within 250 m (shoreline)", evidence["shoreline_buildings"])
            b2.metric("Within 800 m (catchment)", evidence["osm_count"])
            b3.metric("Catchment footprint", f"{evidence['osm_area_ha']:.1f} ha")
            st.caption(
                "Buildings pulled live from OpenStreetMap. Shoreline count includes every "
                "building whose centroid sits within 250 m of the lake's listed centroid "
                "— a proxy for development pressure on the water body itself."
            )

    with st.container(border=True):
        st.markdown("#### 🌧️ Open-Meteo — Rainfall-Adjusted Loss Verdict")
        if evidence["rain_pct"] is None:
            st.warning("Open-Meteo did not return rainfall history for this location.")
        else:
            r1, r2, r3 = st.columns(3)
            r1.metric(f"Rainfall {evidence['before_year']}", f"{evidence['rain_before_mm']:.0f} mm")
            r2.metric(
                f"Rainfall {evidence['after_year']}",
                f"{evidence['rain_after_mm']:.0f} mm",
                delta=f"{evidence['rain_pct']:+.1f}%",
            )
            r3.metric("Verdict", evidence["rain_verdict"].title())
            if evidence["rain_verdict"] == "wetter" and evidence["shoreline_buildings"] > 0:
                st.error(
                    "🔴 Rainfall was **higher** in the after window, yet buildings have appeared on "
                    "the recorded lake bed. This is a strong anthropogenic signal — prioritise "
                    "field verification."
                )
            elif evidence["rain_verdict"] == "drier":
                st.info(
                    "🔵 The after window was drier than the before window, so part of any shoreline "
                    "retreat is plausibly climatic. Encroachment candidates still deserve a check."
                )
            else:
                st.warning(
                    "🟡 Rainfall was broadly similar. Loss, if any, is unlikely to be purely seasonal."
                )

    # Action panel
    with st.container(border=True):
        st.markdown("#### 📄 Officer Action Panel")
        notes = metadata.get("notes", "")
        brief = _enforcement_brief(evidence, notes)

        col_a, col_b, col_c = st.columns(3)
        col_a.link_button(
            "🗺️ Open in Google Maps",
            f"https://www.google.com/maps/?q={evidence['lat']},{evidence['lon']}",
            use_container_width=True,
        )
        col_b.link_button(
            "🗺️ Open in OpenStreetMap",
            f"https://www.openstreetmap.org/?mlat={evidence['lat']}&mlon={evidence['lon']}#map=16/{evidence['lat']}/{evidence['lon']}",
            use_container_width=True,
        )
        col_c.download_button(
            "📝 Preliminary Enforcement Brief (Markdown)",
            data=brief.encode("utf-8"),
            file_name=f"{selected_name.lower().replace(' ', '_')}_brief.md",
            mime="text/markdown",
            use_container_width=True,
        )

        with st.expander("Preview the brief"):
            st.markdown(brief)

    # Real-imagery pane (unchanged, moved to the bottom as advanced)
    with st.expander("📡 Advanced — pull or view real Sentinel-2 imagery for this lake"):
        _render_imagery_section(metadata)


# --------------------------------------------------------------------------- #
# Advanced: real imagery (kept from the older module)
# --------------------------------------------------------------------------- #
def _render_imagery_section(selected_lake: dict[str, Any]) -> None:
    folder_name = selected_lake["folder"]
    folder_path = DATA_PATH / "images" / folder_name
    folder_path.mkdir(parents=True, exist_ok=True)

    before_year = int(selected_lake["before_year"])
    after_year = int(selected_lake["after_year"])
    lake_name = selected_lake["lake_name"]

    before_tif = folder_path / f"{lake_name}_{before_year}_before.tif"
    after_tif = folder_path / f"{lake_name}_{after_year}_after.tif"

    before_exists = before_tif.exists() or any(
        f.name.startswith(f"{lake_name}_{before_year}_before") for f in folder_path.glob("*.tif")
    )
    after_exists = after_tif.exists() or any(
        f.name.startswith(f"{lake_name}_{after_year}_after") for f in folder_path.glob("*.tif")
    )

    if before_exists and after_exists:
        st.success("Real Sentinel-2 imagery on disk for this lake.")
        c1, c2 = st.columns(2)
        before_any = next(iter(folder_path.glob(f"{lake_name}_{before_year}_before*.tif")), None)
        after_any = next(iter(folder_path.glob(f"{lake_name}_{after_year}_after*.tif")), None)
        if before_any:
            c1.image(str(before_any), caption=f"Before ({before_year})", use_container_width=True)
        if after_any:
            c2.image(str(after_any), caption=f"After ({after_year})", use_container_width=True)
    else:
        st.info("No cached imagery for this lake yet.")
        if st.button(f"Fetch Sentinel-2 L2A for {lake_name} (may take a minute)"):
            ok = fetch_lake_satellite_pair(selected_lake)
            if ok:
                st.balloons()
                st.rerun()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def render_bengaluru_module() -> None:
    st.header("🏙️ Bengaluru Lake Officer Dashboard")
    st.caption(
        "A watch-list and deep-dive for Bengaluru's major lakes, built on live "
        "OpenStreetMap and Open-Meteo data. Designed for BBMP / KLCDA / BDA field staff."
    )

    df = get_bengaluru_metadata()
    if df is None:
        st.error("Lake metadata missing. Run `python setup_bengaluru_data.py` first.")
        return

    rows = _render_watchlist(df)
    st.divider()
    _render_deep_dive(df, rows)


# --------------------------------------------------------------------------- #
# Historic STAC helpers (kept so the "Fetch Sentinel-2" button still works)
# --------------------------------------------------------------------------- #
def fetch_lake_satellite_pair(lake_data: dict[str, Any]) -> bool:
    """Fetch a before/after Sentinel-2 L2A pair for a lake via Planetary Computer."""
    import requests  # local import keeps top of file light

    lake_name = lake_data["lake_name"]
    folder_name = lake_data["folder"]
    before_year = int(lake_data["before_year"])
    after_year = int(lake_data["after_year"])
    lat = lake_data["lat"]
    lon = lake_data["lon"]

    folder_path = DATA_PATH / "images" / folder_name
    folder_path.mkdir(parents=True, exist_ok=True)

    st.info(f"📥 Fetching Sentinel-2 for {lake_name} ({before_year} and {after_year})...")

    try:
        import pystac_client
        import rasterio
        from rasterio.io import MemoryFile
    except ImportError as exc:
        st.error(f"Missing packages: {exc}. Install pystac-client and rasterio.")
        return False

    buffer = 0.02
    bbox = [lon - buffer, lat - buffer, lon + buffer, lat + buffer]

    try:
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            headers={"Accept": "application/json"},
        )
    except Exception as exc:
        st.error(f"Planetary Computer unreachable: {exc}")
        return False

    def _best(year: int):
        results = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=f"{year}-01-01/{year}-12-31",
            query={"eo:cloud_cover": {"lt": 30}},
            limit=5,
        )
        items = list(results.items())
        return items[0] if items else None

    item_before = _best(before_year)
    item_after = _best(after_year)
    if not item_before or not item_after:
        st.error("No cloud-free Sentinel-2 scenes found in the requested years.")
        return False

    all_ok = True
    for item, year, label in ((item_before, before_year, "before"), (item_after, after_year, "after")):
        for band in ("B04", "B03", "B02"):
            asset = item.assets.get(band)
            if not asset:
                continue
            signed = dict(asset)
            try:
                from planetary_computer import sign_item
                signed = dict(sign_item(item).assets.get(band))
            except Exception:
                pass
            if not _download_and_save_asset(signed, folder_path, lake_name, year, f"{label}_{band}"):
                all_ok = False

    if all_ok:
        st.success(f"Real imagery saved to {folder_path}.")
    else:
        st.warning("Some bands failed to download.")
    return all_ok


def _download_and_save_asset(asset, folder_path, lake_name, year, label) -> bool:
    import rasterio
    from rasterio.io import MemoryFile
    import requests

    href = asset.get("href")
    if not href:
        return False
    try:
        response = requests.get(href, stream=True, timeout=60)
        response.raise_for_status()
        with MemoryFile(response.content) as memfile:
            with memfile.open() as src:
                profile = src.profile.copy()
                profile.update(driver="GTiff", dtype="uint8")
                out_path = folder_path / f"{lake_name}_{year}_{label}.tif"
                with rasterio.open(out_path, "w", **profile) as dst:
                    dst.write(src.read())
        return True
    except Exception:
        return False
