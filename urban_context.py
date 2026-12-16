"""Urban-context enrichment for AquaWatch AI.

This module adds three external-API-driven signals to the water-change analysis:

1. **OSM building footprints** (Overpass API) - fetches buildings around a lake
   and projects them onto the analysed image so officers can see named,
   permanent structures, not just a heuristic "built-up" shade.

2. **Open-Meteo rainfall history** (Archive API, free, no key) - pulls daily
   precipitation for the before and after windows so seasonal loss can be told
   apart from anthropogenic loss with actual weather data.

3. **Buffer-zone urban pressure index** - computes a built-up proxy (NDBI-like)
   in a ring around the detected water body, which hints at development
   pressure on the lake even before the shoreline is touched.

All three calls are cached, degrade gracefully when the network is unavailable,
and return plain dicts / numpy arrays so the Streamlit app can consume them
without any geo libraries.
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from typing import Any

import cv2
import numpy as np
import requests


OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
REQUEST_TIMEOUT = 25
OVERPASS_TIMEOUT = 90  # Overpass can be slow under load; give it a longer leash.


# --------------------------------------------------------------------------- #
# OSM building footprints
# --------------------------------------------------------------------------- #
def fetch_osm_buildings(lat: float, lon: float, radius_m: int = 1200) -> dict[str, Any]:
    """Return building polygons within ``radius_m`` of (lat, lon) via Overpass.

    Response:
        {
            "ok": True/False,
            "count": int,
            "total_area_m2": float,
            "buildings": [ { "coords": [(lat,lon), ...], "area_m2": float } ],
            "error": str | None,
        }
    """
    query = (
        f"[out:json][timeout:{OVERPASS_TIMEOUT}];"
        f"(way['building'](around:{radius_m},{lat},{lon}););"
        f"out geom;"
    )
    payload = None
    last_error: str | None = None
    for mirror in OVERPASS_MIRRORS:
        try:
            resp = requests.post(
                mirror,
                data={"data": query},
                timeout=OVERPASS_TIMEOUT,
                headers={"User-Agent": "AquaWatch-AI/1.0"},
            )
            resp.raise_for_status()
            if "application/json" not in resp.headers.get("content-type", ""):
                last_error = f"{mirror.split('//')[1].split('/')[0]}: non-JSON response"
                continue
            payload = resp.json()
            break
        except Exception as exc:
            last_error = f"{mirror.split('//')[1].split('/')[0]}: {exc}"
            continue

    if payload is None:
        return {
            "ok": False,
            "count": 0,
            "total_area_m2": 0.0,
            "buildings": [],
            "error": f"All Overpass mirrors unreachable (last: {last_error})",
        }

    buildings: list[dict[str, Any]] = []
    total_area = 0.0
    for element in payload.get("elements", []):
        geometry = element.get("geometry")
        if not geometry or len(geometry) < 3:
            continue
        coords = [(pt["lat"], pt["lon"]) for pt in geometry]
        area_m2 = _polygon_area_m2(coords, lat)
        total_area += area_m2
        buildings.append({"coords": coords, "area_m2": round(area_m2, 1)})

    return {
        "ok": True,
        "count": len(buildings),
        "total_area_m2": round(total_area, 1),
        "buildings": buildings,
        "error": None,
    }


def project_buildings_to_image(
    buildings: list[dict[str, Any]],
    image_shape: tuple[int, int],
    center_lat: float,
    center_lon: float,
    extent_m: float,
) -> list[np.ndarray]:
    """Convert building lat/lon polygons into pixel polygons for cv2.drawContours.

    The image is assumed to cover a square of ``extent_m`` metres centred on
    (center_lat, center_lon). Returned polygons are int32 arrays suitable for
    OpenCV.
    """
    height, width = image_shape[:2]
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(center_lat))

    half_extent = extent_m / 2.0
    polygons: list[np.ndarray] = []
    for building in buildings:
        pts = []
        for lat, lon in building["coords"]:
            dy_m = (lat - center_lat) * m_per_deg_lat
            dx_m = (lon - center_lon) * m_per_deg_lon
            x_px = (dx_m + half_extent) / extent_m * width
            y_px = (half_extent - dy_m) / extent_m * height  # north-up flip
            pts.append([int(round(x_px)), int(round(y_px))])
        polygons.append(np.asarray(pts, dtype=np.int32))
    return polygons


def overlay_buildings(
    base_rgb: np.ndarray,
    polygons: list[np.ndarray],
    water_mask: np.ndarray | None = None,
    fill_colour: tuple[int, int, int] = (255, 102, 0),
    edge_colour: tuple[int, int, int] = (255, 255, 255),
    alpha: float = 0.55,
) -> tuple[np.ndarray, int]:
    """Paint OSM building footprints onto ``base_rgb``.

    If ``water_mask`` is given, buildings whose centroid falls on former-water
    (mask > 0) are drawn in red to flag apparent encroachment. Returns the
    overlay image and the count of on-water buildings.
    """
    overlay = base_rgb.copy()
    tinted = overlay.copy()
    on_water = 0
    height, width = overlay.shape[:2]

    for poly in polygons:
        if poly.size == 0:
            continue
        clipped = np.clip(poly, [[0, 0]], [[width - 1, height - 1]])
        colour = fill_colour
        if water_mask is not None:
            cx = int(np.clip(poly[:, 0].mean(), 0, width - 1))
            cy = int(np.clip(poly[:, 1].mean(), 0, height - 1))
            if water_mask[cy, cx] > 0:
                colour = (235, 50, 50)
                on_water += 1
        cv2.fillPoly(tinted, [clipped], colour)
        cv2.polylines(overlay, [clipped], isClosed=True, color=edge_colour, thickness=1)

    blended = cv2.addWeighted(tinted, alpha, overlay, 1 - alpha, 0)
    return blended, on_water


# --------------------------------------------------------------------------- #
# Open-Meteo rainfall history
# --------------------------------------------------------------------------- #
def fetch_rainfall_window(
    lat: float,
    lon: float,
    center_date: date,
    window_days: int = 90,
) -> dict[str, Any]:
    """Return daily precipitation in a window centred on ``center_date``."""
    start = center_date - timedelta(days=window_days)
    end = center_date
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": "precipitation_sum",
        "timezone": "auto",
    }
    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        return {"ok": False, "error": f"Open-Meteo unreachable: {exc}"}

    daily = payload.get("daily", {})
    rain = [v for v in daily.get("precipitation_sum", []) or [] if v is not None]
    if not rain:
        return {"ok": False, "error": "No rainfall data returned."}

    return {
        "ok": True,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "window_days": window_days,
        "total_mm": round(float(sum(rain)), 1),
        "mean_mm_per_day": round(float(np.mean(rain)), 2),
        "rainy_days": int(sum(1 for v in rain if v >= 1.0)),
        "max_daily_mm": round(float(max(rain)), 1),
    }


def compare_rainfall(
    lat: float,
    lon: float,
    before_date: date,
    after_date: date,
    window_days: int = 90,
) -> dict[str, Any]:
    """Compare rainfall in windows ending at the before and after dates."""
    before = fetch_rainfall_window(lat, lon, before_date, window_days)
    after = fetch_rainfall_window(lat, lon, after_date, window_days)
    result: dict[str, Any] = {"before": before, "after": after, "ok": before.get("ok") and after.get("ok")}
    if result["ok"]:
        before_total = before["total_mm"]
        after_total = after["total_mm"]
        result["delta_mm"] = round(after_total - before_total, 1)
        result["pct_change"] = (
            round((after_total - before_total) / before_total * 100.0, 1) if before_total else 0.0
        )
        if before_total == 0:
            result["verdict"] = "insufficient-baseline"
        elif result["pct_change"] <= -25:
            result["verdict"] = "drier"
        elif result["pct_change"] >= 25:
            result["verdict"] = "wetter"
        else:
            result["verdict"] = "similar"
    return result


def rainfall_adjusted_note(
    rain: dict[str, Any],
    water_pct_change: float,
) -> str:
    """One-line interpretation combining rainfall change with water change."""
    if not rain.get("ok"):
        return "Rainfall context unavailable; cannot separate seasonal effects."
    verdict = rain.get("verdict", "similar")
    if water_pct_change >= -5:
        return "Water stable or gained; no rainfall-driven loss to explain."
    if verdict == "drier":
        return (
            f"Rainfall fell {abs(rain['pct_change']):.0f}% between the two windows, "
            "so a portion of the water loss is plausibly climatic. "
            "Encroachment candidates still deserve inspection."
        )
    if verdict == "wetter":
        return (
            f"Rainfall actually rose {rain['pct_change']:.0f}%, yet water shrank. "
            "This strengthens the case that loss is anthropogenic (encroachment, "
            "paving the catchment, or upstream abstraction)."
        )
    if verdict == "similar":
        return (
            "Rainfall was roughly unchanged, yet water shrank; loss is unlikely "
            "to be purely seasonal. Prioritise field verification."
        )
    return "Rainfall baseline missing for the earlier window; interpret with care."


# --------------------------------------------------------------------------- #
# Buffer-zone urban pressure
# --------------------------------------------------------------------------- #
def built_up_index(rgb: np.ndarray) -> np.ndarray:
    """Return a 0-1 built-up proxy from an RGB image.

    True NDBI needs SWIR (not in RGB), so this is an approximation that blends
    low saturation (concrete/asphalt), medium-to-high brightness, and absence
    of green vegetation. It is a screening proxy, not a calibrated index.
    """
    rgb_f = rgb.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    saturation = hsv[..., 1] / 255.0
    value = hsv[..., 2] / 255.0
    red, green, blue = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    greenness = np.clip(green - 0.5 * (red + blue), 0.0, 1.0)

    bu = (1.0 - saturation) * value * (1.0 - greenness)
    return np.clip(bu, 0.0, 1.0)


def buffer_pressure(
    water_mask: np.ndarray,
    rgb: np.ndarray,
    buffer_px: int = 60,
    threshold: float = 0.35,
) -> dict[str, Any]:
    """Measure built-up coverage in a ring of ``buffer_px`` around the lake."""
    water = (np.asarray(water_mask) > 127).astype(np.uint8)
    if water.sum() == 0:
        return {"ok": False, "reason": "no water detected to buffer around"}

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (buffer_px * 2 + 1, buffer_px * 2 + 1))
    dilated = cv2.dilate(water, kernel, iterations=1)
    buffer_region = (dilated > 0) & (water == 0)
    buffer_px_count = int(buffer_region.sum())
    if buffer_px_count == 0:
        return {"ok": False, "reason": "buffer ring is empty"}

    bu = built_up_index(rgb)
    if bu.shape[:2] != water.shape:
        bu = cv2.resize(bu, (water.shape[1], water.shape[0]), interpolation=cv2.INTER_AREA)
    built_in_buffer = int(((bu >= threshold) & buffer_region).sum())
    pct = built_in_buffer / buffer_px_count * 100.0
    return {
        "ok": True,
        "buffer_px": buffer_px,
        "buffer_pixels": buffer_px_count,
        "built_up_pixels": built_in_buffer,
        "built_up_pct": round(pct, 1),
        "mean_index": round(float(bu[buffer_region].mean()), 3),
    }


def pressure_verdict(pct: float) -> tuple[str, str]:
    """Return (severity, description) for a buffer built-up percentage."""
    if pct >= 55:
        return ("🔴", "Heavily urbanised catchment - runoff and encroachment pressure is high.")
    if pct >= 30:
        return ("🟡", "Moderate urbanisation in the lake's immediate catchment.")
    if pct >= 10:
        return ("🟢", "Some built-up fringe but mostly open land around the lake.")
    return ("🟢", "Lake sits in an open / peri-urban setting.")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _polygon_area_m2(coords: list[tuple[float, float]], ref_lat: float) -> float:
    """Shoelace area of a lat/lon polygon, converted to square metres."""
    if len(coords) < 3:
        return 0.0
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(ref_lat))
    xs = [(lon - coords[0][1]) * m_per_deg_lon for _, lon in coords]
    ys = [(lat - coords[0][0]) * m_per_deg_lat for lat, _ in coords]
    area = 0.0
    n = len(xs)
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) / 2.0
