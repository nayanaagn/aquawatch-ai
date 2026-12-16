"""AquaWatch AI - satellite water body monitoring dashboard.

Detects water bodies with a U-Net (or a classical water index), compares two
acquisition dates and screens lost-water zones for encroachment.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import csv
import io
import json
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image

import synthetic
from change_detection import analyse_change
from water_detection import DEFAULT_CHECKPOINT, METHODS, WaterDetector, resize_longest_side
from water_index import area_hectares, stretch_percentiles
import bengaluru_module
import multiclass_logic
import urban_context

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "sample_data"
IMAGE_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "webp"]

st.set_page_config(page_title="AquaWatch AI", page_icon="🛰️", layout="wide")


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_detector(checkpoint_mtime: float | None) -> WaterDetector:
    """Load the U-Net once per session (``checkpoint_mtime`` busts the cache)."""
    return WaterDetector(DEFAULT_CHECKPOINT if checkpoint_mtime else None)


@st.cache_data(show_spinner=False)
def demo_scene(name: str) -> np.ndarray:
    path = SAMPLE_DIR / name
    if not path.exists():
        synthetic.write_demo_scenes(SAMPLE_DIR)
    return np.asarray(Image.open(path).convert("RGB")).copy()


def checkpoint_mtime() -> float | None:
    if DEFAULT_CHECKPOINT.exists():
        return DEFAULT_CHECKPOINT.stat().st_mtime
    return None


# --------------------------------------------------------------------------- #
# Small image helpers
# --------------------------------------------------------------------------- #
def decode_image(data: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return np.asarray(image).copy()


def decode_band(data: bytes) -> np.ndarray:
    band = Image.open(io.BytesIO(data))
    if band.mode == "P":
        band = band.convert("RGB")
    return np.asarray(band.convert("L")).copy()


def png_bytes(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def mask_rgb(mask: np.ndarray) -> np.ndarray:
    """Render a water mask as blue-on-dark for display."""
    water = np.asarray(mask) > 127
    out = np.zeros((*water.shape, 3), dtype=np.uint8)
    out[...] = (18, 22, 28)
    out[water] = (46, 132, 214)
    return out


def match_shapes(after: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if after.shape[:2] == shape:
        return after
    return cv2.resize(after, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items() if k != "mask"}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


# --------------------------------------------------------------------------- #
# Urbanization analysis helpers
# --------------------------------------------------------------------------- #
def compute_urbanization_transitions(before_rgb: np.ndarray, after_rgb: np.ndarray,
                                      before_mask: np.ndarray, after_mask: np.ndarray,
                                      m2_per_px: float = 100.0) -> dict[str, Any]:
    """
    Compute urbanization transition metrics from water masks and RGB imagery.

    Uses the multi-class logic to analyze transitions from water to:
    - Built-up (encroachment)
    - Vegetation (hyacinth/vegetation growth)
    - Bare soil (exposed lake bed)
    """
    from water_index import land_signal

    # Get land signal from after image to classify lost-water pixels
    signal = land_signal(after_rgb)
    if signal.shape[:2] != before_mask.shape[:2]:
        signal = cv2.resize(signal, (before_mask.shape[1], before_mask.shape[0]), interpolation=cv2.INTER_AREA)

    before_water = (before_mask > 127).astype(np.uint8)
    after_water = (after_mask > 127).astype(np.uint8)

    lost_water = before_water & (~after_water)
    gained_water = after_water & (~before_water)
    stable_water = before_water & after_water

    # Analyze lost water pixels for urbanization signals
    lost_signal = signal[lost_water == 1] if lost_water.any() else np.array([])

    hectares_per_px = m2_per_px / 10_000.0

    transitions = {
        "stable_water_ha": float(stable_water.sum() * hectares_per_px),
        "lost_water_ha": float(lost_water.sum() * hectares_per_px),
        "gained_water_ha": float(gained_water.sum() * hectares_per_px),
        "net_change_ha": float((after_water.sum() - before_water.sum()) * hectares_per_px),
    }

    if len(lost_signal) > 0:
        # Classify lost water based on land signal
        # Low signal (<0.3): damp lake bed / seasonal retreat
        # Medium signal (0.3-0.6): vegetation / hyacinth
        # High signal (>0.6): built-up / impervious
        seasonal_retreat = float(np.sum(lost_signal < 0.3) * hectares_per_px)
        vegetation_growth = float(np.sum((lost_signal >= 0.3) & (lost_signal < 0.6)) * hectares_per_px)
        built_up_encroachment = float(np.sum(lost_signal >= 0.6) * hectares_per_px)

        transitions["seasonal_retreat_ha"] = seasonal_retreat
        transitions["vegetation_infestation_ha"] = vegetation_growth
        transitions["built_up_encroachment_ha"] = built_up_encroachment
        transitions["total_lost_classified_ha"] = seasonal_retreat + vegetation_growth + built_up_encroachment

        # Percentages
        total_lost = transitions["lost_water_ha"]
        if total_lost > 0:
            transitions["seasonal_retreat_pct"] = (seasonal_retreat / total_lost) * 100
            transitions["vegetation_infestation_pct"] = (vegetation_growth / total_lost) * 100
            transitions["built_up_encroachment_pct"] = (built_up_encroachment / total_lost) * 100
        else:
            transitions["seasonal_retreat_pct"] = 0
            transitions["vegetation_infestation_pct"] = 0
            transitions["built_up_encroachment_pct"] = 0
    else:
        transitions.update({
            "seasonal_retreat_ha": 0,
            "vegetation_infestation_ha": 0,
            "built_up_encroachment_ha": 0,
            "total_lost_classified_ha": 0,
            "seasonal_retreat_pct": 0,
            "vegetation_infestation_pct": 0,
            "built_up_encroachment_pct": 0,
        })

    return transitions


def render_urbanization_insights(transitions: dict[str, Any]) -> None:
    """Render urbanization analysis insights as styled metric cards."""

    # Main urbanization metrics row
    with st.container(border=True):
        st.markdown("#### 🏙️ Urbanization & Land-Use Transition Analysis")
        st.caption("Breakdown of lost-water areas by surface type in the later image. This screening separates seasonal dynamics from potential permanent conversion.")

        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.metric(
                "🏗️ Built-Up Encroachment",
                f"{transitions.get('built_up_encroachment_ha', 0):.1f} ha",
                delta=f"{transitions.get('built_up_encroachment_pct', 0):.1f}% of lost water",
                delta_color="inverse",
                help="Lost water now showing impervious/built-up signatures. High confidence indicator of permanent conversion."
            )

        with m2:
            st.metric(
                "🌿 Vegetation / Hyacinth",
                f"{transitions.get('vegetation_infestation_ha', 0):.1f} ha",
                delta=f"{transitions.get('vegetation_infestation_pct', 0):.1f}% of lost water",
                delta_color="normal",
                help="Lost water now showing vegetation signatures. Could indicate hyacinth infestation or natural wetland succession."
            )

        with m3:
            st.metric(
                "🏜️ Seasonal Retreat (Damp Bed)",
                f"{transitions.get('seasonal_retreat_ha', 0):.1f} ha",
                delta=f"{transitions.get('seasonal_retreat_pct', 0):.1f}% of lost water",
                delta_color="normal",
                help="Lost water showing low land signal - likely exposed damp lake bed from seasonal drawdown or drought."
            )

        with m4:
            total_lost = transitions.get('lost_water_ha', 0)
            st.metric(
                "💧 Total Water Lost",
                f"{total_lost:.1f} ha",
                delta=f"Net: {transitions.get('net_change_ha', 0):+.1f} ha",
                delta_color="inverse",
                help="Total water area lost between the two dates."
            )

    # Interpretation cards
    st.markdown("#### 📋 Interpretation & Risk Assessment")

    built_up_pct = transitions.get('built_up_encroachment_pct', 0)
    veg_pct = transitions.get('vegetation_infestation_pct', 0)
    seasonal_pct = transitions.get('seasonal_retreat_pct', 0)

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            if built_up_pct > 30:
                st.error("🔴 **High Encroachment Risk**")
                st.markdown(f"""
                **{built_up_pct:.1f}%** of lost water shows built-up signatures.

                **Action:** Prioritize field verification and high-res imagery review.
                Likely permanent conversion to impervious surfaces.
                """)
            elif built_up_pct > 10:
                st.warning("🟡 **Moderate Encroachment Risk**")
                st.markdown(f"""
                **{built_up_pct:.1f}%** of lost water shows built-up signatures.

                **Action:** Monitor with follow-up imagery. Check revenue records
                for land-use changes.
                """)
            else:
                st.success("🟢 **Low Encroachment Risk**")
                st.markdown(f"""
                **{built_up_pct:.1f}%** of lost water shows built-up signatures.

                **Action:** Routine monitoring sufficient. Changes likely seasonal.
                """)

    with col2:
        with st.container(border=True):
            if veg_pct > 40:
                st.warning("🟡 **Significant Vegetation Growth**")
                st.markdown(f"""
                **{veg_pct:.1f}%** of lost water now vegetated.

                **Likely:** Water hyacinth infestation or wetland succession.

                **Action:** Consider ecological assessment. Hyacinth can
                accelerate eutrophication.
                """)
            elif veg_pct > 15:
                st.info("🔵 **Moderate Vegetation Growth**")
                st.markdown(f"""
                **{veg_pct:.1f}%** of lost water now vegetated.

                **Likely:** Natural wetland fringe expansion or
                early hyacinth colonization.

                **Action:** Monitor for spread in subsequent dates.
                """)
            else:
                st.success("🟢 **Minimal Vegetation Change**")
                st.markdown(f"""
                **{veg_pct:.1f}%** of lost water now vegetated.

                Water loss not primarily driven by vegetation.
                """)

    with col3:
        with st.container(border=True):
            if seasonal_pct > 70:
                st.info("🔵 **Predominantly Seasonal**")
                st.markdown(f"""
                **{seasonal_pct:.1f}%** of lost water is seasonal retreat.

                **Interpretation:** Water loss likely driven by
                climatic/hydrological factors (drought, upstream
                abstraction, seasonal cycle).

                **Action:** Correlate with rainfall & reservoir data.
                """)
            elif seasonal_pct > 40:
                st.warning("🟡 **Mixed Drivers**")
                st.markdown(f"""
                **{seasonal_pct:.1f}%** seasonal, but notable
                permanent conversion signals present.

                **Interpretation:** Both climate and anthropogenic
                factors at play.

                **Action:** Disaggregate drivers with time-series analysis.
                """)
            else:
                st.error("🔴 **Anthropogenic Dominance**")
                st.markdown(f"""
                Only **{seasonal_pct:.1f}%** seasonal retreat.

                **Interpretation:** Water loss primarily driven by
                land-use change, not climate.

                **Action:** Urgent investigation of conversion drivers.
                """)


# --------------------------------------------------------------------------- #
# Urban-context (OSM + Open-Meteo + buffer pressure)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, ttl=3600)
def _cached_osm_buildings(lat: float, lon: float, radius_m: int) -> dict:
    return urban_context.fetch_osm_buildings(lat, lon, radius_m)


@st.cache_data(show_spinner=False, ttl=3600)
def _cached_rainfall(lat: float, lon: float, before_iso: str, after_iso: str, window: int) -> dict:
    return urban_context.compare_rainfall(
        lat, lon, date.fromisoformat(before_iso), date.fromisoformat(after_iso), window
    )


def render_urban_context(
    after_rgb: np.ndarray,
    after_mask: np.ndarray,
    lost_mask: np.ndarray,
    percent_change: float,
    lat: float | None,
    lon: float | None,
    extent_m: float,
    before_iso: str | None,
    after_iso: str | None,
) -> dict[str, Any]:
    """Render the Urban Context block and return the collected context dict."""
    out: dict[str, Any] = {}

    st.markdown("---")
    with st.container(border=True):
        st.markdown("#### 🌐 Urban Context — External API Evidence")
        st.caption(
            "Signals pulled live from OpenStreetMap (building footprints) and "
            "Open-Meteo (rainfall history) to back up the on-image heuristics "
            "with independent, auditable data."
        )

        # --- Buffer-zone urban pressure (always available, no coords needed)
        pressure = urban_context.buffer_pressure(after_mask, after_rgb)
        if pressure["ok"]:
            icon, verdict = urban_context.pressure_verdict(pressure["built_up_pct"])
            p1, p2, p3 = st.columns(3)
            p1.metric(
                f"{icon} Buffer Urbanisation",
                f"{pressure['built_up_pct']:.1f}%",
                help="Built-up proxy inside a ring around the current lake — "
                     "development pressure on the catchment, not only on the bed.",
            )
            p2.metric("Buffer Width", f"{pressure['buffer_px']} px")
            p3.metric("Built-Up Pixels", f"{pressure['built_up_pixels']:,}")
            st.caption(verdict)
            out["buffer_pressure"] = pressure

        # --- Rainfall from Open-Meteo
        if lat is not None and lon is not None and before_iso and after_iso:
            with st.spinner("Fetching Open-Meteo rainfall history..."):
                rain = _cached_rainfall(lat, lon, before_iso, after_iso, 90)
            out["rainfall"] = rain

            st.markdown("##### 🌧️ Rainfall Context (90-day windows)")
            if rain.get("ok"):
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Before window", f"{rain['before']['total_mm']:.0f} mm")
                r2.metric("After window", f"{rain['after']['total_mm']:.0f} mm",
                          delta=f"{rain['delta_mm']:+.0f} mm")
                r3.metric("Δ Rainfall", f"{rain['pct_change']:+.1f}%")
                r4.metric("Verdict", rain["verdict"].title())
                note = urban_context.rainfall_adjusted_note(rain, percent_change)
                if rain["verdict"] == "wetter" and percent_change < -5:
                    st.error(f"🔴 {note}")
                elif rain["verdict"] == "drier" and percent_change < -5:
                    st.info(f"🔵 {note}")
                else:
                    st.warning(f"🟡 {note}")
            else:
                st.info(f"Rainfall data unavailable: {rain.get('before', {}).get('error') or rain.get('after', {}).get('error') or 'unknown'}")
        else:
            st.caption("💡 Enter the lake's latitude, longitude and the two acquisition dates in the sidebar to activate rainfall context.")

        # --- OSM buildings
        if lat is not None and lon is not None:
            radius_m = int(extent_m / 2)
            with st.spinner(f"Fetching OSM buildings within {radius_m} m..."):
                osm = _cached_osm_buildings(lat, lon, radius_m)
            out["osm"] = osm

            st.markdown("##### 🏗️ OSM Building Footprints")
            if osm["ok"]:
                polygons = urban_context.project_buildings_to_image(
                    osm["buildings"], after_rgb.shape, lat, lon, extent_m
                )
                overlay, on_water = urban_context.overlay_buildings(
                    after_rgb, polygons, water_mask=lost_mask.astype(np.uint8) * 255
                )
                b1, b2, b3 = st.columns(3)
                b1.metric("Buildings in frame", f"{osm['count']:,}")
                b2.metric("Total footprint", f"{osm['total_area_m2']/10_000:.1f} ha")
                b3.metric(
                    "On former water",
                    f"{on_water}",
                    delta="potential encroachment" if on_water else "none detected",
                    delta_color="inverse" if on_water else "off",
                )
                st.image(
                    overlay,
                    caption=f"After image with {osm['count']} OSM buildings "
                            f"(orange = normal, red = sitting on lost-water pixels)",
                    use_container_width=True,
                )
                out["on_water_buildings"] = on_water
            else:
                st.info(f"OSM Overpass returned no data: {osm.get('error', 'unknown')}")
        else:
            st.caption("💡 Enter lake coordinates in the sidebar to overlay OSM building footprints onto the after image.")

    return out


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def sidebar(detector: WaterDetector) -> dict[str, Any]:
    with st.sidebar:
        st.header("⚙️ Detection Settings")

        # Method selection with segmented control
        method = st.segmented_control(
            "Water Detection Method",
            options=list(METHODS.keys()),
            format_func=lambda key: METHODS[key],
            default="auto",
            help="Auto uses U-Net if checkpoint exists, otherwise water index"
        )

        # Auto threshold toggle
        auto_threshold = st.checkbox("Automatic threshold (Otsu)", value=True,
                                     help="Automatically finds optimal threshold using Otsu's method")

        threshold = st.slider(
            "Water Index Threshold",
            min_value=-0.40,
            max_value=0.80,
            value=0.05,
            step=0.01,
            disabled=auto_threshold,
            help="Only used for index methods; ignored by U-Net"
        )

        min_area = int(st.number_input(
            "Minimum Water Body (pixels)",
            16, 200_000, 200, step=50,
            help="Smaller water bodies will be removed as noise"
        ))

        harmonise = st.checkbox(
            "Harmonise Brightness Between Dates",
            value=True,
            help="Percentile stretch per date reduces false change from exposure/atmosphere"
        )

        st.divider()
        st.header("📊 Change Analysis")

        m2_per_px = float(st.number_input(
            "Pixel Area (m²)",
            1.0, 10_000.0, 100.0, step=10.0,
            help="Sentinel-2 at 10 m resolution = 100 m² per pixel"
        ))

        min_zone = int(st.number_input(
            "Minimum Change Zone (pixels)",
            16, 200_000, 400, step=50,
            help="Smaller change zones will be filtered out"
        ))

        min_land_score = float(st.slider(
            "Encroachment Land-Signal Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.30,
            step=0.05,
            help="Lost-water zones with land signal above this are flagged as encroachment candidates"
        ))

        st.divider()
        st.header("🌐 Urban Context (optional)")
        st.caption("Enable OSM buildings + Open-Meteo rainfall for the analysed lake.")

        enable_context = st.checkbox("Enable urban context", value=False,
                                     help="Fetches external data from OpenStreetMap and Open-Meteo.")
        lat = st.number_input("Lake latitude", -90.0, 90.0, 12.9716, step=0.0001, format="%.4f",
                               disabled=not enable_context)
        lon = st.number_input("Lake longitude", -180.0, 180.0, 77.5946, step=0.0001, format="%.4f",
                               disabled=not enable_context)
        extent_m = float(st.number_input(
            "Image extent (metres, side of frame)", 200.0, 20_000.0, 2000.0, step=100.0,
            disabled=not enable_context,
            help="How wide the uploaded image is on the ground. 2 km is a typical Sentinel-2 crop."
        ))
        before_date = st.date_input("Before date", value=date(2018, 1, 1),
                                     disabled=not enable_context)
        after_date_val = st.date_input("After date", value=date(2024, 1, 1),
                                        disabled=not enable_context)

        st.divider()

        # Detector status
        st.caption(detector.description)
        if not detector.unet_available:
            st.warning(
                "⚠️ No U-Net checkpoint found. Run `python train_unet.py` to create "
                "`models/water_unet.pt`, or keep using the water index baseline."
            )
        else:
            st.success("✅ U-Net model loaded and ready")

    return {
        "method": method,
        "threshold": None if auto_threshold else threshold,
        "min_area": min_area,
        "harmonise": harmonise,
        "m2_per_px": m2_per_px,
        "min_zone": min_zone,
        "min_land_score": min_land_score,
        "urban_enabled": enable_context,
        "lat": lat if enable_context else None,
        "lon": lon if enable_context else None,
        "extent_m": extent_m,
        "before_iso": before_date.isoformat() if enable_context else None,
        "after_iso": after_date_val.isoformat() if enable_context else None,
    }


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
def change_view(detector: WaterDetector, settings: dict[str, Any]) -> None:
    # Header section
    st.markdown("### 🔄 Change Analysis")
    st.caption("Upload before/after satellite images to detect water body changes and screen for encroachment")

    # Upload section with columns
    with st.container(border=True):
        st.markdown("#### 📤 Image Upload")
        left, right = st.columns(2)
        with left:
            before_file = st.file_uploader(
                "Before Image (Earlier Date)",
                IMAGE_TYPES,
                key="before_file",
                help="Satellite image from the earlier acquisition date"
            )
        with right:
            after_file = st.file_uploader(
                "After Image (Later Date)",
                IMAGE_TYPES,
                key="after_file",
                help="Satellite image from the later acquisition date"
            )

        nir_file = st.file_uploader(
            "Optional NIR Band (Enables True NDWI)",
            IMAGE_TYPES,
            key="nir_file",
            help="Near-infrared band covering the same area for true NDWI calculation"
        )

        use_demo = st.checkbox(
            "Use Bundled Demo Scenes",
            value=not (before_file or after_file),
            disabled=bool(before_file or after_file),
            help="Try the app with pre-loaded demo imagery of a lake over two dates"
        )

    # Load images
    if before_file and after_file:
        before_rgb = resize_longest_side(decode_image(before_file.getvalue()))
        after_rgb = resize_longest_side(decode_image(after_file.getvalue()))
        source = "your uploads"
    elif use_demo:
        before_rgb = demo_scene("before.png")
        after_rgb = demo_scene("after.png")
        source = "bundled demo scenes"
    else:
        st.info("👆 Upload a before and after image, or enable the demo scenes to try the analysis.")
        return

    after_rgb = match_shapes(after_rgb, before_rgb.shape[:2])
    before_nir = after_nir = None
    if nir_file is not None:
        nir = resize_longest_side(decode_band(nir_file.getvalue()))
        nir = cv2.resize(nir, (before_rgb.shape[1], before_rgb.shape[0]), interpolation=cv2.INTER_AREA)
        before_nir = after_nir = nir

    overlay_source = before_rgb
    before_proc = stretch_percentiles(before_rgb) if settings["harmonise"] else before_rgb
    after_proc = stretch_percentiles(after_rgb) if settings["harmonise"] else after_rgb

    if settings["harmonise"]:
        overlay_source = after_proc

    # Processing
    with st.spinner("🔍 Segmenting water and comparing dates..."):
        before_mask, before_info = detector.mask_with_fallback(
            before_proc,
            nir=before_nir,
            method=settings["method"],
            threshold=settings["threshold"],
            min_area_px=settings["min_area"],
        )
        after_mask, after_info = detector.mask_with_fallback(
            after_proc,
            nir=after_nir,
            method=settings["method"],
            threshold=settings["threshold"],
            min_area_px=settings["min_area"],
        )
        result = analyse_change(
            before_mask,
            after_mask,
            after_rgb=overlay_source,
            m2_per_px=settings["m2_per_px"],
            min_zone_px=settings["min_zone"],
            min_land_score=settings["min_land_score"],
        )

    stats = result["stats"]
    for info in (before_info, after_info):
        if info.get("fallback"):
            st.warning(info["fallback"])

    st.caption(
        f"Source: {source} · {before_rgb.shape[1]}×{before_rgb.shape[0]} px · "
        f"method: {before_info['method']} ({before_info.get('index_name', 'U-Net')}) · "
        f"threshold: {before_info['threshold']:.3f}"
    )

    # Key Metrics Row
    with st.container(border=True):
        st.markdown("#### 📈 Headline Water Change Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("💧 Water Before", f"{stats['water_before_ha']:.0f} ha")
        m2.metric("💧 Water After", f"{stats['water_after_ha']:.0f} ha")
        m3.metric(
            "📊 Net Change",
            f"{stats['net_change_ha']:+.0f} ha",
            delta=f"{stats['percent_change']:+.1f} %",
            delta_color="inverse",
        )
        zones = int(stats["candidate_count"])
        m4.metric(
            "🎯 Encroachment Candidates",
            f"{zones} zone{'s' if zones != 1 else ''}",
            delta=f"{stats['candidate_area_ha']:.0f} ha",
            delta_color="inverse",
        )

    # Urbanization Transition Analysis
    st.markdown("---")
    transitions = compute_urbanization_transitions(
        before_rgb, after_rgb, before_mask, after_mask, settings["m2_per_px"]
    )
    render_urbanization_insights(transitions)

    # Urban Context — external APIs (OSM + Open-Meteo + buffer pressure)
    lost_mask = result["masks"]["lost"]
    urban_evidence = render_urban_context(
        after_rgb=overlay_source,
        after_mask=after_mask,
        lost_mask=lost_mask,
        percent_change=float(stats.get("percent_change", 0.0)),
        lat=settings.get("lat"),
        lon=settings.get("lon"),
        extent_m=settings.get("extent_m", 2000.0),
        before_iso=settings.get("before_iso"),
        after_iso=settings.get("after_iso"),
    )

    # Visual Comparison
    st.markdown("---")
    with st.container(border=True):
        st.markdown("#### 🖼️ Water Detection Results")
        col_b, col_bm, col_a, col_am = st.columns(4)
        col_b.image(before_rgb, caption="Before Image", use_container_width=True)
        col_bm.image(mask_rgb(before_mask), caption="Water Mask (Before)", use_container_width=True)
        col_a.image(after_rgb, caption="After Image", use_container_width=True)
        col_am.image(mask_rgb(after_mask), caption="Water Mask (After)", use_container_width=True)

    # Change Detection Maps
    with st.container(border=True):
        st.markdown("#### 🗺️ Change Detection Maps")
        col_map, col_overlay = st.columns(2)
        col_map.image(
            result["change_map"],
            caption="Change Map (Red: Lost, Cyan: Gained, Blue: Stable Water)",
            use_container_width=True
        )
        if result["overlay"] is not None:
            col_overlay.image(
                result["overlay"],
                caption="Overlay on After Image (Yellow: Encroachment Candidates)",
                use_container_width=True,
            )

    # Encroachment Candidates Table
    st.markdown("---")
    with st.container(border=True):
        st.markdown("#### 🎯 Encroachment Candidate Zones")
        if result["candidates"]:
            rows = [
                {
                    "Zone": c["zone"],
                    "Area (ha)": round(c["area_ha"], 3),
                    "Land Signal": c["land_score"],
                    "Solidity": c["solidity"],
                    "Centre (x, y)": f"{c['centroid_x']}, {c['centroid_y']}",
                }
                for c in result["candidates"]
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            st.caption(
                "Candidates are groups of lost water whose surface in the later image reads "
                "like vegetation, bare soil or built-up land, so damp seasonal retreat is not "
                "listed. This is screening evidence only - confirm on the ground before acting."
            )
        else:
            st.info(
                "No lost-water area above the minimum size reads as land in the later image. "
                "Lower the land-signal threshold, or check the change map for retreat."
            )

    # Downloads
    with st.expander("📥 Download Results", expanded=False):
        with st.container(border=True):
            d1, d2, d3, d4 = st.columns(4)
            d1.download_button(
                "Change Map (PNG)",
                png_bytes(result["change_map"]),
                "change_map.png",
                "image/png",
                use_container_width=True
            )
            if result["overlay"] is not None:
                d2.download_button(
                    "Overlay (PNG)",
                    png_bytes(result["overlay"]),
                    "change_overlay.png",
                    "image/png",
                    use_container_width=True
                )
            d3.download_button(
                "Before Mask (PNG)",
                png_bytes(before_mask),
                "before_mask.png",
                "image/png",
                use_container_width=True
            )
            d4.download_button(
                "After Mask (PNG)",
                png_bytes(after_mask),
                "after_mask.png",
                "image/png",
                use_container_width=True
            )

            csv_buffer = io.StringIO()
            writer = csv.writer(csv_buffer)
            writer.writerow(["zone", "area_ha", "area_px", "land_score", "solidity", "centroid_x", "centroid_y"])
            for c in result["candidates"]:
                writer.writerow([
                    c["zone"], f"{c['area_ha']:.4f}", c["area_px"], c["land_score"], c["solidity"],
                    c["centroid_x"], c["centroid_y"],
                ])
            st.download_button(
                "Zones (CSV)",
                csv_buffer.getvalue(),
                "lost_water_zones.csv",
                "text/csv",
                use_container_width=True
            )

            # Include urbanization analysis in report
            report = {
                "source": source,
                "settings": {k: v for k, v in settings.items()},
                "before": {k: v for k, v in before_info.items() if k in ("method", "index_name", "threshold", "water_fraction")},
                "after": {k: v for k, v in after_info.items() if k in ("method", "index_name", "threshold", "water_fraction")},
                "stats": json_safe(stats),
                "urbanization_transitions": json_safe(transitions),
                "urban_context": json_safe({
                    k: v for k, v in urban_evidence.items()
                    if k != "osm" or not isinstance(v, dict)
                } | (
                    {"osm_summary": {
                        "count": urban_evidence["osm"]["count"],
                        "total_area_m2": urban_evidence["osm"]["total_area_m2"],
                        "ok": urban_evidence["osm"]["ok"],
                    }} if urban_evidence.get("osm") else {}
                )),
                "candidates": json_safe(result["candidates"]),
            }
            st.download_button(
                "Full Report (JSON)",
                json.dumps(report, indent=2),
                "aquawatch_report.json",
                "application/json",
                use_container_width=True
            )


def single_view(detector: WaterDetector, settings: dict[str, Any]) -> None:
    st.markdown("### 🖼️ Single Scene Analysis")
    st.caption("Analyze water extent in a single satellite image")

    with st.container(border=True):
        uploaded = st.file_uploader("Satellite Image", IMAGE_TYPES, key="single_file")
        if uploaded is not None:
            rgb = resize_longest_side(decode_image(uploaded.getvalue()))
        else:
            rgb = demo_scene("after.png")
            st.caption("Showing the bundled demo scene; upload an image to analyse your own.")

    processed = stretch_percentiles(rgb) if settings["harmonise"] else rgb
    mask, info = detector.mask_with_fallback(
        processed,
        method=settings["method"],
        threshold=settings["threshold"],
        min_area_px=settings["min_area"],
    )

    col_a, col_b = st.columns(2)
    with st.container(border=True):
        col_a.image(rgb, caption="Input Image", use_container_width=True)
    with st.container(border=True):
        col_b.image(mask_rgb(mask), caption="Detected Water", use_container_width=True)

    with st.container(border=True):
        st.metric("Water Area", f"{area_hectares(mask, settings['m2_per_px']):.1f} ha")
        st.caption(f"Method: {info['method']} · Water covers {mask.mean() / 255.0 * 100:.1f}% of the scene")

    st.download_button(
        "Water Mask (PNG)",
        png_bytes(mask),
        "water_mask.png",
        "image/png",
        use_container_width=True
    )


def about_view(detector: WaterDetector) -> None:
    st.markdown("### ℹ️ About AquaWatch AI")

    with st.container(border=True):
        st.markdown("""
        #### How the Analysis Works

        1. **Water Detection** - The U-Net segments water in each date. Without a trained
           checkpoint the app falls back to a water index (true NDWI when a NIR band is
           supplied, otherwise an RGB approximation). Masks are cleaned with
           morphological closing and small-blob removal.

        2. **Change Detection** - Water masks are compared pixel by pixel into
           *lost*, *gained* and *stable* layers, with areas converted to hectares through
           the pixel area you set.

        3. **Encroachment Screening** - Lost-water pixels whose surface in the later date
           looks land-like (excess-green and brightness) are grouped into parcels above
           the minimum size and outlined as *candidates*. Damp exposed lake bed scores
           low and is not listed, which keeps seasonal retreat out of the candidate list.

        4. **Urbanization Transition Analysis** - Lost-water areas are classified by their
           surface signature in the later image: **Built-up/Impervious** (permanent conversion),
           **Vegetation/Hyacinth** (ecological change), or **Seasonal Retreat** (climatic/hydrological).
        """)

    with st.container(border=True):
        st.markdown("""
        #### What This Does and Does Not Tell You

        * It reports **where water disappeared and what the surface looks like now**.
          Seasonal drawdown, drought, siltation and earth-filling all reduce water area;
          only expert review distinguishes them.
        * Candidate zones are a prioritisation aid, not proof of illegal occupation.
          Confirm with high-resolution imagery, field survey or revenue records.
        * The bundled checkpoint is trained on **synthetic scenes**, so it transfers
          imperfectly to real imagery. Retrain on labelled real chips
          (`train_unet.py` expects a dataset module with the same interface) before
          relying on it for decisions.
        * Areas are only as accurate as the pixel-area setting; a wrong ground sampling
          distance scales every hectare figure.
        * **Urbanization classification is a screening heuristic** based on RGB spectral
          signatures. It separates likely permanent conversion from seasonal dynamics but
          is not a substitute for cadastral verification.
        """)

    with st.container(border=True):
        st.markdown("""
        #### Real Imagery Sources

        Fetch cloud-free Sentinel-2 L2A crops (10 m bands B02/B03/B04/B08) from the
        Copernicus Data Space Browser or Google Earth Engine, then export PNG/GeoTIFF
        crops for the same footprint on two dates. Uploading a NIR crop alongside the
        RGB image enables true NDWI.
        """)

    st.caption(detector.description)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    # Hero header
    st.title("🛰️ AquaWatch AI")
    st.markdown(
        """
        <div style='margin-bottom: 1rem;'>
        <span style='font-size: 1.1rem; color: #57606a;'>
        AI + Satellite Imagery for Water Body Monitoring: Detection, Change Analysis &amp; Encroachment Screening
        </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    detector = get_detector(checkpoint_mtime())
    settings = sidebar(detector)

    tab_change, tab_single, tab_bengaluru, tab_about = st.tabs([
        "🔄 Change Analysis",
        "🖼️ Single Scene",
        "🏙️ Bengaluru Lakes",
        "ℹ️ About"
    ])

    with tab_change:
        change_view(detector, settings)

    with tab_single:
        single_view(detector, settings)

    with tab_bengaluru:
        bengaluru_module.render_bengaluru_module()

    with tab_about:
        about_view(detector)


if __name__ == "__main__":
    main()