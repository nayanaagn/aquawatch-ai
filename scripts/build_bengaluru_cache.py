"""Pre-compute OSM building data and rainfall history for every Bengaluru lake.

Run this once (and after any change to metadata.csv) so the Officer Dashboard
loads instantly instead of hammering Overpass live. Hits Overpass sequentially
with a small gap between requests to stay well under its rate limit.

Usage:
    python scripts/build_bengaluru_cache.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

import urban_context

META = ROOT / "data" / "bengaluru_lakes" / "metadata.csv"
OUT = ROOT / "data" / "bengaluru_lakes" / "live_cache.json"


def main() -> None:
    df = pd.read_csv(META)
    cache: dict[str, dict] = {}

    for _, row in df.iterrows():
        name = row["lake_name"]
        lat = float(row["lat"])
        lon = float(row["lon"])
        before_year = int(row["before_year"])
        after_year = int(row["after_year"])

        print(f"[OSM]      {name} ...", flush=True)
        osm = urban_context.fetch_osm_buildings(lat, lon, 800)
        print(f"           -> {osm['count']} buildings ({'ok' if osm['ok'] else osm['error']})")
        time.sleep(3)  # polite pause between Overpass queries

        print(f"[Rainfall] {name} ...", flush=True)
        rain = urban_context.compare_rainfall(
            lat, lon, date(before_year, 10, 1), date(after_year, 10, 1), 90
        )
        print(f"           -> ok={rain.get('ok')} verdict={rain.get('verdict')}")
        time.sleep(1)

        cache[name] = {
            "osm": osm,
            "rainfall": rain,
            "cached_at": date.today().isoformat(),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cache, indent=2))
    print(f"\nCached data for {len(cache)} lakes to {OUT}")


if __name__ == "__main__":
    main()
