"""Hong Kong Observatory (HKO) Open Data Ingestor (rhrread + warnsum)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx
import pandas as pd

from hk_ae_surge.config import HKT, TopologyConfig
from hk_ae_surge.ingest.http_client import fetch_json_with_retry


def _parse_iso_hkt(raw: str | None, fallback: datetime) -> datetime:
    if not raw:
        return fallback
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return dt.replace(tzinfo=HKT) if dt.tzinfo is None else dt.astimezone(HKT)
    except ValueError:
        return fallback


def parse_hko_payloads(
    rhrread: dict[str, Any],
    warnsum: dict[str, Any],
    topology: TopologyConfig,
    ingested_at: datetime | None = None,
) -> pd.DataFrame:
    """Parse HKO rhrread regional weather and warnsum active warnings per hospital."""
    now_hkt = (ingested_at or datetime.now(HKT)).astimezone(HKT)
    obs_ts = _parse_iso_hkt(rhrread.get("updateTime"), fallback=now_hkt)

    temp_map: dict[str, float] = {}
    for entry in (rhrread.get("temperature") or {}).get("data") or []:
        place = str(entry.get("place") or "").strip()
        val = entry.get("value")
        if place and val is not None:
            temp_map[place.lower()] = float(val)

    # Citywide fallback temperature (Hong Kong Observatory headquarters or median)
    hko_hq_temp = temp_map.get("hong kong observatory")
    if hko_hq_temp is None and temp_map:
        hko_hq_temp = float(pd.Series(list(temp_map.values())).median())

    humidity_list = (rhrread.get("humidity") or {}).get("data") or []
    humidity_pct = float(humidity_list[0]["value"]) if humidity_list else 75.0

    rainfall_map: dict[str, float] = {}
    for entry in (rhrread.get("rainfall") or {}).get("data") or []:
        place = str(entry.get("place") or "").strip().lower()
        max_rain = entry.get("max")
        if place and max_rain is not None:
            rainfall_map[place] = float(max_rain)

    active_codes: set[str] = set()
    if isinstance(warnsum, dict):
        for key, item in warnsum.items():
            if isinstance(item, dict):
                code = str(item.get("code") or key).upper()
                action = str(item.get("actionCode") or "ISSUE").upper()
                if action != "CANCEL":
                    active_codes.add(code)

    cold_warning = int("WCOLD" in active_codes or "WFROST" in active_codes)
    very_hot_warning = int("WHOT" in active_codes)
    rainstorm_warning = int(any(c.startswith("WRAIN") for c in active_codes))
    typhoon_warning = int(any(c.startswith("TC") or c == "WTCSGNL" for c in active_codes))
    warning_summary = ",".join(sorted(active_codes)) if active_codes else "NONE"

    rows: list[dict[str, Any]] = []
    for hosp in topology.hospitals:
        station_temp = temp_map.get(hosp.hko_station.lower(), hko_hq_temp)
        district_rain = rainfall_map.get(hosp.district.lower(), 0.0)
        rows.append(
            {
                "snapshot_ts_hkt": obs_ts.isoformat(),
                "ingested_at_hkt": now_hkt.isoformat(),
                "hospital_code": hosp.hospital_code,
                "hko_station": hosp.hko_station,
                "temp_c": round(float(station_temp), 2) if station_temp is not None else 20.0,
                "humidity_pct": round(humidity_pct, 1),
                "rainfall_mm": round(district_rain, 1),
                "cold_weather_warning": cold_warning,
                "very_hot_warning": very_hot_warning,
                "rainstorm_warning": rainstorm_warning,
                "typhoon_warning": typhoon_warning,
                "active_warnings": warning_summary,
                "data_source": "live",
            }
        )

    return pd.DataFrame(rows)


def fetch_hko_weather(
    client: httpx.Client,
    topology: TopologyConfig,
    ingested_at: datetime | None = None,
) -> pd.DataFrame:
    """Fetch live HKO rhrread and warnsum JSON payloads."""
    rhrread = fetch_json_with_retry(client, topology.api_endpoints.hko_rhrread_json)
    try:
        warnsum = fetch_json_with_retry(client, topology.api_endpoints.hko_warnsum_json)
    except Exception:
        warnsum = {}
    return parse_hko_payloads(rhrread, warnsum, topology, ingested_at=ingested_at)
