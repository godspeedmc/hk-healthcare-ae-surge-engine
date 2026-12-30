"""EPD Air Quality Health Index (AQHI) Ingestor.

Primary source: DATA.GOV.HK City Dashboard JSON (aqhi-individual?format=json).
Automatic fallback: EPD individual station RSS XML (aqhi_ind_rss_Eng.xml).
Handles all 18 EPD monitoring stations (15 general + 3 roadside) and '10+' -> 11 scaling.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any

import httpx
import pandas as pd

from hk_ae_surge.config import HKT, TopologyConfig
from hk_ae_surge.ingest.http_client import fetch_json_with_retry, fetch_with_retry

_ROADSIDE_STATIONS = {"causeway bay", "central", "mong kok"}


def parse_aqhi_score(raw: Any) -> int:
    """Convert EPD AQHI token ('1'..'10', '10+') into numeric integer 1..11."""
    text = str(raw or "").strip()
    if "10+" in text or text == "11":
        return 11
    match = re.search(r"\b(10|[1-9])\b", text)
    if match:
        return int(match.group(1))
    return 3


def aqhi_health_risk_band(score: int) -> str:
    """Map numeric AQHI (1-11) to EPD official Health Risk Category."""
    if score <= 3:
        return "Low"
    if score <= 6:
        return "Moderate"
    if score == 7:
        return "High"
    if score <= 10:
        return "Very High"
    return "Serious"


def parse_aqhi_json(
    payload: list[dict[str, Any]] | dict[str, Any],
    ingested_at: datetime | None = None,
) -> pd.DataFrame:
    """Parse DATA.GOV.HK AQHI JSON payload into canonical station records."""
    now_hkt = (ingested_at or datetime.now(HKT)).astimezone(HKT)
    items = payload if isinstance(payload, list) else payload.get("data") or []

    rows: list[dict[str, Any]] = []
    for item in items:
        station = str(item.get("station") or item.get("station_name") or "").strip()
        if not station:
            continue
        score = parse_aqhi_score(item.get("aqhi"))
        pub_raw = item.get("publish_date") or item.get("DateTime")
        try:
            pub_dt = (
                datetime.fromisoformat(str(pub_raw).replace("Z", "+00:00")).astimezone(HKT)
                if pub_raw
                else now_hkt
            )
        except ValueError:
            pub_dt = now_hkt
        rows.append(
            {
                "snapshot_ts_hkt": pub_dt.isoformat(),
                "ingested_at_hkt": now_hkt.isoformat(),
                "aqhi_station": station,
                "station_type": "roadside" if station.lower() in _ROADSIDE_STATIONS else "general",
                "aqhi_value": score,
                "health_risk": str(item.get("health_risk") or aqhi_health_risk_band(score)),
                "data_source": "live",
            }
        )
    return pd.DataFrame(rows)


def parse_aqhi_rss_xml(xml_text: str, ingested_at: datetime | None = None) -> pd.DataFrame:
    """Parse fallback EPD AQHI RSS XML (aqhi_ind_rss_Eng.xml)."""
    now_hkt = (ingested_at or datetime.now(HKT)).astimezone(HKT)
    root = ET.fromstring(xml_text)
    rows: list[dict[str, Any]] = []

    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        # Typical EPD RSS title: "Kwun Tong : 6 : Moderate" or description with "AQHI: 7"
        parts = [p.strip() for p in title.split(":")]
        station = parts[0] if parts else ""
        if not station:
            continue
        score_token = parts[1] if len(parts) > 1 else desc
        score = parse_aqhi_score(score_token)
        risk = parts[2] if len(parts) > 2 else aqhi_health_risk_band(score)
        rows.append(
            {
                "snapshot_ts_hkt": now_hkt.isoformat(),
                "ingested_at_hkt": now_hkt.isoformat(),
                "aqhi_station": station,
                "station_type": "roadside" if station.lower() in _ROADSIDE_STATIONS else "general",
                "aqhi_value": score,
                "health_risk": risk,
                "data_source": "live",
            }
        )
    return pd.DataFrame(rows)


def fetch_epd_aqhi(
    client: httpx.Client,
    topology: TopologyConfig,
    ingested_at: datetime | None = None,
) -> pd.DataFrame:
    """Fetch live EPD AQHI across all 18 stations (JSON primary, RSS XML fallback)."""
    try:
        payload = fetch_json_with_retry(client, topology.api_endpoints.epd_aqhi_json)
        df = parse_aqhi_json(payload, ingested_at=ingested_at)
        if not df.empty:
            return df
    except Exception:
        pass

    rss_resp = fetch_with_retry(client, topology.api_endpoints.epd_aqhi_rss_xml)
    return parse_aqhi_rss_xml(rss_resp.text, ingested_at=ingested_at)
