"""Hospital Authority (HA) Accident & Emergency Waiting Time Ingestor.

Supports HA's updated v2 JSON schema (aedwtdata2-en.json) with split Triage III (Urgent)
and Triage IV/V (Semi-urgent & Non-urgent) p50/p95 waiting times, plus automatic fallback
to legacy v1 JSON schema (aedwtdata-en.json, single topWait bucket).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import httpx
import pandas as pd

from hk_ae_surge.config import HKT, TopologyConfig
from hk_ae_surge.ingest.http_client import fetch_json_with_retry

_RESUS_TOKENS = {"n/a", "na", "not applicable", "*", "-", "--", ""}


def parse_wait_string_to_hours(raw_value: Any) -> tuple[float | None, bool]:
    """Parse HA A&E wait-time text or numeric value into (hours, resuscitation_flag).

    Handles:
    - v2 minutes / hour expressions: "45", "45 minutes", "1.5 hours", "Around 2 hours",
      "Over 4 hours", "Less than 1 hour", "< 1 hour", "> 8 hours"
    - Resuscitation / unavailable markers: "Not applicable", "N/A", "*" -> (None, True)
    """
    if raw_value is None:
        return None, False

    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
        # v2 specification reports minutes for numeric values > 15; smaller floats may be hours
        hours = val / 60.0 if val > 15.0 else val
        return round(max(0.25, hours), 2), False

    text = str(raw_value).strip()
    lower = text.lower()

    if lower in _RESUS_TOKENS or "resuscitation" in lower or "not applicable" in lower:
        return None, True

    # Pure numeric string -> treat as minutes when >= 15, else hours
    if re.fullmatch(r"\d+(\.\d+)?", lower):
        num = float(lower)
        hours = num / 60.0 if num >= 15.0 else num
        return round(max(0.25, hours), 2), False

    # Match "< X hours" / "less than X hour(s)"
    lt_match = re.search(r"(?:less\s+than|<)\s*(\d+(?:\.\d+)?)\s*(hour|hr|minute|min)", lower)
    if lt_match:
        qty = float(lt_match.group(1))
        unit = lt_match.group(2)
        base_hours = qty / 60.0 if unit.startswith("min") else qty
        return round(max(0.25, base_hours * 0.65), 2), False

    # Match "> X hours" / "over X hour(s)"
    gt_match = re.search(r"(?:over|>|more\s+than)\s*(\d+(?:\.\d+)?)\s*(hour|hr|minute|min)", lower)
    if gt_match:
        qty = float(gt_match.group(1))
        unit = gt_match.group(2)
        base_hours = qty / 60.0 if unit.startswith("min") else qty
        return round(base_hours + 0.5, 2), False

    # Match "X hours Y minutes"
    hm_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:hour|hr)s?\s*(\d+(?:\.\d+)?)\s*(?:minute|min)", lower)
    if hm_match:
        hours = float(hm_match.group(1)) + float(hm_match.group(2)) / 60.0
        return round(max(0.25, hours), 2), False

    # Match general "around X hours" or "X minutes"
    gen_match = re.search(r"(\d+(?:\.\d+)?)\s*(hour|hr|minute|min)", lower)
    if gen_match:
        qty = float(gen_match.group(1))
        unit = gen_match.group(2)
        hours = qty / 60.0 if unit.startswith("min") else qty
        return round(max(0.25, hours), 2), False

    return None, False


def parse_ha_update_time(raw_ts: str | None, fallback_ts: datetime | None = None) -> datetime:
    """Parse Hospital Authority updateTime strings (e.g. '30/12/2026 09:15am') into HKT."""
    if raw_ts:
        cleaned = str(raw_ts).strip()
        formats = (
            "%d/%m/%Y %I:%M%p",
            "%d/%m/%Y %H:%M",
            "%d/%m/%Y %H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S",
        )
        for fmt in formats:
            try:
                dt = datetime.strptime(cleaned, fmt)
                return dt.replace(tzinfo=HKT) if dt.tzinfo is None else dt.astimezone(HKT)
            except ValueError:
                continue
        try:
            dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
            return dt.replace(tzinfo=HKT) if dt.tzinfo is None else dt.astimezone(HKT)
        except ValueError:
            pass
    return (fallback_ts or datetime.now(HKT)).astimezone(HKT)


def parse_ha_ae_payload(
    payload: dict[str, Any],
    topology: TopologyConfig,
    schema_version: str = "v2",
    ingested_at: datetime | None = None,
) -> pd.DataFrame:
    """Normalize HA A&E JSON payload (v2 or legacy v1) into canonical Bronze dataframe."""
    now_hkt = (ingested_at or datetime.now(HKT)).astimezone(HKT)
    alias_map = topology.alias_to_code()
    hosp_map = topology.hospital_by_code()

    update_ts = parse_ha_update_time(payload.get("updateTime"), fallback_ts=now_hkt)
    wait_list = payload.get("waitTime") or payload.get("data") or []

    rows: list[dict[str, Any]] = []
    for item in wait_list:
        raw_name = str(item.get("hospName") or item.get("hospital") or "").strip()
        norm_key = raw_name.lower()
        hospital_code = alias_map.get(norm_key)
        if not hospital_code:
            # Soft substring fallback for minor HA punctuation differences
            for alias_k, code in alias_map.items():
                if alias_k in norm_key or norm_key in alias_k:
                    hospital_code = code
                    break
        if not hospital_code:
            continue

        hosp = hosp_map[hospital_code]
        has_v2_keys = any(k in item for k in ("t45p95", "t45p50", "t3p95", "t3p50"))

        if has_v2_keys:
            t3p50_h, r1 = parse_wait_string_to_hours(item.get("t3p50"))
            t3p95_h, r2 = parse_wait_string_to_hours(item.get("t3p95"))
            t45p50_h, r3 = parse_wait_string_to_hours(item.get("t45p50"))
            t45p95_h, r4 = parse_wait_string_to_hours(item.get("t45p95"))
            resus_flag = bool(r1 or r2 or r3 or r4)
            raw_top_wait = str(item.get("t45p95") or "")
            detected_schema = "v2"
        else:
            top_wait_h, resus_flag = parse_wait_string_to_hours(item.get("topWait"))
            t45p95_h = top_wait_h
            t45p50_h = round(top_wait_h * 0.58, 2) if top_wait_h is not None else None
            t3p95_h = round(max(0.25, top_wait_h * 0.34), 2) if top_wait_h is not None else None
            t3p50_h = round(max(0.20, top_wait_h * 0.18), 2) if top_wait_h is not None else None
            raw_top_wait = str(item.get("topWait") or "")
            detected_schema = "v1_legacy" if schema_version != "v1_legacy" else schema_version

        rows.append(
            {
                "snapshot_ts_hkt": update_ts.isoformat(),
                "ingested_at_hkt": now_hkt.isoformat(),
                "hospital_code": hospital_code,
                "hospital_name": hosp.hospital_name,
                "cluster_code": hosp.cluster_code,
                "t3p50_hours": t3p50_h,
                "t3p95_hours": t3p95_h,
                "t45p50_hours": t45p50_h,
                "t45p95_hours": t45p95_h,
                "raw_wait_label": raw_top_wait,
                "resuscitation_flag": resus_flag,
                "schema_version": detected_schema,
                "data_source": "live",
            }
        )

    return pd.DataFrame(rows)


def fetch_ha_ae_waiting(
    client: httpx.Client,
    topology: TopologyConfig,
    ingested_at: datetime | None = None,
) -> pd.DataFrame:
    """Fetch live HA A&E waiting times (v2 primary with automatic v1 fallback)."""
    try:
        payload = fetch_json_with_retry(client, topology.api_endpoints.ha_ae_v2_json)
        df = parse_ha_ae_payload(payload, topology, schema_version="v2", ingested_at=ingested_at)
        if not df.empty:
            return df
    except Exception:
        pass

    payload_v1 = fetch_json_with_retry(client, topology.api_endpoints.ha_ae_v1_json)
    return parse_ha_ae_payload(
        payload_v1, topology, schema_version="v1_legacy", ingested_at=ingested_at
    )
