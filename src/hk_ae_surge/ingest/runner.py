"""Orchestrator for live DATA.GOV.HK polling and partitioned Parquet storage."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from hk_ae_surge.config import HKT, ProjectPaths, TopologyConfig
from hk_ae_surge.ingest.chp_flu import fetch_chp_flu_express
from hk_ae_surge.ingest.epd_aqhi import fetch_epd_aqhi
from hk_ae_surge.ingest.ha_ae import fetch_ha_ae_waiting
from hk_ae_surge.ingest.hko_weather import fetch_hko_weather
from hk_ae_surge.ingest.http_client import build_http_client


def _append_partitioned_parquet(
    df: pd.DataFrame,
    base_dir: Path,
    table_name: str,
    partition_dt: str,
    dedup_cols: list[str],
) -> Path:
    part_dir = base_dir / f"dt={partition_dt}"
    part_dir.mkdir(parents=True, exist_ok=True)
    target = part_dir / f"{table_name}.parquet"

    if target.exists():
        existing = pd.read_parquet(target)
        combined = pd.concat([existing, df], ignore_index=True)
        valid_dedup = [c for c in dedup_cols if c in combined.columns]
        if valid_dedup:
            combined = combined.drop_duplicates(subset=valid_dedup, keep="last")
        combined.to_parquet(target, index=False)
    else:
        df.to_parquet(target, index=False)
    return target


def run_live_ingestion(
    topology: TopologyConfig,
    paths: ProjectPaths,
    source: str = "all",
    client: httpx.Client | None = None,
    ingested_at: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Poll requested HK open-data feeds and persist daily partitioned Parquet snapshots."""
    paths.ensure_dirs()
    now_hkt = (ingested_at or datetime.now(HKT)).astimezone(HKT)
    partition_dt = now_hkt.strftime("%Y-%m-%d")
    sources = ["ha", "hko", "aqhi", "chp"] if source == "all" else [source]

    owns_client = client is None
    http = client or build_http_client()
    results: dict[str, dict[str, Any]] = {}

    try:
        if "ha" in sources:
            try:
                df = fetch_ha_ae_waiting(http, topology, ingested_at=now_hkt)
                out = _append_partitioned_parquet(
                    df, paths.data_raw_dir, "ae_waiting", partition_dt,
                    ["snapshot_ts_hkt", "hospital_code"],
                )
                results["ha"] = {"status": "ok", "rows": len(df), "path": str(out)}
            except Exception as exc:
                results["ha"] = {"status": "error", "rows": 0, "error": str(exc)}

        if "hko" in sources:
            try:
                df = fetch_hko_weather(http, topology, ingested_at=now_hkt)
                out = _append_partitioned_parquet(
                    df, paths.data_raw_dir, "hko_weather", partition_dt,
                    ["snapshot_ts_hkt", "hospital_code"],
                )
                results["hko"] = {"status": "ok", "rows": len(df), "path": str(out)}
            except Exception as exc:
                results["hko"] = {"status": "error", "rows": 0, "error": str(exc)}

        if "aqhi" in sources:
            try:
                df = fetch_epd_aqhi(http, topology, ingested_at=now_hkt)
                out = _append_partitioned_parquet(
                    df, paths.data_raw_dir, "epd_aqhi", partition_dt,
                    ["snapshot_ts_hkt", "aqhi_station"],
                )
                results["aqhi"] = {"status": "ok", "rows": len(df), "path": str(out)}
            except Exception as exc:
                results["aqhi"] = {"status": "error", "rows": 0, "error": str(exc)}

        if "chp" in sources:
            try:
                df = fetch_chp_flu_express(http, topology, ingested_at=now_hkt)
                out = _append_partitioned_parquet(
                    df, paths.data_raw_dir, "chp_flu", partition_dt,
                    ["week_end_date"],
                )
                results["chp"] = {"status": "ok", "rows": len(df), "path": str(out)}
            except Exception as exc:
                results["chp"] = {"status": "error", "rows": 0, "error": str(exc)}
    finally:
        if owns_client:
            http.close()

    return results
