"""Unit tests for HA A&E v2/v1, HKO Weather, EPD AQHI JSON/RSS, and CHP Flu Express parsers."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import respx

from hk_ae_surge.config import load_topology
from hk_ae_surge.ingest.chp_flu import fetch_chp_flu_express, parse_chp_flu_csv
from hk_ae_surge.ingest.epd_aqhi import fetch_epd_aqhi, parse_aqhi_json, parse_aqhi_rss_xml
from hk_ae_surge.ingest.ha_ae import (
    fetch_ha_ae_waiting,
    parse_ha_ae_payload,
    parse_wait_string_to_hours,
)
from hk_ae_surge.ingest.hko_weather import fetch_hko_weather, parse_hko_payloads

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_wait_string_variants() -> None:
    assert parse_wait_string_to_hours("270") == (4.5, False)
    assert parse_wait_string_to_hours("Over 4 hours") == (4.5, False)
    assert parse_wait_string_to_hours("Less than 1 hour") == (0.65, False)
    assert parse_wait_string_to_hours("Not applicable") == (None, True)
    assert parse_wait_string_to_hours("N/A") == (None, True)


def test_parse_ha_v2_and_resuscitation_flag() -> None:
    topology = load_topology()
    payload = json.loads((FIXTURES / "ha_ae_v2.json").read_text(encoding="utf-8"))
    df = parse_ha_ae_payload(payload, topology)

    assert len(df) == 18
    assert set(df["hospital_code"]) == {h.hospital_code for h in topology.hospitals}
    uch = df[df["hospital_code"] == "UCH"].iloc[0]
    assert bool(uch["resuscitation_flag"]) is True
    assert uch["t45p95_hours"] is None or str(uch["t45p95_hours"]) == "nan"

    qeh = df[df["hospital_code"] == "QEH"].iloc[0]
    assert qeh["t45p95_hours"] == 6.5
    assert qeh["t3p95_hours"] == 1.83
    assert qeh["schema_version"] == "v2"


@respx.mock
def test_fetch_ha_v2_falls_back_to_v1_legacy() -> None:
    topology = load_topology()
    v1_payload = json.loads((FIXTURES / "ha_ae_v1_legacy.json").read_text(encoding="utf-8"))

    respx.get(topology.api_endpoints.ha_ae_v2_json).mock(return_value=httpx.Response(503))
    respx.get(topology.api_endpoints.ha_ae_v1_json).mock(
        return_value=httpx.Response(200, json=v1_payload)
    )

    with httpx.Client() as client:
        df = fetch_ha_ae_waiting(client, topology)

    assert len(df) == 4
    assert (df["schema_version"] == "v1_legacy").all()
    qeh = df[df["hospital_code"] == "QEH"].iloc[0]
    assert qeh["t45p95_hours"] == 6.5


@respx.mock
def test_fetch_hko_rhrread_and_cold_warning() -> None:
    topology = load_topology()
    rhr = json.loads((FIXTURES / "hko_rhrread.json").read_text(encoding="utf-8"))
    warn = json.loads((FIXTURES / "hko_warnsum_cold.json").read_text(encoding="utf-8"))

    respx.get(topology.api_endpoints.hko_rhrread_json).mock(return_value=httpx.Response(200, json=rhr))
    respx.get(topology.api_endpoints.hko_warnsum_json).mock(return_value=httpx.Response(200, json=warn))

    with httpx.Client() as client:
        df = fetch_hko_weather(client, topology)

    assert len(df) == 18
    assert (df["cold_weather_warning"] == 1).all()
    assert (df["very_hot_warning"] == 0).all()
    ndh = df[df["hospital_code"] == "NDH"].iloc[0]
    assert ndh["temp_c"] == 9.6


@respx.mock
def test_fetch_epd_aqhi_json_and_rss_fallback() -> None:
    topology = load_topology()
    aqhi_json = json.loads((FIXTURES / "epd_aqhi.json").read_text(encoding="utf-8"))
    df_json = parse_aqhi_json(aqhi_json)
    assert len(df_json) == 17
    assert int(df_json[df_json["aqhi_station"] == "Tuen Mun"].iloc[0]["aqhi_value"]) == 11
    assert df_json[df_json["aqhi_station"] == "Mong Kok"].iloc[0]["station_type"] == "roadside"

    rss_xml = (FIXTURES / "epd_aqhi_rss.xml").read_text(encoding="utf-8")
    respx.get(topology.api_endpoints.epd_aqhi_json).mock(return_value=httpx.Response(500))
    respx.get(topology.api_endpoints.epd_aqhi_rss_xml).mock(
        return_value=httpx.Response(200, text=rss_xml)
    )

    with httpx.Client() as client:
        df_rss = fetch_epd_aqhi(client, topology)

    assert len(df_rss) == 2
    assert int(df_rss[df_rss["aqhi_station"] == "Mong Kok"].iloc[0]["aqhi_value"]) == 11
    assert parse_aqhi_rss_xml(rss_xml).shape[0] == 2


@respx.mock
def test_fetch_chp_flu_express_csv() -> None:
    topology = load_topology()
    csv_text = (FIXTURES / "chp_flu_express.csv").read_text(encoding="utf-8")
    respx.get(topology.api_endpoints.chp_flu_express_csv).mock(
        return_value=httpx.Response(200, text=csv_text)
    )

    with httpx.Client() as client:
        df = fetch_chp_flu_express(client, topology)

    assert len(df) == 3
    latest = df.iloc[-1]
    assert latest["flu_positivity_pct"] == 18.4
    assert latest["flu_activity_tier"] == "High / Peak Season"
    assert parse_chp_flu_csv(csv_text).shape[0] == 3
    assert parse_hko_payloads(
        json.loads((FIXTURES / "hko_rhrread.json").read_text(encoding="utf-8")),
        {},
        topology,
    )["cold_weather_warning"].sum() == 0
