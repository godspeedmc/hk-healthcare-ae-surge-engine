"""Resilient HTTP client helper for DATA.GOV.HK, HA, HKO, EPD, and CHP endpoints."""

from __future__ import annotations

import time
from typing import Any

import httpx

DEFAULT_HEADERS = {
    "User-Agent": "hk-healthcare-ae-surge-engine/0.1 (+https://github.com/godspeedmc/hk-healthcare-ae-surge-engine)",
    "Accept": "application/json, application/xml, text/csv, text/plain, */*",
}


def build_http_client(timeout_seconds: float = 20.0) -> httpx.Client:
    """Create a configured httpx.Client for HK government open data APIs."""
    return httpx.Client(
        timeout=httpx.Timeout(timeout_seconds, connect=10.0),
        headers=DEFAULT_HEADERS,
        follow_redirects=True,
    )


def fetch_with_retry(
    client: httpx.Client,
    url: str,
    max_attempts: int = 3,
    backoff_seconds: float = 1.0,
) -> httpx.Response:
    """Fetch a URL with bounded exponential backoff on transient failures."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.get(url)
            response.raise_for_status()
            return response
        except (httpx.HTTPError, httpx.TimeoutException) as exc:
            last_exc = exc
            if attempt < max_attempts:
                time.sleep(backoff_seconds * attempt)
    assert last_exc is not None
    raise last_exc


def fetch_json_with_retry(client: httpx.Client, url: str) -> Any:
    """Fetch and decode JSON from an endpoint with retry."""
    return fetch_with_retry(client, url).json()
