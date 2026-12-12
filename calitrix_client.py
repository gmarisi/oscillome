"""Stdlib HTTP client for submitting Oscillome handoff bundles to Calitrix."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_CALITRIX_URL = "http://127.0.0.1:8765"


class CalitrixClientError(RuntimeError):
    """Raised when the Calitrix API is unreachable or returns an error."""


def _request_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body).get("error", body)
        except json.JSONDecodeError:
            detail = body
        raise CalitrixClientError(f"Calitrix API HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise CalitrixClientError(
            f"Could not reach Calitrix API at {url}: {exc.reason}"
        ) from exc


def check_health(base_url: str = DEFAULT_CALITRIX_URL, timeout: float = 2.0) -> dict[str, Any]:
    return _request_json(f"{base_url.rstrip('/')}/health", timeout=timeout)


def submit_fit_job(
    handoff_dir: Path | str,
    *,
    base_url: str = DEFAULT_CALITRIX_URL,
    model: str = "ca1_pyramidal",
    nmda_profile: str = "reference",
    ca1_pool_model: str = "single",
    gate_model: str = "native",
    allow_censored_reference: bool = False,
    workers: int = 4,
    bank: Path | str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "handoff_dir": str(Path(handoff_dir).resolve()),
        "model": model,
        "nmda_profile": nmda_profile,
        "ca1_pool_model": ca1_pool_model,
        "gate_model": gate_model,
        "allow_censored_reference": bool(allow_censored_reference),
        "workers": int(workers),
    }
    if bank is not None:
        payload["bank"] = str(Path(bank).resolve())
    return _request_json(
        f"{base_url.rstrip('/')}/jobs/fit", method="POST", payload=payload, timeout=15.0
    )


def get_fit_job(
    job_id: str, *, base_url: str = DEFAULT_CALITRIX_URL, timeout: float = 10.0
) -> dict[str, Any]:
    return _request_json(f"{base_url.rstrip('/')}/jobs/{job_id}", timeout=timeout)
