#!/usr/bin/env python3
"""
Client script for using the NSE Stock Prediction API.

Examples:
  export PREDICTION_API_URL="https://your-api-domain.com"
  export PREDICTION_API_KEY="your-api-key"

  python prediction_client.py --ticker TCS.NS
  python prediction_client.py --all
  python prediction_client.py --health
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_API_URL = "https://rohan72-nse-stock-direction-predictor.hf.space"


def request_json(api_url: str, path: str, api_key: str | None = None) -> dict[str, Any]:
    url = api_url.rstrip("/") + path
    headers = {"Accept": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    req = Request(url, headers=headers, method="GET")
    try:
        with urlopen(req, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not connect to API: {exc.reason}") from exc


def print_json(data: dict[str, Any]) -> None:
    print(json.dumps(data, indent=2, sort_keys=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="Use the NSE Stock Prediction API.")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("PREDICTION_API_URL", DEFAULT_API_URL),
        help=f"Base API URL. Defaults to PREDICTION_API_URL or {DEFAULT_API_URL}.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("PREDICTION_API_KEY"),
        help="API key. Defaults to PREDICTION_API_KEY.",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ticker", help="Predict one ticker, for example TCS.NS.")
    mode.add_argument("--all", action="store_true", help="Predict all supported tickers.")
    mode.add_argument("--health", action="store_true", help="Check API health.")
    mode.add_argument("--tickers", action="store_true", help="List supported tickers.")

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="For --all, bypass the API batch cache.",
    )
    args = parser.parse_args()

    try:
        if args.health:
            data = request_json(args.api_url, "/health")
        elif args.tickers:
            data = request_json(args.api_url, "/tickers")
        elif args.ticker:
            data = request_json(args.api_url, f"/predict/{args.ticker.strip().upper()}", args.api_key)
        else:
            path = "/predict-all?refresh=true" if args.refresh else "/predict-all"
            data = request_json(args.api_url, path, args.api_key)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print_json(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
