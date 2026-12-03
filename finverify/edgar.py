"""Thin, cached client for SEC EDGAR's free XBRL "companyfacts" API.

Docs: https://www.sec.gov/edgar/sec-api-documentation
SEC asks for <= 10 requests/second and a User-Agent with contact info.
"""
import json
import time

import requests

from . import config

_HEADERS = {"User-Agent": config.SEC_USER_AGENT}
_last_call = [0.0]


def _get_json(url: str, cache_name: str) -> dict:
    path = config.CACHE_DIR / cache_name
    if path.exists():
        return json.loads(path.read_text())
    wait = 0.15 - (time.time() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    resp = requests.get(url, headers=_HEADERS, timeout=30)
    _last_call[0] = time.time()
    resp.raise_for_status()
    data = resp.json()
    path.write_text(json.dumps(data))
    return data


def ticker_to_cik(ticker: str) -> str:
    data = _get_json("https://www.sec.gov/files/company_tickers.json", "company_tickers.json")
    for row in data.values():
        if row["ticker"].upper() == ticker.upper():
            return f"{int(row['cik_str']):010d}"
    raise KeyError(f"Ticker {ticker} not found in SEC list")


def company_facts(ticker: str) -> dict:
    cik = ticker_to_cik(ticker)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    return _get_json(url, f"facts_{cik}.json")
