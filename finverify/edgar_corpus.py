"""Build an evidence corpus from SEC EDGAR filings.

For each ticker it downloads, within a date range:
  - 8-K exhibit 99.x documents (earnings press releases, announcements)
  - 10-Q / 10-K main documents (optional, large)
and appends them to a JSONL file in the corpus format used by retrieval.py.

Usage:
  python -m finverify.edgar_corpus --tickers AAPL MSFT NVDA \
      --start 2024-01-01 --end 2024-12-31 --out data/corpus/edgar.jsonl
  add --forms 8-K 10-Q 10-K to include periodic reports (much bigger corpus)

Note: uses the "recent" filings list from the submissions API, which covers
roughly the last 1,000 filings per company (years of history for most firms).
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from . import config
from .edgar import ticker_to_cik, _get_json

_HEADERS = {"User-Agent": config.SEC_USER_AGENT}
_last = [0.0]


def _get_text(url: str, cache_name: str) -> str:
    path = config.CACHE_DIR / "html" / cache_name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path.read_text(errors="ignore")
    wait = 0.15 - (time.time() - _last[0])  # stay under SEC's 10 req/s limit
    if wait > 0:
        time.sleep(wait)
    r = requests.get(url, headers=_HEADERS, timeout=60)
    _last[0] = time.time()
    r.raise_for_status()
    path.write_text(r.text)
    return r.text


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "ix:header", "head"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()  # hidden inline-XBRL metadata blocks
    text = soup.get_text(" ")
    return re.sub(r"\s+", " ", text).strip()


def list_filings(ticker: str, forms: set[str], start: str, end: str) -> list[dict]:
    cik = ticker_to_cik(ticker)
    sub = _get_json(f"https://data.sec.gov/submissions/CIK{cik}.json", f"submissions_{cik}.json")
    rec = sub["filings"]["recent"]
    out = []
    for i, form in enumerate(rec["form"]):
        date = rec["filingDate"][i]
        if form in forms and start <= date <= end:
            out.append({"ticker": ticker.upper(), "cik": str(int(cik)), "form": form, "date": date,
                        "accession": rec["accessionNumber"][i],
                        "primary": rec["primaryDocument"][i],
                        "items": rec.get("items", [""] * len(rec["form"]))[i]})
    return out


def exhibit_99_names(index_json: dict) -> list[str]:
    names = []
    for item in index_json.get("directory", {}).get("item", []):
        n = item["name"].lower()
        if n.endswith((".htm", ".html", ".txt")) and re.search(r"ex-?99|exhibit-?99|dex99", n):
            names.append(item["name"])
    return names


def documents_for(f: dict) -> list[tuple[str, str]]:
    """Return (doc_name, description) pairs to download for one filing."""
    if f["form"] == "8-K":
        acc = f["accession"].replace("-", "")
        idx = _get_json(f"https://www.sec.gov/Archives/edgar/data/{f['cik']}/{acc}/index.json",
                        f"index_{acc}.json")
        desc = "earnings release" if "2.02" in (f["items"] or "") else "8-K exhibit"
        names = exhibit_99_names(idx)
        if not names:
            # Some filers (e.g. NVIDIA: "q2fy25pr.htm") don't put "ex99" in exhibit
            # file names. Fall back to every HTML document except the 8-K cover page,
            # XBRL viewer pages (R1.htm ...) and index pages.
            names = [i["name"] for i in idx.get("directory", {}).get("item", [])
                     if i["name"].lower().endswith((".htm", ".html"))
                     and i["name"] != f["primary"]
                     and not re.fullmatch(r"r\d+\.htm", i["name"].lower())
                     and "index" not in i["name"].lower()
                     # skip other numbered exhibits: bylaws (ex3), indentures (ex4),
                     # legal opinions (ex5), underwriting (ex1), contracts (ex10) ...
                     and not re.search(r"(ex|exhibit|dex)-?_?\d", i["name"].lower())]
        return [(n, desc) for n in names]
    return [(f["primary"], f["form"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--forms", nargs="+", default=["8-K"])
    ap.add_argument("--out", default="data/corpus/edgar.jsonl")
    ap.add_argument("--max-words", type=int, default=60000,
                    help="truncate very long documents (10-Ks) to keep the index manageable")
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if out.exists():
        seen = {json.loads(l)["doc_id"] for l in out.read_text().splitlines() if l.strip()}

    added = 0
    with out.open("a") as fh:
        for t in a.tickers:
            filings = list_filings(t, set(a.forms), a.start, a.end)
            print(f"{t}: {len(filings)} filings")
            for f in filings:
                acc = f["accession"].replace("-", "")
                try:
                    docs = documents_for(f)
                except Exception as e:
                    print(f"  skip {f['form']} {f['date']}: {e}")
                    continue
                for name, desc in docs:
                    doc_id = f"{f['ticker']}-{f['form']}-{f['date']}-{acc}-{name}"
                    if doc_id in seen:
                        continue
                    url = f"https://www.sec.gov/Archives/edgar/data/{f['cik']}/{acc}/{name}"
                    try:
                        text = html_to_text(_get_text(url, f"{acc}_{name}"))
                    except Exception as e:
                        print(f"  skip {name}: {e}")
                        continue
                    words = text.split()
                    if len(words) < 30:
                        continue
                    fh.write(json.dumps({
                        "doc_id": doc_id, "source": f"{f['ticker']} {f['form']} {desc}",
                        "date": f["date"], "url": url,
                        "text": " ".join(words[:a.max_words]),
                    }) + "\n")
                    seen.add(doc_id)
                    added += 1
                    print(f"  + {f['form']} {f['date']} {name} ({len(words)} words)")
    print(f"Added {added} documents to {out}")


if __name__ == "__main__":
    main()
