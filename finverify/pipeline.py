"""End-to-end: article -> claims -> evidence -> verification labels.

Usage:
  python -m finverify.pipeline --article data/articles/example.txt \
      --date 2024-08-02 --corpus data/corpus --out outputs/example
"""
import argparse
import csv
import json
from pathlib import Path

from .claims import extract_claims
from .edgar import company_facts
from .nli_verify_dated import verify_text
from .numeric_verify import verify_numeric
from .retrieval import EvidenceIndex


def run(article: str, published: str, corpus_dir: str | None, use_nli: bool = True,
        ticker: str | None = None) -> list[dict]:
    claims = extract_claims(article, published)
    index = EvidenceIndex(corpus_dir, cutoff=published, ticker=ticker) if corpus_dir else None
    facts_cache = {}

    for c in claims:
        if c["type"] != "factual":
            c["verification"] = {"label": "not_applicable", "method": None, "evidence": None,
                                 "note": f"{c['type']} claims are not fact-checked"}
            continue
        num = c.get("numeric")
        if num and num.get("ticker"):
            t = num["ticker"].upper()
            try:
                facts_cache.setdefault(t, company_facts(t))
                c["verification"] = verify_numeric(num, facts_cache[t], published)
                if c["verification"]["label"] != "insufficient_evidence":
                    continue  # numeric check was decisive
            except Exception as e:  # network / unknown ticker: fall back to text
                c["verification"] = {"label": "insufficient_evidence", "note": f"EDGAR error: {e}"}
        if index and use_nli:
            c["verification"] = verify_text(c["claim"], index.search(c["claim"]))
        elif "verification" not in c:
            c["verification"] = {"label": "insufficient_evidence", "method": None,
                                 "evidence": None, "note": "no evidence source configured"}
    return claims


def save(claims: list[dict], out_prefix: str):
    out = Path(out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(claims, indent=2, default=str))
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "claim", "type", "label", "method", "note"])
        for c in claims:
            v = c["verification"]
            w.writerow([c["claim_id"], c["claim"], c["type"], v.get("label"), v.get("method"), v.get("note")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--article", required=True, help="path to article .txt")
    ap.add_argument("--date", required=True, help="publication date YYYY-MM-DD")
    ap.add_argument("--corpus", default=None, help="folder of evidence .jsonl files")
    ap.add_argument("--out", default="outputs/result")
    ap.add_argument("--ticker", default=None, help="restrict evidence to this company")
    ap.add_argument("--no-nli", action="store_true", help="skip NLI (faster, numeric only)")
    a = ap.parse_args()
    claims = run(Path(a.article).read_text(), a.date, a.corpus, use_nli=not a.no_nli, ticker=a.ticker)
    save(claims, a.out)
    for c in claims:
        print(f"[{c['type']:<11}] {c['verification']['label']:<22} {c['claim'][:90]}")


if __name__ == "__main__":
    main()
