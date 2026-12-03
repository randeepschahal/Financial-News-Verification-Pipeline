"""Re-verify already-extracted claims with the LLM verifier.

Reads the per-article JSON files the batch run wrote (outputs/<article_id>.json),
keeps the claim list and the SEC/XBRL results unchanged, and re-checks every
other factual claim with the LLM. All verifiers therefore judge the same claims.

Two evidence modes:
  --context passages   the same short passages NLI saw (default)
  --context documents  the full text of the top-ranked documents

Usage:
  python -m finverify.reverify --context passages
  python -m finverify.reverify --context documents --docs 3
Outputs (default outdir: outputs_llm_passages/ or outputs_llm_documents/):
  <article_id>.json, all_preds.csv   same format as the NLI run (works with evaluate.py)
  nli_vs_llm.csv                     side-by-side labels for every factual claim
"""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .batch import PRED_COLS
from .llm_verify import verify_text_llm
from .retrieval import EvidenceIndex


def load_documents(corpus_dir, cutoff, ticker):
    docs = {}
    for f in Path(corpus_dir).glob("*.jsonl"):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if cutoff and d.get("date") and d["date"] > cutoff:
                continue
            if ticker and not d["doc_id"].upper().startswith(ticker.upper() + "-"):
                continue
            docs[d["doc_id"]] = d
    return docs


def top_documents(index, docs, claim, n, max_words):
    """Rank documents by their best-matching passage, return the top n in full."""
    seen, out = set(), []
    for p in index.search(claim, k=40, pool=60):
        doc_id = p["passage_id"].rsplit("#", 1)[0]
        if doc_id in seen or doc_id not in docs:
            continue
        seen.add(doc_id)
        d = docs[doc_id]
        out.append({**d, "text": " ".join(d["text"].split()[:max_words])})
        if len(out) == n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--claims-dir", default="outputs", help="where the NLI batch run wrote its JSON")
    ap.add_argument("--context", choices=["passages", "documents"], default="passages")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--k", type=int, default=8, help="passages per claim (passages mode)")
    ap.add_argument("--docs", type=int, default=3, help="documents per claim (documents mode)")
    ap.add_argument("--max-words", type=int, default=12000, help="truncate very long documents")
    ap.add_argument("--workers", type=int, default=4, help="parallel LLM calls")
    a = ap.parse_args()
    outdir = Path(a.outdir or f"outputs_llm_{a.context}")
    outdir.mkdir(parents=True, exist_ok=True)

    preds, compare = [], []
    for r in csv.DictReader(open(a.manifest)):
        src = Path(a.claims_dir) / f"{r['article_id']}.json"
        if not src.exists():
            print(f"skip {r['article_id']}: no claims file in {a.claims_dir}")
            continue
        claims = json.loads(src.read_text())
        ticker = r.get("ticker") or None
        index = EvidenceIndex(a.corpus, cutoff=r["date"], ticker=ticker)
        docs = load_documents(a.corpus, r["date"], ticker) if a.context == "documents" else {}

        todo = [c for c in claims if c["type"] == "factual"
                and c["verification"].get("method") != "xbrl"]  # XBRL results are kept as-is
        print(f"{r['article_id']}: {len(todo)} claims to verify ({a.context})")

        def work(c):
            if a.context == "documents":
                items = top_documents(index, docs, c["claim"], a.docs, a.max_words)
            else:
                items = index.search(c["claim"], k=a.k)
            return c, verify_text_llm(c["claim"], items, r["date"], mode=a.context)

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for c, new in pool.map(work, todo):
                c["verification_nli"] = c["verification"]
                c["verification"] = new

        for c in claims:
            v = c["verification"]
            preds.append({"article_id": r["article_id"], "claim_id": c["claim_id"], "claim": c["claim"],
                          "source_sentence": c.get("source_sentence", ""), "type": c["type"],
                          "label": v.get("label"), "method": v.get("method"), "note": v.get("note")})
            if c["type"] == "factual":
                nli = c.get("verification_nli", v)
                compare.append({"article_id": r["article_id"], "claim_id": c["claim_id"], "claim": c["claim"],
                                "nli_label": nli.get("label"), "llm_label": v.get("label"),
                                "llm_raw_label": v.get("raw_label", v.get("label")),
                                "method": v.get("method"), "agree": nli.get("label") == v.get("label"),
                                "unconfirmed_parts": "; ".join(map(str, v.get("unconfirmed_parts", []))),
                                "llm_quote": v.get("quote", ""), "quote_found": v.get("quote_found", ""),
                                "llm_reason": v.get("reason", ""), "nli_note": nli.get("note", "")})
        (outdir / f"{r['article_id']}.json").write_text(json.dumps(claims, indent=2, default=str))

    with open(outdir / "all_preds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_COLS)
        w.writeheader()
        w.writerows(preds)
    with open(outdir / "nli_vs_llm.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(compare[0].keys()) if compare else ["article_id"])
        w.writeheader()
        w.writerows(compare)

    llm_rows = [c for c in compare if c["method"].startswith("llm")]
    xt = Counter((c["nli_label"], c["llm_label"]) for c in llm_rows)
    labels = ["supported", "contradicted", "insufficient_evidence"]
    print(f"\nNLI (rows) vs LLM-{a.context} (columns), text-verified claims only:")
    print(f"{'':<24}" + "".join(f"{l[:12]:>14}" for l in labels))
    for n in labels:
        print(f"{n:<24}" + "".join(f"{xt[(n, l)]:>14}" for l in labels))
    down = sum(1 for c in llm_rows if c["llm_raw_label"] == "supported" and c["llm_label"] != "supported")
    bad = sum(1 for c in llm_rows if c["llm_label"] != "insufficient_evidence" and c["quote_found"] is False)
    print(f"\nDowngraded from supported (unconfirmed parts): {down}")
    print(f"Verdicts whose quote was not found in the evidence: {bad}")
    print(f"Wrote {outdir}/all_preds.csv and {outdir}/nli_vs_llm.csv")


if __name__ == "__main__":
    main()
