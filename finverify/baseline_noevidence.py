"""Baseline: the LLM judges each factual claim from its own knowledge, with NO evidence.

This answers the question a reviewer will ask first: does the evidence help, or is
a strong model simply good at this on its own? It reads the same claim files as
reverify.py, so every method is scored on exactly the same claims.

Caveat for the paper: the model was trained after these 2024 events and may
remember the figures, which would inflate this baseline. Report it that way:
a high score means "memorised", not "verified", because it cites no source.

Usage:
  python -m finverify.baseline_noevidence                     # all factual claims
  python -m finverify.baseline_noevidence --keep-xbrl          # keep SEC-checker results, LLM does the rest
  python -m finverify.baseline_noevidence --claims-dir outputs_synth --outdir outputs_synth_noevidence
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config
from .batch import PRED_COLS
from .claims import _call_llm

PROMPT = """You are checking one claim from a financial news article. You have NO documents:
answer from your own knowledge only.

Article published: {published}
CLAIM: {claim}

Choose exactly one label:
- "supported": you are confident every part of the claim is true as of the publication date.
- "contradicted": you are confident some part of the claim is false (a wrong figure, period,
  direction of change, date, or company).
- "insufficient_evidence": you do not know, or are not confident either way.

Return ONLY a JSON object:
{{"label": "supported|contradicted|insufficient_evidence", "reason": "<one sentence>"}}"""

LABELS = {"supported", "contradicted", "insufficient_evidence"}
PROMPT_VERSION = hashlib.sha1(PROMPT.encode()).hexdigest()[:8]


def judge(claim: str, published: str) -> dict:
    key = json.dumps([config.LLM_MODEL, PROMPT_VERSION, claim, published])
    d = config.CACHE_DIR / "llm_noevidence"
    d.mkdir(parents=True, exist_ok=True)
    cache = d / (hashlib.sha1(key.encode()).hexdigest() + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    raw = _call_llm(PROMPT.format(claim=claim, published=published))
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        ans = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        ans = {}
    label = ans.get("label") if ans.get("label") in LABELS else "insufficient_evidence"
    result = {"label": label, "method": "llm_noevidence", "evidence": [],
              "reason": ans.get("reason", ""), "note": ans.get("reason", "unparseable LLM output")}
    cache.write_text(json.dumps(result))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--claims-dir", default="outputs")
    ap.add_argument("--outdir", default="outputs_llm_noevidence")
    ap.add_argument("--keep-xbrl", action="store_true",
                    help="keep the SEC/XBRL checker's results instead of asking the LLM")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    preds = []
    for r in csv.DictReader(open(a.manifest)):
        src = Path(a.claims_dir) / f"{r['article_id']}.json"
        if not src.exists():
            continue
        claims = json.loads(src.read_text())
        todo = [c for c in claims if c["type"] == "factual"
                and not (a.keep_xbrl and c["verification"].get("method") == "xbrl")]
        print(f"{r['article_id']}: {len(todo)} claims (no evidence)")
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for c, v in zip(todo, pool.map(lambda c: judge(c["claim"], r["date"]), todo)):
                c["verification"] = v
        for c in claims:
            v = c["verification"]
            preds.append({"article_id": r["article_id"], "claim_id": c["claim_id"], "claim": c["claim"],
                          "source_sentence": c.get("source_sentence", ""), "type": c["type"],
                          "label": v.get("label"), "method": v.get("method"), "note": v.get("note")})
        (outdir / f"{r['article_id']}.json").write_text(json.dumps(claims, indent=2, default=str))

    with open(outdir / "all_preds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_COLS)
        w.writeheader()
        w.writerows(preds)
    counts = Counter(p["label"] for p in preds if p["type"] == "factual")
    print(f"\nLabels on factual claims: {dict(counts)}")
    print(f"Wrote {outdir}/all_preds.csv")


if __name__ == "__main__":
    main()
