"""Run the pipeline over many articles and produce a labeling sheet.

Manifest CSV (data/manifest.csv) with columns:
  article_id, file, date, ticker, outlet, url
  e.g.  aapl_2024q3_reuters, data/articles/aapl_2024q3_reuters.txt, 2024-08-01, AAPL, Reuters, https://...

Outputs:
  outputs/<article_id>.json       full results with evidence, per article
  outputs/all_preds.csv           system predictions (input to evaluate.py)
  outputs/annotation_sheet.csv    same claims with empty gold columns to fill in

Usage:
  python -m finverify.batch --manifest data/manifest.csv --corpus data/corpus
Already-processed articles are skipped, so you can rerun after adding articles.
"""
import argparse
import csv
import json
from pathlib import Path

from .pipeline import run, save

PRED_COLS = ["article_id", "claim_id", "claim", "source_sentence", "type", "label", "method", "note"]
GOLD_COLS = ["gold_type", "gold_label", "annotator_notes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--no-nli", action="store_true")
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(a.manifest)))
    for r in rows:
        res_path = outdir / f"{r['article_id']}.json"
        if res_path.exists():
            print(f"skip {r['article_id']} (already done)")
            continue
        print(f"running {r['article_id']} ...")
        try:
            claims = run(Path(r["file"]).read_text(), r["date"], a.corpus, use_nli=not a.no_nli,
                         ticker=r.get("ticker") or None)
        except Exception as e:
            print(f"  FAILED: {e}")
            continue
        save(claims, str(outdir / r["article_id"]))

    # Combine every per-article result into one predictions file + labeling sheet
    preds = []
    for r in rows:
        p = outdir / f"{r['article_id']}.json"
        if not p.exists():
            continue
        for c in json.loads(p.read_text()):
            v = c["verification"]
            preds.append({"article_id": r["article_id"], "claim_id": c["claim_id"],
                          "claim": c["claim"], "source_sentence": c.get("source_sentence", ""),
                          "type": c["type"], "label": v.get("label"),
                          "method": v.get("method"), "note": v.get("note")})

    with open(outdir / "all_preds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_COLS)
        w.writeheader()
        w.writerows(preds)

    # Annotators see the claim but NOT the system's labels, to avoid anchoring bias.
    sheet = outdir / "annotation_sheet.csv"
    if sheet.exists():
        print(f"{sheet} exists; not overwriting (it may contain your labels)")
    else:
        with open(sheet, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["article_id", "claim_id", "claim", "source_sentence"] + GOLD_COLS)
            w.writeheader()
            for p in preds:
                w.writerow({k: p[k] for k in ("article_id", "claim_id", "claim", "source_sentence")})
    print(f"{len(preds)} claims from {len({p['article_id'] for p in preds})} articles -> {outdir}/all_preds.csv")


if __name__ == "__main__":
    main()
