"""Build a test set of known-false claims by altering human-verified true claims.

Takes every claim YOU labeled supported and makes one small, rule-based change:
  number     a figure moved by 15-30% (or 4-8 points for a percentage)
  period     the year moved back by one ("Q1 2024" -> "Q1 2023")
  direction  the direction of change flipped ("rose" -> "fell", "beat" -> "missed")
Rules, not an LLM, so the set is reproducible and every change is visible.

It then runs the same checks the pipeline runs (SEC/XBRL for figures, then
search + NLI), so the output can be fed straight to reverify.py and
baseline_noevidence.py, and scored with evaluate.py.

Usage:
  python -m finverify.synthetic_contradictions --gold data/annotations/annotation_sheet_randeep.csv
Then:
  python -m finverify.reverify --claims-dir outputs_synth --outdir outputs_synth_llm_passages
  python -m finverify.baseline_noevidence --claims-dir outputs_synth --outdir outputs_synth_noevidence
  python -m finverify.evaluate --gold data/synthetic/gold_synthetic.csv --pred outputs_synth/all_preds.csv

Spot-check data/synthetic/gold_synthetic.csv before trusting results: a change
can occasionally land on a true value by coincidence. Delete any such row.
"""
import argparse
import copy
import csv
import json
import random
import re
from pathlib import Path

import pandas as pd

from .batch import PRED_COLS

UNIT = {"trillion": 1e12, "billion": 1e9, "million": 1e6, "cents": 0.01}
NUM = re.compile(r"(?P<dollar>\$)?(?P<num>\d+(?:\.\d+)?)(?P<unit>\s?(?:trillion|billion|million|cents|%|percent))?")
DIRECTION = [("rose", "fell"), ("increased", "decreased"), ("grew", "shrank"), ("jumped", "dropped"),
             ("accelerated", "slowed"), ("expanded", "contracted"), ("beat", "missed"),
             ("surpassed", "fell short of"), ("exceeded", "fell short of"), ("doubled", "halved"),
             ("up from", "down from"), ("more than", "less than"), ("higher than", "lower than")]


def _fmt(x: float, like: str) -> str:
    decimals = len(like.split(".")[1]) if "." in like else 0
    return f"{x:.{decimals}f}"


def perturb_number(claim, numeric, rng):
    cands = [m for m in NUM.finditer(claim)
             if (m.group("dollar") or m.group("unit")) and not re.fullmatch(r"(19|20)\d\d", m.group("num"))]
    if not cands:
        return None
    m = rng.choice(cands)
    old = float(m.group("num"))
    unit = (m.group("unit") or "").strip()
    if unit in ("%", "percent"):
        new = old + rng.choice([-1, 1]) * rng.uniform(4, 8)
        if new <= 0:
            new = old + rng.uniform(4, 8)
    else:
        new = old * rng.choice([rng.uniform(0.70, 0.85), rng.uniform(1.15, 1.30)])
    new_s = _fmt(new, m.group("num"))
    if new_s == m.group("num"):
        return None
    text = claim[:m.start("num")] + new_s + claim[m.end("num"):]
    num2 = copy.deepcopy(numeric)
    if num2 and num2.get("value") is not None:  # keep the structured value in step when it is this figure
        mult = 1.0 if unit in ("%", "percent") else UNIT.get(unit, 1.0)
        if abs(old * mult - float(num2["value"])) <= 0.015 * max(abs(float(num2["value"])), 1e-9):
            num2["value"] = float(new_s) * mult
    return text, num2, f"number {m.group('num')} -> {new_s}"


def perturb_period(claim, numeric, rng):
    years = list(re.finditer(r"\b(20\d\d)\b", claim))
    has_amount = any(m.group("dollar") or m.group("unit") for m in NUM.finditer(claim))
    if not years or not has_amount:  # a period change only contradicts a claim that states a figure
        return None
    m = rng.choice(years)
    old = int(m.group(1))
    text = claim[:m.start()] + str(old - 1) + claim[m.end():]
    num2 = copy.deepcopy(numeric)
    if num2 and num2.get("fiscal_year") == old:
        num2["fiscal_year"] = old - 1
    return text, num2, f"period {old} -> {old - 1}"


def perturb_direction(claim, numeric, rng):
    hits = [(a, b) for a, b in DIRECTION if re.search(rf"\b{re.escape(a)}\b", claim, re.I)]
    if not hits:
        return None
    a, b = rng.choice(hits)
    text = re.sub(rf"\b{re.escape(a)}\b", b, claim, count=1, flags=re.I)
    num2 = copy.deepcopy(numeric)  # extraction would not see the direction word in a level figure
    if num2 and num2.get("value_type") == "yoy_pct" and num2.get("value") is not None:
        num2["value"] = -float(num2["value"])
    return text, num2, f"direction '{a}' -> '{b}'"


def verify(c, published, ticker, index, facts_cache):
    """Same order as pipeline.run: SEC/XBRL for figures, then search + NLI."""
    from .edgar import company_facts
    from .nli_verify_dated import verify_text
    from .numeric_verify import verify_numeric
    num = c.get("numeric")
    if num and num.get("ticker"):
        t = num["ticker"].upper()
        try:
            facts_cache.setdefault(t, company_facts(t))
            v = verify_numeric(num, facts_cache[t], published)
            if v["label"] != "insufficient_evidence":
                return v
        except Exception as e:
            print(f"  EDGAR error for {t}: {e}")
    return verify_text(c["claim"], index.search(c["claim"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, help="your labeled sheet; claims labeled supported are altered")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--claims-dir", default="outputs")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--outdir", default="outputs_synth")
    ap.add_argument("--gold-out", default="data/synthetic/gold_synthetic.csv")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    gold = pd.read_csv(a.gold)
    gold["gold_label"] = gold["gold_label"].astype(str).str.strip()
    keep = set(zip(gold.loc[gold.gold_label == "supported", "article_id"],
                   gold.loc[gold.gold_label == "supported", "claim_id"]))
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    Path(a.gold_out).parent.mkdir(parents=True, exist_ok=True)

    from .retrieval import EvidenceIndex
    preds, gold_rows, facts_cache = [], [], {}
    for r in csv.DictReader(open(a.manifest)):
        src = Path(a.claims_dir) / f"{r['article_id']}.json"
        if not src.exists():
            continue
        made = []
        for c in json.loads(src.read_text()):
            if (r["article_id"], c["claim_id"]) not in keep:
                continue
            kinds = [perturb_number, perturb_period, perturb_direction]
            rng.shuffle(kinds)
            for fn in kinds:  # first change type that applies to this claim
                out = fn(c["claim"], c.get("numeric"), rng)
                if out:
                    text, num2, desc = out
                    made.append({"claim_id": 1000 + int(c["claim_id"]), "claim": text, "type": "factual",
                                 "source_sentence": c["claim"], "numeric": num2,
                                 "synthetic": {"orig_claim_id": c["claim_id"], "change": desc,
                                               "original_claim": c["claim"]}})
                    break
        if not made:
            continue
        print(f"{r['article_id']}: {len(made)} altered claims, verifying ...")
        index = EvidenceIndex(a.corpus, cutoff=r["date"], ticker=r.get("ticker") or None)
        for c in made:
            c["verification"] = verify(c, r["date"], r.get("ticker"), index, facts_cache)
            v = c["verification"]
            preds.append({"article_id": r["article_id"], "claim_id": c["claim_id"], "claim": c["claim"],
                          "source_sentence": c["source_sentence"], "type": "factual",
                          "label": v.get("label"), "method": v.get("method"), "note": v.get("note")})
            gold_rows.append({"article_id": r["article_id"], "claim_id": c["claim_id"],
                              "gold_type": "factual", "gold_label": "contradicted",
                              "change": c["synthetic"]["change"],
                              "original_claim": c["synthetic"]["original_claim"], "altered_claim": c["claim"]})
        (outdir / f"{r['article_id']}.json").write_text(json.dumps(made, indent=2, default=str))

    with open(outdir / "all_preds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_COLS)
        w.writeheader()
        w.writerows(preds)
    pd.DataFrame(gold_rows).to_csv(a.gold_out, index=False)
    kinds = pd.Series([g["change"].split()[0] for g in gold_rows]).value_counts().to_dict()
    print(f"\n{len(gold_rows)} altered claims {kinds}")
    print(f"Gold file (spot-check it): {a.gold_out}")
    print(f"NLI results: {outdir}/all_preds.csv")


if __name__ == "__main__":
    main()
