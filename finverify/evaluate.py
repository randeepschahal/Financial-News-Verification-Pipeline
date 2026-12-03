"""Compare system output against human annotations.

Gold CSV columns: article_id, claim_id, gold_type, gold_label (extra columns are ignored)
  gold_type  in {factual, opinion, speculative}
  gold_label in {supported, contradicted, insufficient_evidence, not_applicable}
Pred CSV: all_preds.csv from a batch or reverify run.

Usage:
  python -m finverify.evaluate --gold data/gold.csv --pred outputs/all_preds.csv
  python -m finverify.evaluate --gold data/gold.csv --pred outputs_llm_passages/all_preds.csv --errors errors_llm.csv
"""
import argparse

import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, f1_score

VERIF = ["supported", "contradicted", "insufficient_evidence"]
TYPES = ["factual", "opinion", "speculative"]


def load(gold_path, pred_path):
    gold = pd.read_csv(gold_path)[["article_id", "claim_id", "gold_type", "gold_label"]]
    pred = pd.read_csv(pred_path)
    df = gold.merge(pred, on=["article_id", "claim_id"])
    for c in ["gold_type", "gold_label", "type", "label"]:
        df[c] = df[c].astype(str).str.strip()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--errors", default=None, help="write every disagreement to this CSV")
    a = ap.parse_args()
    df = load(a.gold, a.pred)
    methods = sorted(df["method"].dropna().unique())
    print(f"{len(df)} matched claims  (pred file: {a.pred}; methods: {', '.join(methods)})\n")

    print("=== 1. Claim type ===")
    print(classification_report(df.gold_type, df.type, labels=TYPES, zero_division=0, digits=3))

    fact = df[df.gold_type == "factual"]
    typed_away = fact[fact.label == "not_applicable"]
    print("=== 2. Verification, end to end (all claims the annotator called factual) ===")
    print(f"{len(fact)} gold-factual claims; {len(typed_away)} of them the system typed as opinion/"
          f"speculative and never verified (counted as errors below).")
    print(classification_report(fact.gold_label, fact.label, labels=VERIF, zero_division=0, digits=3))
    print(f"macro F1 over the 3 verification labels: {f1_score(fact.gold_label, fact.label, labels=VERIF, average='macro', zero_division=0):.3f}")
    print(f"accuracy: {(fact.gold_label == fact.label).mean():.3f}\n")

    print("Confusion matrix (rows = gold, columns = system):")
    print(pd.crosstab(fact.gold_label, fact.label, margins=True), "\n")

    both = fact[fact.label != "not_applicable"]
    print("=== 3. Verification only (gold-factual claims the system also typed factual) ===")
    print(f"{len(both)} claims. This isolates the verifier from claim-type errors.")
    print(classification_report(both.gold_label, both.label, labels=VERIF, zero_division=0, digits=3))
    print(f"macro F1: {f1_score(both.gold_label, both.label, labels=VERIF, average='macro', zero_division=0):.3f}")

    print("\nBy verification method (the SEC/XBRL checker vs text verification):")
    for m, g in both.groupby("method"):
        print(f"  {m:<14} n={len(g):<4} accuracy={(g.gold_label == g.label).mean():.3f}")

    if a.errors:
        err = df[(df.gold_type != df.type) | ((df.gold_type == "factual") & (df.gold_label != df.label))]
        cols = ["article_id", "claim_id", "claim", "gold_type", "type", "gold_label", "label", "method", "note"]
        err[[c for c in cols if c in err.columns]].to_csv(a.errors, index=False)
        print(f"\nWrote {len(err)} disagreements to {a.errors}")


def agreement(path_a: str, path_b: str, col: str = "gold_type"):
    """Inter-annotator agreement (Cohen's kappa) between two annotators' CSVs."""
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)
    m = a.merge(b, on=["article_id", "claim_id"], suffixes=("_a", "_b"))
    m = m.dropna(subset=[f"{col}_a", f"{col}_b"])  # only rows both annotators labeled
    print(f"{len(m)} claims labeled by both; raw agreement {(m[f'{col}_a'] == m[f'{col}_b']).mean():.2f}")
    return cohen_kappa_score(m[f"{col}_a"].str.strip(), m[f"{col}_b"].str.strip())


if __name__ == "__main__":
    main()
