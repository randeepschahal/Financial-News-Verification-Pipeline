"""Step 3b: verify text claims with an NLI model over retrieved passages.

Each passage is the premise, the claim is the hypothesis. The claim is
'supported' if some passage entails it confidently, 'contradicted' if some
passage confidently contradicts it, otherwise 'insufficient_evidence'.
"""
from functools import lru_cache

from . import config


@lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(config.NLI_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL).eval()
    labels = {i: l.lower() for i, l in mdl.config.id2label.items()}
    return tok, mdl, labels, torch


def nli_scores(premise: str, hypothesis: str) -> dict:
    tok, mdl, labels, torch = _model()
    enc = tok(premise, hypothesis, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(mdl(**enc).logits[0], dim=-1).tolist()
    return {labels[i]: p for i, p in enumerate(probs)}


def verify_text(claim: str, passages: list[dict]) -> dict:
    if not passages:
        return {"label": "insufficient_evidence", "method": "nli", "evidence": [],
                "note": "no passages retrieved"}
    scored = []
    for p in passages:
        s = nli_scores(p["text"], claim)
        scored.append({**p, "entail": s.get("entailment", 0), "contra": s.get("contradiction", 0)})
    best_e = max(scored, key=lambda p: p["entail"])
    best_c = max(scored, key=lambda p: p["contra"])
    t = config.NLI_THRESHOLD
    # A confident entailment wins even if another passage "contradicts":
    # the contradicting passage is usually about a different period or metric.
    if best_e["entail"] >= t:
        label, ev = "supported", best_e
    elif best_c["contra"] >= t:
        label, ev = "contradicted", best_c
    else:
        label, ev = "insufficient_evidence", best_e
    return {"label": label, "method": "nli",
            "evidence": [{k: ev.get(k) for k in ("passage_id", "source", "date", "url", "text", "entail", "contra")}],
            "note": f"max entail {best_e['entail']:.2f}, max contra {best_c['contra']:.2f}"}
