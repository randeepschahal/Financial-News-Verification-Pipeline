"""LLM-based claim verification (alternative to NLI).

The LLM sees the claim plus evidence (short passages or whole documents, each
with source and date) and returns a label, the evidence item it relied on, an
exact quote, and a list of claim parts the evidence does NOT confirm.
Two safeguards are enforced in code, not left to the model:
  - a "supported" verdict with any unconfirmed part is downgraded to
    insufficient_evidence (the raw label is kept for analysis);
  - the quote is checked against the evidence text, so invented evidence
    is flagged.
"""
import hashlib
import json
import re

from . import config
from .claims import _call_llm

PROMPT = """You are verifying one claim from a financial news article against evidence documents.

Article published: {published}
CLAIM: {claim}

EVIDENCE ({kind} from company filings and press releases available on the publication date):
{evidence}

Step 1. Break the claim into its parts: every figure, time period, direction of
change ("rose", "reduced", "accelerated"), comparison ("beat estimates",
"fastest since"), cause ("driven by"), and qualifier ("first", "record",
"profitable", "new").

Step 2. For each part, decide whether the evidence confirms it. Allow normal
rounding ($80.5 billion for $80,539 million; 15% for 15.4%). You may do simple
arithmetic on figures in the evidence (e.g. a growth rate from two values).
Use only the evidence, never your own knowledge.

Step 3. Choose the label:
- "supported": EVERY part is confirmed by the evidence. If any part is not
  confirmed (for example an analyst estimate, a cause, or a qualifier the
  evidence does not state), the claim is NOT supported.
- "contradicted": the evidence about the SAME company, metric and period states
  something incompatible with the claim (a value that differs beyond rounding,
  the opposite direction of change, a different date or amount).
- "insufficient_evidence": anything else, including claims that are only partly
  confirmed and claims whose evidence concerns a different period or company.
  Absence of evidence is NOT a contradiction.
Evidence about an earlier announcement does not confirm that something is new
or recent at the article date unless the dates fit.

Return ONLY a JSON object:
{{"label": "supported|contradicted|insufficient_evidence",
  "evidence_item": <number of the item you relied on, or null>,
  "quote": "<one exact, contiguous excerpt copied from that item, under 40 words, or empty>",
  "unconfirmed_parts": ["<each part of the claim the evidence does not confirm>"],
  "reason": "<one sentence>"}}"""

LABELS = {"supported", "contradicted", "insufficient_evidence"}
PROMPT_VERSION = hashlib.sha1(PROMPT.encode()).hexdigest()[:8]

_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", " ": " ", "…": "..."})


def _norm(s: str) -> str:
    s = s.translate(_TRANS).lower()
    s = s.replace("fulfilment", "fulfillment")
    return re.sub(r"\s+", " ", s).strip()


def quote_in_text(quote: str, text: str) -> bool:
    """True if every fragment of the quote (split on '...') appears in the text."""
    t = _norm(text)
    frags = [f.strip(" .,;:\"'") for f in re.split(r"\.\.\.", _norm(quote))]
    frags = [f for f in frags if len(f.split()) >= 2]
    return bool(frags) and all(f in t for f in frags)


def _cache_path(claim, published, items, mode):
    key = json.dumps([config.LLM_MODEL, PROMPT_VERSION, mode, claim, published,
                      [i.get("passage_id") or i.get("doc_id") for i in items]])
    d = config.CACHE_DIR / "llm_verify"
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def verify_text_llm(claim: str, items: list[dict], published: str, mode: str = "passages") -> dict:
    """items: passages (from retrieval) or whole documents, each with source/date/text."""
    if not items:
        return {"label": "insufficient_evidence", "method": f"llm_{mode}", "evidence": [],
                "note": "no evidence retrieved"}

    cache = _cache_path(claim, published, items, mode)
    if cache.exists():
        return json.loads(cache.read_text())

    block = "\n\n".join(f"[{i}] {it.get('source', '')} ({it.get('date', 'undated')}):\n{it['text']}"
                        for i, it in enumerate(items, 1))
    kind = "whole documents" if mode == "documents" else "excerpts"
    raw = _call_llm(PROMPT.format(published=published, claim=claim, evidence=block, kind=kind))
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        ans = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        ans = {}

    raw_label = ans.get("label") if ans.get("label") in LABELS else "insufficient_evidence"
    unconfirmed = [p for p in (ans.get("unconfirmed_parts") or []) if str(p).strip()]
    label = raw_label
    if raw_label == "supported" and unconfirmed:
        label = "insufficient_evidence"   # enforce the all-parts rule in code

    idx = ans.get("evidence_item")
    ev = items[idx - 1] if isinstance(idx, int) and 1 <= idx <= len(items) else None
    quote = (ans.get("quote") or "").strip()
    quote_found = bool(ev and quote and quote_in_text(quote, ev["text"]))

    note = ans.get("reason", "unparseable LLM output")
    if label != raw_label:
        note += f" [DOWNGRADED from supported; unconfirmed: {'; '.join(map(str, unconfirmed))}]"
    if label != "insufficient_evidence" and not quote_found:
        note += " [QUOTE NOT FOUND IN EVIDENCE]"

    result = {
        "label": label, "raw_label": raw_label, "method": f"llm_{mode}",
        "evidence": [{k: ev.get(k) for k in ("passage_id", "doc_id", "source", "date", "url")}] if ev else [],
        "quote": quote, "quote_found": quote_found, "unconfirmed_parts": unconfirmed,
        "reason": ans.get("reason", ""), "note": note,
    }
    cache.write_text(json.dumps(result))
    return result
