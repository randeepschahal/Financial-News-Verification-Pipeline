"""NLI verification with source/date prepended to each passage, so claims
with time references ("earlier this year") can be judged."""
from . import nli_verify


def verify_text(claim: str, passages: list[dict]) -> dict:
    dated = [{**p, "text": f"{p.get('source', '')} ({p.get('date', 'undated')}): {p['text']}"}
             for p in passages]
    return nli_verify.verify_text(claim, dated)
