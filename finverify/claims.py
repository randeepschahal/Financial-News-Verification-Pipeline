"""Step 1: extract claims from an article and classify each one.

Every claim gets a type (factual / opinion / speculative). Factual claims that
state a financial figure also get structured fields so they can be checked
against SEC XBRL data instead of going through text NLI.
"""
import json
import re

from . import config

CLAIM_TYPES = ("factual", "opinion", "speculative")

PROMPT = """You are annotating a financial news article for a fact-checking study.

Split the article into atomic claims (one checkable assertion each; rewrite
pronouns so each claim stands alone, e.g. "it" -> "Apple"). Skip boilerplate,
bylines, and pure quotes of no substance.

Classify each claim as exactly one of:
- "factual": presented as verifiable information about the past or present
- "opinion": subjective interpretation, judgement, or characterization
- "speculative": prediction, forecast, or claim about future events/outcomes

For factual claims that state a company financial figure, add a "numeric"
object; otherwise set "numeric" to null:
  "ticker": stock ticker,
  "metric": one of [revenue, net_income, operating_income, gross_profit,
            eps_diluted, eps_basic, total_assets, cash, operating_cash_flow]
            ("cash" means cash and cash equivalents ONLY; if the figure includes
            marketable securities, or the metric is anything not listed, or it
            is a segment figure such as AWS or Google Cloud, set "numeric" to null),
  "fiscal_year": integer fiscal year the figure refers to,
  "fiscal_period": one of [Q1, Q2, Q3, Q4, FY],
  "value_type": "level" (an amount) or "yoy_pct" (year-over-year % change),
  "value": number in base units (dollars, not millions; 15% -> 15.0)

Article published: {date}

ARTICLE:
{article}

Return ONLY a JSON list:
[{{"claim": "...", "type": "factual|opinion|speculative",
   "source_sentence": "...", "numeric": {{...}} or null}}]"""


def _call_llm(prompt: str) -> str:
    if config.LLM_PROVIDER == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        # Streaming avoids the SDK's timeout on long requests; the model's
        # thinking also counts against max_tokens, so leave plenty of room.
        with client.messages.stream(
            model=config.LLM_MODEL, max_tokens=32000,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "max_tokens":
            raise RuntimeError("LLM output was cut off at max_tokens; article may be too long")
        return "".join(b.text for b in msg.content if b.type == "text")
    if config.LLM_PROVIDER == "openai":
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=config.LLM_MODEL, temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
    raise ValueError(f"Unknown LLM_PROVIDER {config.LLM_PROVIDER}")


def _parse_json_list(text: str) -> list:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON list in LLM output:\n{text[:500]}")
    return json.loads(match.group(0))


def extract_claims(article: str, published: str) -> list[dict]:
    raw = _call_llm(PROMPT.format(article=article, date=published))
    claims = _parse_json_list(raw)
    cleaned = []
    for i, c in enumerate(claims):
        ctype = str(c.get("type", "")).lower().strip()
        if ctype not in CLAIM_TYPES:
            ctype = "opinion"  # conservative default; flag for review
        numeric = c.get("numeric") if ctype == "factual" else None
        cleaned.append({
            "claim_id": i,
            "claim": c.get("claim", "").strip(),
            "type": ctype,
            "source_sentence": c.get("source_sentence", ""),
            "numeric": numeric,
        })
    return cleaned
