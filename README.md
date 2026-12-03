# Financial Information Verification

This project splits financial news articles into individual claims, classifies each as **factual**, **opinion** or **speculative**, and checks factual claims against the company's own SEC filings, labeling them **supported**, **contradicted** or **insufficient evidence**. Insufficient evidence is never treated as false.

Research project by Randeep and Lohith (Stevens Institute of Technology).

## How it works

1. **Claim extraction and classification** (`claims.py`). An LLM splits an article into atomic claims and labels each one. For financial figures it also records ticker, metric, fiscal period and value.
2. **Evidence retrieval** (`retrieval.py`, `edgar_corpus.py`). BM25 with optional dense re-ranking over SEC 8-K press releases, restricted to the article's company and to filings made on or before the article's publication date.
3. **Verification**
   - `numeric_verify.py`: figures checked against SEC XBRL financial data (10-Q/10-K), with rounding tolerance.
   - `nli_verify.py` / `nli_verify_dated.py`: DeBERTa NLI over retrieved passages, with source and date added to each passage.
   - `llm_verify.py`: an LLM judges the claim against dated passages or whole documents. It must quote its evidence (the code checks the quote exists), and "supported" requires every part of the claim to be confirmed.
4. **Output**: per-claim JSON and CSV with type, label, method, evidence and note.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="..."                  # or LLM_PROVIDER=openai + OPENAI_API_KEY + LLM_MODEL
export SEC_USER_AGENT="Your Name your_email@example.edu"
python -m pytest -q
```

## Workflow

```bash
# 1. Build the evidence corpus from EDGAR
python -m finverify.edgar_corpus --tickers AAPL MSFT NVDA AMZN GOOGL META --start 2023-10-01 --end 2024-09-30

# 2. Extract, classify and verify (NLI) every article in the manifest
python -m finverify.batch --manifest data/manifest.csv --corpus data/corpus

# 3. Re-verify the same claims with the LLM, and run the no-evidence baseline
python -m finverify.reverify --context passages            # or --context documents --docs 1
python -m finverify.baseline_noevidence

# 4. Score against human labels
python -m finverify.evaluate --gold data/gold.csv --pred outputs/all_preds.csv --errors errors_nli.csv
python -m finverify.evaluate --gold data/gold.csv --pred outputs_llm_passages/all_preds.csv --errors errors_llm.csv

# 5. Synthetic contradicted claims (true claims altered by rule), then verify and score
python -m finverify.synthetic_contradictions --gold data/gold.csv
python -m finverify.reverify --claims-dir outputs_synth --outdir outputs_synth_llm_passages
python -m finverify.baseline_noevidence --claims-dir outputs_synth --outdir outputs_synth_noevidence
python -m finverify.evaluate --gold data/synthetic/gold_synthetic.csv --pred outputs_synth_llm_passages/all_preds.csv
```

Single article: `python -m finverify.pipeline --article data/articles/example.txt --date 2024-08-05 --corpus data/example --ticker AAPL`.

## Data layout

| Path | Contents | In repo? |
|---|---|---|
| `data/manifest.csv` | article_id, file, date, ticker, outlet, url | yes |
| `data/articles/` | article body text, one `.txt` per article | no (copyrighted); only `example.txt` |
| `data/corpus/` | SEC filings as JSONL | no (rebuild with `edgar_corpus`) |
| `data/annotations/`, `data/gold.csv` | human labels | after adjudication |
| `outputs*/` | system predictions | no (regenerable) |

Annotation rules are in the shared *Financial Claim Annotation Guidelines* doc.

## Known limitations

- Q4 figures (usually reported only inside fiscal-year totals) and segment figures are not checked against XBRL; they fall back to text verification.
- The XBRL check compares values only, so it ignores direction words such as "rose" or "fell."
- The no-evidence LLM baseline may have memorized widely reported 2024 results; treat its scores as recall from memory, not verification.
