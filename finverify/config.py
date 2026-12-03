"""Central settings. Override any of these with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(os.getenv("FINVERIFY_CACHE", ROOT / ".cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# LLM used for claim extraction / classification: "anthropic" or "openai"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")

# SEC requires a descriptive User-Agent with contact info on every request.
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "Stevens Research your_email@stevens.edu")

# NLI model for text claims (labels: entailment / neutral / contradiction)
NLI_MODEL = os.getenv("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
NLI_THRESHOLD = float(os.getenv("NLI_THRESHOLD", 0.70))

# Optional dense re-ranker for retrieval (set to "" to use BM25 only)
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Numeric tolerances
REL_TOL_VALUE = 0.015   # 1.5% relative, absorbs rounding like "$4.2 billion"
ABS_TOL_PCT = 0.6       # percentage points, for growth claims like "up 15%"
