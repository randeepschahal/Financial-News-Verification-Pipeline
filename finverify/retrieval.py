"""Step 2: retrieve evidence passages for text (non-numeric) factual claims.

Corpus format: one or more JSONL files in data/corpus/, one document per line:
  {"doc_id": "...", "source": "AAPL 10-Q", "date": "2024-08-02", "url": "...", "text": "..."}
Put press releases, earnings call transcripts, 10-K/10-Q sections, etc. here.
"""
import json
import re
from pathlib import Path

from rank_bm25 import BM25Plus

from . import config

_TOKEN = re.compile(r"[a-z0-9$%.]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def chunk(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


class EvidenceIndex:
    def __init__(self, corpus_dir: str | Path, cutoff: str | None = None, ticker: str | None = None):
        self.passages = []
        for f in Path(corpus_dir).glob("*.jsonl"):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                doc = json.loads(line)
                if cutoff and doc.get("date") and doc["date"] > cutoff:
                    continue  # no evidence from after the article was published
                if ticker and not doc["doc_id"].upper().startswith(ticker.upper() + "-"):
                    continue  # only the article's own company's documents
                for j, p in enumerate(chunk(doc["text"])):
                    self.passages.append({**{k: v for k, v in doc.items() if k != "text"},
                                          "passage_id": f"{doc['doc_id']}#{j}", "text": p})
        self.bm25 = BM25Plus([tokenize(p["text"]) for p in self.passages]) if self.passages else None
        self._encoder = None

    def _rerank(self, claim, cands, k):
        if not config.EMBED_MODEL:
            return cands[:k]
        from sentence_transformers import SentenceTransformer, util
        if self._encoder is None:
            self._encoder = SentenceTransformer(config.EMBED_MODEL)
        q = self._encoder.encode(claim, convert_to_tensor=True)
        p = self._encoder.encode([c["text"] for c in cands], convert_to_tensor=True)
        scores = util.cos_sim(q, p)[0].tolist()
        for c, s in zip(cands, scores):
            c["dense_score"] = s
        return sorted(cands, key=lambda c: -c["dense_score"])[:k]

    def search(self, claim: str, k: int = 5, pool: int = 30) -> list[dict]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(claim))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:pool]
        cands = [dict(self.passages[i], bm25=float(scores[i])) for i in top if scores[i] > 0]
        return self._rerank(claim, cands, k) if cands else []
