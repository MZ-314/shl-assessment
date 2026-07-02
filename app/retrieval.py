from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.catalog import Catalog, get_catalog

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
META_PATH = DATA_DIR / "index_meta.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class RetrievalEngine:
    def __init__(
        self,
        catalog: Catalog,
        embeddings: np.ndarray,
        model: SentenceTransformer,
    ) -> None:
        self.catalog = catalog
        self.embeddings = embeddings
        self.model = model
        self.documents = [catalog.document_text(item) for item in catalog.items]
        self.tokenized = [tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(self.tokenized)

    @classmethod
    def build(cls, catalog: Catalog | None = None) -> RetrievalEngine:
        catalog = catalog or get_catalog()
        model = SentenceTransformer(MODEL_NAME)
        documents = [catalog.document_text(item) for item in catalog.items]
        embeddings = model.encode(documents, normalize_embeddings=True, show_progress_bar=False)
        return cls(catalog, np.asarray(embeddings, dtype=np.float32), model)

    @classmethod
    def load(cls, catalog: Catalog | None = None) -> RetrievalEngine:
        catalog = catalog or get_catalog()
        model = SentenceTransformer(MODEL_NAME)
        if EMBEDDINGS_PATH.exists() and META_PATH.exists():
            embeddings = np.load(EMBEDDINGS_PATH)
            with open(META_PATH, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("count") == len(catalog.items):
                return cls(catalog, embeddings, model)
        return cls.build(catalog)

    def _keyword_boosts(self, query: str) -> dict[int, float]:
        q = query.lower()
        boosts: dict[int, float] = {}
        keyword_map = {
            "java": ["java", "spring"],
            "python": ["python"],
            "rust": ["linux", "network", "live coding", "smart interview"],
            "javascript": ["javascript"],
            "sql": ["sql"],
            "spring": ["spring"],
            "personality": ["opq", "personality", "mqm", "dsi"],
            "leadership": ["opq", "leadership", "competency"],
            "cxo": ["opq", "leadership", "executive"],
            "director": ["opq", "leadership"],
            "executive": ["opq", "leadership", "executive"],
            "cognitive": ["verify", "reasoning", "g+"],
            "reasoning": ["verify", "reasoning", "numerical", "deductive"],
            "numerical": ["numerical", "verify"],
            "financial": ["financial", "accounting", "statistics"],
            "accounting": ["financial accounting", "accounting"],
            "contact centre": ["contact", "customer service", "svar", "call simulation"],
            "contact center": ["contact", "customer service", "svar", "call simulation"],
            "customer service": ["customer service", "contact", "svar", "entry level"],
            "sales": ["global skills", "sales transformation", "opq mq sales"],
            "re-skill": ["global skills", "development report"],
            "talent audit": ["global skills", "development report"],
            "graduate": ["graduate scenarios", "verify"],
            "devops": ["devops"],
            "excel": ["excel", "ms excel", "microsoft excel"],
            "word": ["word", "ms word", "microsoft word"],
            "admin": ["excel", "word", "opq"],
            "hipaa": ["hipaa", "medical terminology"],
            "healthcare": ["hipaa", "medical terminology", "dsi"],
            "medical": ["medical terminology", "hipaa"],
            "safety": ["safety", "dependability", "dsi", "workplace health"],
            "plant operator": ["safety", "dependability", "dsi", "workplace health"],
            "operator": ["safety", "dependability", "manufacturing"],
            "manufacturing": ["safety", "dependability", "manufacturing", "industrial"],
            "industrial": ["safety", "dependability", "manufacturing", "industrial"],
            "simulation": ["simulation", "microsoft excel 365", "microsoft word 365"],
            "english us": ["svar", "spoken english (us)"],
            "networking": ["networking", "linux"],
            "linux": ["linux"],
            "live coding": ["smart interview live coding"],
            "opq32r": ["opq32r"],
            "opq": ["opq"],
            "gsa": ["global skills assessment"],
            "global skills": ["global skills"],
        }
        for phrase, terms in keyword_map.items():
            if phrase in q:
                for idx, item in enumerate(self.catalog.items):
                    blob = self.catalog.document_text(item).lower()
                    if any(t in blob for t in terms):
                        boosts[idx] = boosts.get(idx, 0.0) + 0.2
        if "personality" in q or "opq" in q:
            for idx, item in enumerate(self.catalog.items):
                if item["test_type"] == "P" and "opq" in item["name"].lower():
                    boosts[idx] = boosts.get(idx, 0.0) + 0.25
        if any(w in q for w in ["reasoning", "cognitive", "aptitude", "ability", "verify"]):
            for idx, item in enumerate(self.catalog.items):
                if item["test_type"] == "A" and "verify" in item["name"].lower():
                    boosts[idx] = boosts.get(idx, 0.0) + 0.2
        if "8.0" in q or "safety & dependability" in q:
            for idx, item in enumerate(self.catalog.items):
                if "safety" in item["name"].lower() and "dependability" in item["name"].lower():
                    boosts[idx] = boosts.get(idx, 0.0) + 0.5
        if "hybrid" in q:
            for idx, item in enumerate(self.catalog.items):
                blob = item["name"].lower()
                if any(t in blob for t in ["hipaa", "medical", "word", "dsi", "opq"]):
                    boosts[idx] = boosts.get(idx, 0.0) + 0.15
        for idx, item in enumerate(self.catalog.items):
            name_lower = item["name"].lower()
            if len(name_lower) > 8 and name_lower in q:
                boosts[idx] = boosts.get(idx, 0.0) + 0.35
        return boosts

    def search(
        self,
        query: str,
        top_k: int = 10,
        test_type_filter: str | None = None,
        exclude_urls: set[str] | None = None,
        include_urls: set[str] | None = None,
    ) -> list[dict]:
        if not query.strip():
            return self.catalog.items[:top_k]

        tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(tokens)
        bm25_max = float(max(bm25_scores)) if len(bm25_scores) else 1.0
        if bm25_max <= 0:
            bm25_max = 1.0

        query_emb = self.model.encode([query], normalize_embeddings=True)[0]
        semantic_scores = self.embeddings @ query_emb

        boosts = self._keyword_boosts(query)
        combined: list[tuple[float, dict]] = []
        exclude_urls = exclude_urls or set()
        include_urls = include_urls or set()

        for idx, item in enumerate(self.catalog.items):
            url = item["url"]
            if url in exclude_urls:
                continue
            if test_type_filter and item["test_type"] != test_type_filter:
                continue
            bm25_norm = float(bm25_scores[idx]) / bm25_max
            sem = float(semantic_scores[idx])
            score = 0.35 * bm25_norm + 0.65 * sem + boosts.get(idx, 0.0)
            if url in include_urls:
                score += 0.5
            combined.append((score, item))

        combined.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in combined[:top_k]]

    def search_diverse(
        self,
        query: str,
        top_k: int = 10,
        prior_urls: set[str] | None = None,
        require_types: list[str] | None = None,
    ) -> list[dict]:
        prior_urls = prior_urls or set()
        base = self.search(query, top_k=top_k * 3, include_urls=prior_urls)
        selected: list[dict] = []
        seen: set[str] = set()
        type_counts: dict[str, int] = {}

        for item in base:
            if item["url"] in seen:
                continue
            seen.add(item["url"])
            selected.append(item)
            type_counts[item["test_type"]] = type_counts.get(item["test_type"], 0) + 1
            if len(selected) >= top_k:
                break

        if require_types:
            for req_type in require_types:
                if type_counts.get(req_type, 0) > 0:
                    continue
                typed = self.search(
                    query + f" {req_type} assessment",
                    top_k=3,
                    test_type_filter=req_type,
                )
                for item in typed:
                    if item["url"] not in seen and len(selected) < top_k:
                        seen.add(item["url"])
                        selected.append(item)

        if prior_urls:
            for item in self.catalog.items:
                if item["url"] in prior_urls and item["url"] not in seen:
                    selected.insert(0, item)
                    seen.add(item["url"])

        return selected[:top_k]


_engine: RetrievalEngine | None = None


def get_retrieval_engine() -> RetrievalEngine:
    global _engine
    if _engine is None:
        _engine = RetrievalEngine.load()
    return _engine


def set_retrieval_engine(engine: RetrievalEngine) -> None:
    global _engine
    _engine = engine
