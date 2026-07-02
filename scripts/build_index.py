"""Precompute sentence-transformer embeddings for the catalog."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sentence_transformers import SentenceTransformer

from app.catalog import Catalog

DATA_DIR = ROOT / "data"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
META_PATH = DATA_DIR / "index_meta.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    catalog = Catalog.load()
    model = SentenceTransformer(MODEL_NAME)
    documents = [catalog.document_text(item) for item in catalog.items]
    print(f"Encoding {len(documents)} assessments...")
    embeddings = model.encode(documents, normalize_embeddings=True, show_progress_bar=True)
    np.save(EMBEDDINGS_PATH, np.asarray(embeddings, dtype=np.float32))
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump({"count": len(documents), "model": MODEL_NAME}, f)
    print(f"Saved embeddings to {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
