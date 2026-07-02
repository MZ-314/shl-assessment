from __future__ import annotations

import json
import re
from pathlib import Path

from rapidfuzz import fuzz, process

from app.schemas import Recommendation

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "shl_assessments.json"


JOB_SOLUTION_PATTERN = re.compile(
    r"(?:Entry Level .+ Solution|.+ Phone Solution|Sales & Service Phone Solution|"
    r"Customer Service Phone Solution)$",
    re.I,
)


class Catalog:
    def __init__(self, items: list[dict]) -> None:
        self.items = [i for i in items if not JOB_SOLUTION_PATTERN.search(i.get("name", ""))]
        self.by_url: dict[str, dict] = {}
        self.by_name: dict[str, dict] = {}
        self.names: list[str] = []
        for item in items:
            url = item["url"].rstrip("/")
            name = item["name"]
            self.by_url[url] = item
            self.by_url[url + "/"] = item
            self.by_name[name.lower()] = item
            self.names.append(name)

    @classmethod
    def load(cls, path: Path | None = None) -> Catalog:
        catalog_path = path or DATA_PATH
        with open(catalog_path, encoding="utf-8") as f:
            items = json.load(f)
        return cls(items)

    def get_by_url(self, url: str) -> dict | None:
        return self.by_url.get(url.rstrip("/"))

    def get_by_name(self, name: str, threshold: int = 82) -> dict | None:
        key = name.lower().strip()
        if key in self.by_name:
            return self.by_name[key]
        match = process.extractOne(name, self.names, scorer=fuzz.token_sort_ratio)
        if match and match[1] >= threshold:
            return self.by_name[match[0].lower()]
        return None

    def resolve(self, name: str | None = None, url: str | None = None) -> dict | None:
        if url:
            item = self.get_by_url(url)
            if item:
                return item
        if name:
            return self.get_by_name(name)
        return None

    def to_recommendation(self, item: dict) -> Recommendation:
        return Recommendation(
            name=item["name"],
            url=item["url"],
            test_type=item["test_type"],
        )

    def validate_recommendations(
        self, recs: list[Recommendation]
    ) -> list[Recommendation]:
        validated: list[Recommendation] = []
        seen: set[str] = set()
        for rec in recs:
            item = self.resolve(rec.name, rec.url)
            if item and item["url"] not in seen:
                seen.add(item["url"])
                validated.append(self.to_recommendation(item))
        return validated

    def search_names_in_text(self, text: str, limit: int = 5) -> list[dict]:
        text_lower = text.lower()
        hits: list[tuple[int, dict]] = []
        for item in self.items:
            name_lower = item["name"].lower()
            if name_lower in text_lower:
                hits.append((100, item))
                continue
            tokens = [t for t in re.split(r"[\s\-/]+", name_lower) if len(t) > 3]
            score = sum(1 for t in tokens if t in text_lower)
            if score >= 2:
                hits.append((score * 10, item))
        hits.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in hits[:limit]]

    def document_text(self, item: dict) -> str:
        keys = ", ".join(item.get("keys") or [])
        levels = ", ".join(item.get("job_levels") or [])
        langs = ", ".join(item.get("languages") or [])
        return (
            f"{item['name']}. Type {item['test_type']}. "
            f"Categories: {keys}. Levels: {levels}. "
            f"Duration: {item.get('duration', '')}. "
            f"Languages: {langs}. "
            f"{item.get('description', '')}"
        ).strip()


_catalog: Catalog | None = None


def get_catalog() -> Catalog:
    global _catalog
    if _catalog is None:
        _catalog = Catalog.load()
    return _catalog


def set_catalog(catalog: Catalog) -> None:
    global _catalog
    _catalog = catalog
