"""Scrape or normalize SHL Individual Test Solutions into shl_assessments.json."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_PATH = DATA_DIR / "shl_assessments.json"
OFFICIAL_CATALOG_PATH = DATA_DIR / "shl_product_catalog.json"
RAW_PATH = DATA_DIR / "shl_catalog_raw.json"

BASE_URL = "https://www.shl.com/solutions/products/product-catalog/"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

TEST_TYPE_MAP = {
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Ability & Aptitude": "A",
    "Simulations": "S",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
}

TYPE_PRIORITY = ["A", "K", "P", "B", "S", "C", "D", "E"]


def primary_test_type(keys: list[str]) -> str:
    codes = [TEST_TYPE_MAP[k] for k in keys if k in TEST_TYPE_MAP]
    if not codes:
        return "K"
    for code in TYPE_PRIORITY:
        if code in codes:
            return code
    return codes[0]


def normalize_item(item: dict) -> dict | None:
    name = (item.get("name") or "").strip()
    url = (item.get("url") or item.get("link") or "").strip()
    if not name or not url or "shl.com" not in url:
        return None
    keys = item.get("keys") or []
    if name == "Microsoft 365 (New)" and "microsoft-excel-365" in url:
        name = "Microsoft Excel 365 (New)"
    return {
        "name": name,
        "url": url,
        "test_type": item.get("test_type") or primary_test_type(keys),
        "description": (item.get("description") or "").strip(),
        "keys": keys,
        "job_levels": item.get("job_levels") or [],
        "languages": item.get("languages") or [],
        "duration": item.get("duration") or "",
        "remote_support": item.get("remote") or item.get("remote_support") or "yes",
        "adaptive_support": item.get("adaptive") or item.get("adaptive_support") or "no",
    }


def load_catalog_json(path: Path) -> list:
    """Load official SHL catalog JSON, tolerating occasional embedded newlines in fields."""
    text = path.read_text(encoding="utf-8")
    text = re.sub(
        r'"name":\s*"([^"]*?)\n\s*([^"]*?)"',
        lambda m: f'"name": "{m.group(1).strip()} {m.group(2).strip()}"',
        text,
    )
    return json.loads(text)


def normalize_from_raw(raw_path: Path) -> list[dict]:
    raw = load_catalog_json(raw_path)
    items: list[dict] = []
    seen_urls: set[str] = set()
    for entry in raw:
        if entry.get("status") != "ok":
            continue
        normalized = normalize_item(entry)
        if not normalized or normalized["url"] in seen_urls:
            continue
        seen_urls.add(normalized["url"])
        items.append(normalized)
    return items


def parse_list_row(row) -> dict | None:
    cells = row.find_all("td")
    if len(cells) < 4:
        return None
    link_tag = cells[0].find("a")
    if not link_tag:
        return None
    name = link_tag.get_text(strip=True)
    url = link_tag.get("href", "").strip()
    if url and not url.startswith("http"):
        url = "https://www.shl.com" + url
    test_type_raw = cells[1].get_text(strip=True) if len(cells) > 1 else ""
    test_type = test_type_raw.split(",")[0].strip() if test_type_raw else "K"
    if len(test_type) > 1:
        test_type = primary_test_type([test_type_raw]) if test_type_raw in TEST_TYPE_MAP else "K"
    duration = cells[3].get_text(strip=True) if len(cells) > 3 else ""
    remote = cells[4].get_text(strip=True) if len(cells) > 4 else ""
    adaptive = cells[5].get_text(strip=True) if len(cells) > 5 else ""
    return {
        "name": name,
        "url": url,
        "test_type": test_type if len(test_type) == 1 else "K",
        "description": "",
        "keys": [],
        "job_levels": [],
        "languages": [],
        "duration": duration,
        "remote_support": remote or "yes",
        "adaptive_support": adaptive or "no",
    }


def scrape_catalog(max_pages: int = 50) -> list[dict]:
    items: list[dict] = []
    seen: set[str] = set()
    offset = 0
    empty_streak = 0

    while offset < max_pages * 12 and empty_streak < 2:
        page_url = f"{BASE_URL}?type=1&start={offset}"
        try:
            resp = requests.get(page_url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"Fetch failed at offset {offset}: {exc}")
            break

        soup = BeautifulSoup(resp.text, "lxml")
        rows = soup.select("table tbody tr")
        page_count = 0
        for row in rows:
            parsed = parse_list_row(row)
            if parsed and parsed["url"] not in seen:
                seen.add(parsed["url"])
                items.append(parsed)
                page_count += 1

        if page_count == 0:
            empty_streak += 1
        else:
            empty_streak = 0
        offset += 12
        time.sleep(0.5)

    return items


def enrich_descriptions(items: list[dict], limit: int = 400) -> None:
    for item in items[:limit]:
        if item.get("description"):
            continue
        try:
            resp = requests.get(item["url"], headers=HEADERS, timeout=20)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            desc = soup.select_one(".product-description, .field-description, article p")
            if desc:
                item["description"] = desc.get_text(" ", strip=True)[:2000]
            time.sleep(0.3)
        except requests.RequestException:
            continue


def validate(items: list[dict]) -> None:
    assert len(items) >= 300, f"Expected >=300 assessments, got {len(items)}"
    names = [i["name"] for i in items]
    assert len(names) == len(set(names)), "Duplicate assessment names found"
    for item in items:
        assert "shl.com" in item["url"]
        assert item["test_type"] in set(TYPE_PRIORITY)
        assert item["name"] and item["url"]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []

    print("Attempting live scrape (Individual Test Solutions)...")
    try:
        scraped = scrape_catalog()
        if len(scraped) >= 300:
            items = scraped
            print(f"Scraped {len(items)} assessments from SHL website")
        else:
            print(f"Scrape returned only {len(scraped)} items; falling back to raw catalog")
    except Exception as exc:
        print(f"Scrape error: {exc}")

    if len(items) < 300:
        catalog_path = OFFICIAL_CATALOG_PATH if OFFICIAL_CATALOG_PATH.exists() else RAW_PATH
        if not catalog_path.exists():
            print(
                f"ERROR: Need official catalog at {OFFICIAL_CATALOG_PATH} "
                f"or fallback at {RAW_PATH}, or successful scrape"
            )
            sys.exit(1)
        items = normalize_from_raw(catalog_path)
        print(f"Normalized {len(items)} assessments from official catalog ({catalog_path.name})")

    validate(items)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(items)} assessments to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
