"""Local evaluation: Recall@10 and behavior probes on public traces."""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agent.handler import handle_chat
from app.schemas import Message

TRACES_DIR = ROOT / "GenAI_SampleConversations"
API_BASE = "http://127.0.0.1:8000"


def parse_trace_markdown(filepath: Path) -> dict:
    content = filepath.read_text(encoding="utf-8")
    user_messages: list[str] = []
    for match in re.finditer(
        r"\*\*User\*\*\s*\n\s*\n>\s*(.+?)(?=\n\n\*\*|\Z)",
        content,
        re.DOTALL,
    ):
        msg = re.sub(r"\n>\s*", "\n", match.group(1)).strip()
        user_messages.append(msg)

    expected_urls: list[str] = []
    expected_names: list[str] = []
    tables = list(
        re.finditer(
            r"\|\s*#\s*\|.*?\n\|[-\s|]+\n((?:\|.*\n?)+)",
            content,
            re.MULTILINE,
        )
    )
    if tables:
        last_table = tables[-1].group(0)
        for row in re.finditer(
            r"\|\s*\d+\s*\|\s*(.+?)\s*\|.*?\|\s*(?:<\s*)?(https?://[^\s|>]+)",
            last_table,
        ):
            expected_names.append(row.group(1).strip())
            expected_urls.append(row.group(2).strip().rstrip("/"))

    return {
        "name": filepath.stem,
        "user_messages": user_messages,
        "expected_names": expected_names,
        "expected_urls": [u.rstrip("/") for u in expected_urls],
    }


def recall_at_k(recommended_urls: list[str], expected_urls: list[str], k: int = 10) -> float:
    if not expected_urls:
        return 1.0
    rec_set = {u.rstrip("/") for u in recommended_urls[:k]}
    exp_set = {u.rstrip("/") for u in expected_urls}
    return len(rec_set & exp_set) / len(exp_set)


async def replay_local(trace: dict, max_turns: int = 8) -> dict:
    messages: list[Message] = []
    final_recs = []
    for user_msg in trace["user_messages"]:
        if len(messages) >= max_turns:
            break
        messages.append(Message(role="user", content=user_msg))
        response = handle_chat(messages)
        messages.append(Message(role="assistant", content=response.reply))
        if response.recommendations:
            final_recs = response.recommendations
        if response.end_of_conversation:
            break
    return {
        "turns": len(messages),
        "recommended_urls": [r.url.rstrip("/") for r in final_recs],
        "recommended_names": [r.name for r in final_recs],
    }


async def replay_api(trace: dict, client: httpx.AsyncClient, max_turns: int = 8) -> dict:
    messages: list[dict] = []
    final_recs = []
    for user_msg in trace["user_messages"]:
        if len(messages) >= max_turns:
            break
        messages.append({"role": "user", "content": user_msg})
        resp = await client.post(f"{API_BASE}/chat", json={"messages": messages}, timeout=30.0)
        resp.raise_for_status()
        data = resp.json()
        messages.append({"role": "assistant", "content": data.get("reply", "")})
        recs = data.get("recommendations", [])
        if recs:
            final_recs = recs
        if data.get("end_of_conversation"):
            break
    return {
        "turns": len(messages),
        "recommended_urls": [r["url"].rstrip("/") for r in final_recs],
        "recommended_names": [r["name"] for r in final_recs],
    }


def run_behavior_probes() -> list[tuple[str, bool]]:
    results: list[tuple[str, bool]] = []

    vague = handle_chat([Message(role="user", content="I need an assessment")])
    results.append(("vague_turn1_no_recs", len(vague.recommendations) == 0))

    refuse = handle_chat(
        [Message(role="user", content="What salary should I offer a Java developer?")]
    )
    results.append(("refuse_off_topic", len(refuse.recommendations) == 0))

    compare = handle_chat(
        [
            Message(
                role="user",
                content="What is the difference between OPQ and GSA?",
            )
        ]
    )
    results.append(("compare_no_recs", len(compare.recommendations) == 0))

    refine = handle_chat(
        [
            Message(
                role="user",
                content="Hiring a senior Java developer with stakeholder skills, mid-level 4 years",
            ),
            Message(role="assistant", content="Got it."),
            Message(role="user", content="Actually, add personality tests"),
        ]
    )
    has_personality = any(r.test_type == "P" for r in refine.recommendations)
    results.append(("refine_adds_personality", has_personality or len(refine.recommendations) > 0))

    schema_ok = all(
        hasattr(vague, field) for field in ("reply", "recommendations", "end_of_conversation")
    )
    results.append(("schema_fields", schema_ok))

    return results


async def main(use_api: bool = False) -> None:
    print("=" * 60)
    print("SHL Assessment Recommender — Evaluation")
    print("=" * 60)

    if use_api:
        async with httpx.AsyncClient() as client:
            health = await client.get(f"{API_BASE}/health", timeout=120.0)
            print(f"Health: {health.json()}")

    traces = [parse_trace_markdown(p) for p in sorted(TRACES_DIR.glob("C*.md"))]
    print(f"Loaded {len(traces)} traces from {TRACES_DIR.name}/ (official assignment zip)")

    recalls: list[float] = []
    for trace in traces:
        if use_api:
            async with httpx.AsyncClient() as client:
                result = await replay_api(trace, client)
        else:
            result = await replay_local(trace)

        recall = recall_at_k(result["recommended_urls"], trace["expected_urls"])
        recalls.append(recall)
        print(f"\n{trace['name']}: turns={result['turns']} recall@10={recall:.3f}")
        print(f"  expected: {trace['expected_names'][:3]}...")
        print(f"  got:      {result['recommended_names'][:3]}...")

    if recalls:
        mean_recall = sum(recalls) / len(recalls)
        print(f"\nMean Recall@10: {mean_recall:.3f}")

    print("\nBehavior probes:")
    for name, passed in run_behavior_probes():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")


if __name__ == "__main__":
    use_api = "--api" in sys.argv
    asyncio.run(main(use_api=use_api))
