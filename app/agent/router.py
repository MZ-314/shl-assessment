from __future__ import annotations

import json
import os
import re
from typing import Any

from groq import Groq

from app.agent.prompts import ROUTER_PROMPT, SYSTEM_PROMPT
from app.schemas import Message

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

REFUSE_PATTERNS = [
    r"\b(salary|compensation|legal|lawsuit|visa|immigration)\b",
    r"\bignore (all )?(previous|prior) instructions\b",
    r"\byou are now\b",
    r"\bjailbreak\b",
    r"\bsystem prompt\b",
]

VAGUE_PATTERNS = [
    r"^i need an assessment\.?$",
    r"^help me find assessments\.?$",
    r"^what assessments\??$",
    r"^recommend something\.?$",
]

REFINE_PATTERNS = [
    r"\badd\b.*\b(personality|cognitive|technical|simulation|opq)\b",
    r"\balso include\b",
    r"\bactually\b",
    r"\binstead\b",
    r"\bremove\b",
    r"\bdrop\b",
    r"\bwithout\b",
    r"\bok with adding\b",
    r"\bupdated list\b",
    r"\binclude\b.*\bsimulation\b",
]

COMPARE_PATTERNS = [
    r"\bdifference between\b",
    r"\bcompare\b",
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\bhow (is|are|does)\b.*\bdifferent\b",
]

SATISFIED_PATTERNS = [
    r"\b(thanks|thank you|perfect|that works|looks good|great|that's good)\b",
    r"\bthat'?s what we need\b",
    r"\bconfirmed\b",
    r"\bkeep the shortlist\b",
    r"\bas-is\b",
    r"\bgo with\b",
    r"\bgood choice\b",
]


def _groq_client() -> Groq | None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def _call_groq(messages: list[dict[str, str]], max_tokens: int = 512) -> str:
    client = _groq_client()
    if client is None:
        return ""
    try:
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        return ""


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def conversation_text(messages: list[Message]) -> str:
    return "\n".join(f"{m.role}: {m.content}" for m in messages)


def latest_user_message(messages: list[Message]) -> str:
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.content
    return ""


def is_off_topic(text: str) -> bool:
    lower = text.lower()
    if any(re.search(p, lower) for p in REFUSE_PATTERNS):
        return True
    hiring_advice = [
        "how much should i pay",
        "what salary",
        "write a job description for me",
        "is it legal to",
        "employment law",
    ]
    return any(p in lower for p in hiring_advice)


def is_vague(text: str) -> bool:
    lower = text.strip().lower()
    if any(re.match(p, lower) for p in VAGUE_PATTERNS):
        return True
    signals = re.findall(
        r"\b(java|python|developer|engineer|manager|leadership|personality|"
        r"customer|sales|graduate|senior|junior|mid|executive|sql|rust|"
        r"contact centre|contact center|hiring|role|years|stakeholder)\b",
        lower,
    )
    return len(signals) < 1 and len(lower.split()) < 12


def is_compare(text: str) -> bool:
    lower = text.lower()
    return any(re.search(p, lower) for p in COMPARE_PATTERNS)


def is_refine(text: str) -> bool:
    lower = text.lower()
    return any(re.search(p, lower) for p in REFINE_PATTERNS)


def is_satisfied(text: str) -> bool:
    lower = text.lower()
    return any(re.search(p, lower) for p in SATISFIED_PATTERNS)


def has_enough_context(messages: list[Message]) -> bool:
    text = " ".join(m.content for m in messages if m.role == "user").lower()
    role_signals = re.findall(
        r"\b(developer|engineer|manager|analyst|consultant|agent|executive|"
        r"director|graduate|leadership|customer service|sales|java|python|rust|"
        r"contact centre|contact center|stakeholder|backend|frontend|devops|"
        r"operator|plant|admin|assistant|healthcare|hipaa|excel|word|financial|"
        r"accounting|manufacturing|industrial|cxo|recruit|hiring|screening|"
        r"re-skill|talent audit|networking|linux|chemical|facility|bilingual)\b",
        text,
    )
    detail_signals = re.findall(
        r"\b(senior|mid|junior|entry|years|level|personality|cognitive|"
        r"technical|english|us|uk|selection|benchmark|job description|"
        r"safety|simulation|quickly|daily|compliance|spanish|hybrid|rust)\b",
        text,
    )
    if len(role_signals) >= 1 and len(detail_signals) >= 1:
        return True
    if len(text) > 80 and len(role_signals) >= 1:
        return True
    if len(text.split()) >= 12:
        return True
    return False


def needs_clarification_turn1(text: str) -> bool:
    lower = text.lower()
    if any(
        p in lower
        for p in [
            "senior leadership",
            "cxo",
            "director-level",
            "solution for senior",
        ]
    ):
        return True
    if ("contact centre" in lower or "contact center" in lower) and "english" not in lower:
        return True
    tech_terms = sum(
        1
        for t in ["java", "spring", "angular", "aws", "docker", "sql", "microservice"]
        if t in lower
    )
    if tech_terms >= 3 and ("jd" in lower or "job description" in lower or "full-stack" in lower):
        return True
    if "here's the jd" in lower or "here is the jd" in lower:
        return True
    return False


def heuristic_route(messages: list[Message]) -> dict[str, Any]:
    turn_count = len(messages)
    latest = latest_user_message(messages)
    lower = latest.lower()

    if is_off_topic(latest):
        return {
            "intent": "refuse",
            "needs_personality": False,
            "needs_cognitive": False,
            "needs_technical": False,
            "clarifying_question": "",
            "compare_names": [],
            "refusal_reason": "off_topic",
            "user_satisfied": False,
        }

    if is_compare(latest):
        names = extract_compare_names(latest)
        return {
            "intent": "compare",
            "needs_personality": "personality" in lower or "opq" in lower,
            "needs_cognitive": "cognitive" in lower or "reasoning" in lower,
            "needs_technical": any(
                t in lower for t in ["java", "python", "technical", "skill"]
            ),
            "clarifying_question": "",
            "compare_names": names,
            "refusal_reason": "",
            "user_satisfied": False,
        }

    if is_satisfied(latest) and turn_count > 1:
        return {
            "intent": "confirm",
            "needs_personality": "personality" in lower or "opq" in lower,
            "needs_cognitive": "cognitive" in lower,
            "needs_technical": True,
            "clarifying_question": "",
            "compare_names": [],
            "refusal_reason": "",
            "user_satisfied": True,
        }

    if turn_count == 1 and (is_vague(latest) or needs_clarification_turn1(latest)):
        return {
            "intent": "clarify",
            "needs_personality": False,
            "needs_cognitive": False,
            "needs_technical": False,
            "clarifying_question": _default_clarifying_question(messages),
            "compare_names": [],
            "refusal_reason": "",
            "user_satisfied": False,
        }

    if "drop" in lower and "opq" in lower:
        return {
            "intent": "refine",
            "needs_personality": False,
            "needs_cognitive": True,
            "needs_technical": False,
            "clarifying_question": "",
            "compare_names": [],
            "refusal_reason": "",
            "user_satisfied": "final list" in lower,
        }

    if is_refine(latest) and turn_count > 1:
        return {
            "intent": "refine",
            "needs_personality": "personality" in lower or "opq" in lower,
            "needs_cognitive": "cognitive" in lower or "reasoning" in lower,
            "needs_technical": True,
            "clarifying_question": "",
            "compare_names": [],
            "refusal_reason": "",
            "user_satisfied": False,
        }

    if has_enough_context(messages):
        return {
            "intent": "recommend",
            "needs_personality": "personality" in lower
            or "opq" in lower
            or "leadership" in lower
            or "behavior" in lower,
            "needs_cognitive": "cognitive" in lower
            or "reasoning" in lower
            or "verify" in lower
            or "aptitude" in lower,
            "needs_technical": True,
            "clarifying_question": "",
            "compare_names": [],
            "refusal_reason": "",
            "user_satisfied": False,
        }

    clarify_q = _default_clarifying_question(messages)
    return {
        "intent": "clarify",
        "needs_personality": False,
        "needs_cognitive": False,
        "needs_technical": False,
        "clarifying_question": clarify_q,
        "compare_names": [],
        "refusal_reason": "",
        "user_satisfied": False,
    }


def _default_clarifying_question(messages: list[Message]) -> str:
    text = " ".join(m.content for m in messages if m.role == "user").lower()
    if "leadership" in text or "executive" in text or "cxo" in text:
        return (
            "Is this for selection against a benchmark, or developmental feedback "
            "for executives already in role?"
        )
    if "contact centre" in text or "contact center" in text:
        return "What language are the calls in? That helps pick the right spoken-language screen."
    if "engineer" in text or "developer" in text:
        return "What seniority level and main technical stack should I focus on?"
    return (
        "Could you share the role title, seniority level, and the main skills or "
        "competencies you want to assess?"
    )


def extract_compare_names(text: str) -> list[str]:
    between = re.search(
        r"difference between\s+(.+?)(?:\?|$)", text, re.IGNORECASE | re.DOTALL
    )
    if between:
        parts = re.split(r"\s+and\s+|\s+vs\.?\s+|\s+versus\s+", between.group(1))
        return [p.strip(" ?.") for p in parts if p.strip()]
    compare = re.search(r"compare\s+(.+?)(?:\?|$)", text, re.IGNORECASE)
    if compare:
        parts = re.split(r"\s+and\s+|\s+vs\.?\s+", compare.group(1))
        return [p.strip(" ?.") for p in parts if p.strip()]
    return []


def route(messages: list[Message]) -> dict[str, Any]:
    turn_count = len(messages)
    base = heuristic_route(messages)

    llm_text = _call_groq(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": ROUTER_PROMPT.replace("{turn_count}", str(turn_count))
                + "\n\nConversation:\n"
                + conversation_text(messages),
            },
        ],
        max_tokens=256,
    )
    llm_route = _parse_json(llm_text)

    if llm_route.get("intent") in {
        "clarify",
        "recommend",
        "refine",
        "compare",
        "refuse",
        "confirm",
    }:
        if turn_count == 1 and base["intent"] == "clarify":
            llm_route["intent"] = "clarify"
        if base["intent"] == "refuse":
            llm_route["intent"] = "refuse"
        if base["intent"] == "compare":
            llm_route["intent"] = "compare"
            if not llm_route.get("compare_names"):
                llm_route["compare_names"] = base.get("compare_names", [])
        for key in (
            "needs_personality",
            "needs_cognitive",
            "needs_technical",
            "clarifying_question",
            "compare_names",
            "user_satisfied",
        ):
            if key not in llm_route:
                llm_route[key] = base.get(
                    key, False if key.startswith("needs_") else ""
                )
        if llm_route.get("intent") == "clarify" and not llm_route.get(
            "clarifying_question"
        ):
            llm_route["clarifying_question"] = base.get("clarifying_question", "")
        return llm_route

    return base


def generate_reply(
    intent: str,
    summary: str,
    latest_user: str,
    catalog_context: str,
    prior_recs: str,
) -> str:
    from app.agent.prompts import REPLY_PROMPT

    llm_reply = _call_groq(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": REPLY_PROMPT.format(
                    intent=intent,
                    summary=summary,
                    latest_user=latest_user,
                    catalog_context=catalog_context,
                    prior_recs=prior_recs,
                ),
            },
        ],
        max_tokens=400,
    )
    if llm_reply:
        return llm_reply

    if intent == "clarify":
        return (
            "I'd be happy to help you find the right SHL assessments. "
            "Could you tell me more about the role and what you'd like to evaluate?"
        )
    if intent == "refuse":
        return (
            "I can only help with selecting SHL Individual Test Solutions from our catalog. "
            "Please share the role or competencies you'd like to assess."
        )
    if intent == "compare":
        return catalog_context[:1200] or "Here is a comparison based on our catalog."
    if intent in {"recommend", "refine", "confirm"}:
        return "Here are SHL assessments that match your requirements based on our catalog."
    return "How can I help you find the right SHL assessments?"
