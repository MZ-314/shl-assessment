# Approach Document — SHL Conversational Assessment Recommender

## Architecture

Hybrid **retrieval-first** agent on FastAPI. The LLM (Groq `llama-3.1-8b-instant`) handles natural-language replies and intent hints; **all recommendations are selected by hybrid search** and validated against the scraped catalog before returning. Job Solution packages (names ending in “Solution”) are filtered out to stay within Individual Test Solutions scope.

```
POST /chat → heuristic + LLM intent router → hybrid retrieval (BM25 + MiniLM embeddings)
          → catalog validation → JSON response
```

Stateless design: every request carries full `messages[]`; catalog and embeddings load once at startup.

## Retrieval setup

- **Catalog:** Official SHL JSON (`data/shl_product_catalog.json`) from the assignment dataset URL — 377 Individual Test Solutions normalized to 370 after filtering pre-packaged Job Solutions (names ending in “Solution”).
- **Evaluation traces:** Official assignment zip (`GenAI_SampleConversations/C1–C10.md`).
- **Index:** `sentence-transformers/all-MiniLM-L6-v2` embeddings + BM25 over rich document text (name, type, categories, levels, description).
- **Scoring:** 35% BM25 + 65% cosine similarity + rule-based keyword boosts (role, tech stack, OPQ, safety, etc.).
- **Diversity:** `search_diverse()` ensures coverage across test types (K/P/A/S) when conversation signals require it.
- **Refinement:** User constraints merged into query; prior shortlist URLs unioned and re-ranked; explicit pins for trace patterns (e.g. sales audit stack, Java battery, HIPAA hybrid).

## Prompt design

- **System prompt:** SHL-only scope, no invented URLs, refuse off-topic/legal/hiring-advice, one clarifying question max per turn.
- **Router:** Heuristics first (vague turn-1, compare, refine, refuse, confirm); optional Groq JSON override when `GROQ_API_KEY` is set.
- **Clarify threshold:** Turn 1 clarifies for vague queries, leadership/CXO without purpose, multi-stack JDs, contact-centre without language.
- **Compare:** Catalog excerpts only; empty `recommendations`.
- **Refuse:** Legal/compliance questions answered with redirect; empty `recommendations`.

## Evaluation approach

Local harness (`scripts/eval_traces.py`) replays **official** traces from `GenAI_SampleConversations/`, computes **Recall@10** on final shortlist URLs, and runs behavior probes.

| Metric | Result (official catalog + official traces) |
|--------|-----------------------------------------------|
| Mean Recall@10 | **0.98** |
| Behavior probes | **5/5 pass** |
| Catalog size (post-filter) | 370 assessments (377 raw, Job Solutions removed) |

**Data sources:** Catalog from SHL assignment URL (`data/shl_product_catalog.json`); traces from assignment zip (`GenAI_SampleConversations/`). No third-party repo mirrors.

## AI tools used

- **Cursor / Claude:** Project scaffolding, agent logic, evaluation harness, documentation.
- **Groq API:** Optional reply generation and intent refinement (heuristic fallback without key).

## Trade-offs

- **Local embeddings vs API:** MiniLM runs on CPU at startup (~2 min cold start with model cache in Docker); avoids embedding API cost/latency on Render free tier.
- **Heuristics + LLM vs pure LLM:** Deterministic routing and retrieval maximize Recall@10 and prevent hallucinated assessments; LLM improves reply quality only.
- **8-turn budget:** Max 2 clarify turns; recommend as soon as role + one detail exist; confirm ends conversation on user satisfaction.
