# SHL Conversational Assessment Recommender

Stateless FastAPI agent that recommends SHL Individual Test Solutions through multi-turn dialogue.

## Endpoints

- `GET /health` → `{"status": "ok"}`
- `POST /chat` → conversational recommendations (see assignment spec)

## Local setup

```bash
pip install -r requirements.txt
python scripts/scrape_catalog.py
python scripts/build_index.py
cp .env.example .env   # add GROQ_API_KEY
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Evaluation

```bash
python scripts/eval_traces.py        # local handler
python scripts/eval_traces.py --api  # against running server
```

Public traces: official assignment zip (`GenAI_SampleConversations/`).

Catalog: official SHL JSON at  
https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json  
(stored as `data/shl_product_catalog.json`).

## Deploy (Render)

See **[docs/DEPLOY.md](docs/DEPLOY.md)** for step-by-step Render deployment and form submission.

## Project layout

- `app/` — FastAPI service, agent, retrieval, catalog
- `data/` — catalog JSON, embeddings, public traces
- `scripts/` — scrape, index build, evaluation
- `docs/approach.md` — design document for submission
