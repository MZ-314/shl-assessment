# Deploy to Render

## Prerequisites

- GitHub repo with this project pushed
- [Render](https://render.com) account (free tier)
- Groq API key in `.env` locally; set same key on Render

## Steps

1. **Push to GitHub** (ensure `data/` is committed: catalog, embeddings, assessments):
   ```bash
   git add .
   git commit -m "SHL recommender with official catalog and traces"
   git push origin main
   ```

2. **Create Render Web Service**
   - Dashboard → New → Blueprint (or Web Service)
   - Connect repo; Render reads `render.yaml`
   - Or manually: Environment **Docker**, root directory `.`

3. **Environment variables** (Render dashboard → Environment):

   | Key | Value |
   |-----|-------|
   | `GROQ_API_KEY` | Your Groq key |
   | `GROQ_MODEL` | `llama-3.1-8b-instant` |

4. **Health check:** path `/health`, expect `{"status":"ok"}`

5. **Cold start:** first request may take 1–2 minutes (embedding model + index load)

6. **Verify after deploy:**
   ```bash
   curl https://YOUR-SERVICE.onrender.com/health
   curl -X POST https://YOUR-SERVICE.onrender.com/chat \
     -H "Content-Type: application/json" \
     -d "{\"messages\":[{\"role\":\"user\",\"content\":\"I need an assessment\"}]}"
   ```

7. **Submit assignment form**
   - Public API URL: `https://YOUR-SERVICE.onrender.com`
   - Attach `docs/approach.md` (PDF if required)

## Official datasets (included in repo)

- Catalog: `data/shl_product_catalog.json` from  
  https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json
- Eval traces: `GenAI_SampleConversations/` (assignment zip)

## Rebuild data locally (if catalog updates)

```bash
python scripts/scrape_catalog.py
python scripts/build_index.py
python scripts/eval_traces.py
```

## Keep service alive

Render free tier sleeps after inactivity. Ping `/health` every 10–14 minutes during the evaluation window (e.g. UptimeRobot) so automated tests do not hit a dead URL.
