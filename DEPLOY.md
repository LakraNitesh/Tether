# Deploying Tether

## 1. Run locally (do this first)

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Open http://localhost:8000 — click **Run Backtest**. The first real-data run
downloads ~20 tickers from Yahoo Finance and takes 20-60 seconds; results are
cached in `data_cache/` so later runs with the same dates are fast.

If yfinance is blocked or rate-limited on your network, force synthetic mode:

```bash
SYNTHETIC=1 uvicorn app:app --port 8000
```

## 2. Deploy to Render (free tier, simplest)

1. Push the project to a GitHub repo.
2. On https://render.com → New → Web Service → connect the repo.
3. Settings:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Instance type:** Free
4. Deploy. You get a public URL like `https://tether.onrender.com`.

Railway, Fly.io, and Heroku all work the same way (the `Procfile` covers
Heroku-style hosts). The app is a single service — frontend and API together —
so there's no CORS or multi-deploy complexity.

## 3. The data problem on cloud hosts (read this)

Yahoo Finance aggressively rate-limits requests from cloud-provider IPs, so
`yfinance` often fails on Render/Railway even though it works on your laptop.
Two honest options:

**Option A — ship a data snapshot (recommended).** Run the app locally once so
`data_cache/` is populated, remove `data_cache/` from `.gitignore`, and commit
the CSV. The deployed app serves cached data instantly and never calls Yahoo.
Add a line to the site/README noting the data's as-of date.

**Option B — synthetic demo mode.** Set the environment variable `SYNTHETIC=1`
on the host. The site stays fully interactive with clearly-labeled synthetic
tickers (SYN_X, SYN_Y, RW_*). Good as a public demo with a link to the repo
for the real-data version.

The backend also auto-falls back to synthetic data if a live download fails
(the response's `dataSource` field says which source was used).

## 4. Free-tier behavior

Render's free tier sleeps after ~15 minutes idle; the first visit after that
takes ~30-60s to wake. Fine for a portfolio project — mention it on your
resume/README ("may take a minute to cold-start") or pay ~$7/mo to keep it warm.

## 5. Renaming

The name only appears in `web/index.html` (page title, nav, hero) and
`app.py` (FastAPI title). Find-and-replace "Tether" when you pick a name.
