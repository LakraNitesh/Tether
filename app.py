"""Tether web server.

Serves the frontend and exposes the research engine as a JSON API.

Run locally:
    uvicorn app:app --reload --port 8000
Then open http://localhost:8000

Set SYNTHETIC=1 to force synthetic data (useful where yfinance is
blocked or rate-limited, e.g. some cloud hosts).
"""

from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.api_adapter import run_research_api

app = FastAPI(title="Tether API")

# CORS: permissive so the frontend can also be hosted separately
# (e.g. Vercel frontend + Render API). Harmless for same-origin setups.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")


class SectorGroup(BaseModel):
    sector: str
    tickers: list[str]


class BacktestRequest(BaseModel):
    universe: list[SectorGroup]
    dateStart: str = "2021-01-04"
    dateEnd: str = "2025-12-31"
    costBps: float = Field(5.0, ge=0, le=100)
    entryZ: float = Field(2.0, gt=0, le=10)
    exitZ: float = Field(0.5, ge=0, le=10)


@app.post("/api/backtest")
def backtest(req: BacktestRequest) -> dict:
    universe = {g.sector: g.tickers for g in req.universe if g.tickers}
    return run_research_api(
        universe=universe,
        date_start=req.dateStart,
        date_end=req.dateEnd,
        cost_bps=req.costBps,
        entry_z=req.entryZ,
        exit_z=req.exitZ,
        synthetic=os.environ.get("SYNTHETIC") == "1",
    )


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


app.mount("/", StaticFiles(directory=WEB_DIR), name="static")
