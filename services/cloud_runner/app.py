"""
FastAPI + APScheduler 24/7 Cloud Paper-Live API & Static Frontend Server.

Endpoints:
  GET  /api/overview?strategy=portfolio
  GET  /api/equity-curve?strategy=portfolio
  GET  /api/positions?strategy=portfolio
  GET  /api/trades?strategy=portfolio&limit=50
  GET  /api/logs?limit=50
  POST /api/trigger-sync
"""
from __future__ import annotations

import datetime as dt
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .db import PaperLiveDB
from .engine import PaperLiveEngine

DATA_DIR = Path(os.getenv("PAPER_LIVE_DATA_DIR", "data/cloud_runner"))
FRONTEND_DIST = Path(os.getenv("FRONTEND_DIST_DIR", "frontend/dist"))

db = PaperLiveDB(DATA_DIR / "paper_live.db")
engine = PaperLiveEngine(db)
scheduler = BackgroundScheduler(timezone="UTC")


def _safe_run(fn, label: str) -> None:
    try:
        fn()
    except Exception as e:
        db.set_kv("scheduler_health", f"degraded: {e}")
        db.log("ERROR", "scheduler", f"Erro em {label}: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure at least one initial snapshot exists on fresh boot
    if not db.get_equity_curve("portfolio", limit=1):
        db.log("INFO", "system", "Boot inicial do Cloud Runner 24/7 (Paper-Live, sem chaves reais).")
        if os.getenv("SKIP_BOOT_SYNC", "false").lower() != "true":
            _safe_run(engine.run_mtm_refresh, "boot_mtm_refresh")

    # Schedule automated UTC jobs
    scheduler.add_job(
        lambda: _safe_run(engine.run_v1_daily_cycle, "v1_daily_0002"),
        trigger="cron",
        hour=0,
        minute=2,
        id="v1_daily_cycle",
        replace_existing=True,
    )
    scheduler.add_job(
        lambda: _safe_run(engine.run_cash_carry_8h_cycle, "cash_carry_8h"),
        trigger="cron",
        hour="0,8,16",
        minute=5,
        id="cash_carry_8h_cycle",
        replace_existing=True,
    )
    scheduler.add_job(
        lambda: _safe_run(engine.run_mtm_refresh, "mtm_15m"),
        trigger="interval",
        minutes=15,
        id="mtm_refresh_15m",
        replace_existing=True,
    )
    scheduler.start()
    yield
    scheduler.shutdown(wait=False)


app = FastAPI(title="Quant Matching Lab — 24/7 Paper-Live", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/overview")
def get_overview(strategy: str = Query("portfolio")) -> Dict[str, Any]:
    curve = db.get_equity_curve(strategy, limit=500)
    if curve:
        latest = curve[-1]
        eq = float(latest["total_equity"])
        dd = float(latest["drawdown_pct"])
        exp = float(latest["exposure_pct"])
        idle = float(latest["idle_cash_pct"])
        btc_now = float(latest["btc_price"])
        # Daily PnL vs snapshot ~24h ago (or first snapshot)
        prev_eq = float(curve[-2]["total_equity"]) if len(curve) >= 2 else 10_000.0
    else:
        eq, dd, exp, idle, btc_now, prev_eq = 10_000.0, 0.0, 0.0, 100.0, 0.0, 10_000.0

    last_sync = db.get_kv("last_sync_utc", "")
    mins_ago = None
    if last_sync:
        try:
            t_sync = dt.datetime.strptime(last_sync, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
            mins_ago = max(0, int((dt.datetime.now(dt.timezone.utc) - t_sync).total_seconds() // 60))
        except Exception:
            mins_ago = None

    return {
        "strategy": strategy,
        "initial_equity": 10_000.0,
        "current_equity": round(eq, 2),
        "total_pnl_usd": round(eq - 10_000.0, 2),
        "total_return_pct": round((eq / 10_000.0 - 1.0) * 100.0, 2),
        "daily_pnl_usd": round(eq - prev_eq, 2),
        "drawdown_pct": round(dd, 2),
        "exposure_pct": round(exp, 2),
        "idle_cash_pct": round(idle, 2),
        "btc_price": round(btc_now, 2),
        "open_positions_count": len(db.get_positions(strategy)),
        "last_sync_utc": last_sync,
        "minutes_since_sync": mins_ago,
        "scheduler_running": scheduler.running,
        "scheduler_health": db.get_kv("scheduler_health", "healthy"),
        "cross_sectional_enabled": engine.enable_cross_sectional,
    }


@app.get("/api/equity-curve")
def get_equity_curve(strategy: str = Query("portfolio"), limit: int = Query(500, ge=1, le=5000)) -> Dict[str, Any]:
    rows = db.get_equity_curve(strategy, limit=limit)
    btc_base = float(db.get_kv("btc_base_price", "0") or 0.0)
    if btc_base <= 0 and rows and rows[0]["btc_price"] > 0:
        btc_base = float(rows[0]["btc_price"])

    points = []
    for r in rows:
        btc_eq = (10_000.0 * (float(r["btc_price"]) / btc_base)) if btc_base > 0 and float(r["btc_price"]) > 0 else 10_000.0
        points.append(
            {
                "ts_utc": r["ts_utc"],
                "equity": round(float(r["total_equity"]), 2),
                "btc_benchmark": round(btc_eq, 2),
                "drawdown_pct": round(float(r["drawdown_pct"]), 2),
                "exposure_pct": round(float(r["exposure_pct"]), 2),
            }
        )
    return {"strategy": strategy, "points": points}


@app.get("/api/positions")
def get_positions(strategy: str = Query("portfolio")) -> Dict[str, Any]:
    return {"strategy": strategy, "positions": db.get_positions(strategy)}


@app.get("/api/trades")
def get_trades(strategy: str = Query("portfolio"), limit: int = Query(50, ge=1, le=500)) -> Dict[str, Any]:
    return {"strategy": strategy, "trades": db.get_trades(strategy, limit=limit)}


@app.get("/api/logs")
def get_logs(limit: int = Query(50, ge=1, le=500)) -> Dict[str, Any]:
    return {"logs": db.get_logs(limit=limit)}


@app.post("/api/trigger-sync")
def trigger_sync() -> Dict[str, Any]:
    res = engine.run_mtm_refresh()
    db.log("INFO", "system", f"Sincronizacao manual executada (Portfolio=${res['portfolio_equity']:,.2f}, BTC=${res['btc_price']:,.2f}).")
    return {"status": "ok", **res}


# Serve compiled React frontend statically in production (single-container deploy)
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
