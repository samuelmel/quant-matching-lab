"""Unit & API smoke tests for the 24/7 Cloud Paper-Live Runner."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient


def test_cloud_runner_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SKIP_BOOT_SYNC", "true")
    monkeypatch.setenv("PAPER_LIVE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ENABLE_CROSS_SECTIONAL", "false")

    from services.cloud_runner import app as app_mod
    from services.cloud_runner.db import PaperLiveDB
    from services.cloud_runner.engine import PaperLiveEngine

    # Bind test module to isolated temp SQLite database
    test_db = PaperLiveDB(tmp_path / "test_paper_live.db")
    test_engine = PaperLiveEngine(test_db)
    monkeypatch.setattr(app_mod, "db", test_db)
    monkeypatch.setattr(app_mod, "engine", test_engine)

    # Seed one synthetic snapshot & position to verify serialization
    test_db.set_kv("last_sync_utc", "2026-12-25T17:00:00Z")
    test_db.set_kv("btc_base_price", "90000.0")
    test_db.record_equity_snapshot(
        strategy="portfolio",
        total_equity=10125.50,
        realized_equity=10075.50,
        unrealized_pnl=50.0,
        exposure_pct=25.0,
        btc_price=91000.0,
    )
    test_db.upsert_position(
        {
            "strategy": "v1",
            "symbol": "BTC-USDT",
            "side": "LONG",
            "qty": 0.05,
            "entry_price": 90000.0,
            "current_price": 91000.0,
            "perp_entry_price": 0.0,
            "perp_current_price": 0.0,
            "notional": 4550.0,
            "stop_price": 86000.0,
            "highest_high": 91500.0,
            "unrealized_pnl": 50.0,
            "unrealized_pnl_pct": 1.11,
            "funding_accrued": 0.0,
            "opened_at_utc": "2026-12-25T00:02:00Z",
        }
    )
    test_db.record_trade(
        strategy="v1",
        symbol="BTC-USDT",
        side="LONG",
        event="ENTRY",
        qty=0.05,
        price=90000.0,
        notional=4500.0,
        fee_usd=4.50,
        slippage_usd=2.25,
        pnl_usd=0.0,
        note="Donchian 20D breakout",
    )

    with TestClient(app_mod.app) as client:
        r_ov = client.get("/api/overview?strategy=portfolio")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert ov["current_equity"] == 10125.50
        assert ov["total_pnl_usd"] == 125.50
        assert ov["cross_sectional_enabled"] is False
        assert ov["scheduler_running"] is True

        r_eq = client.get("/api/equity-curve?strategy=portfolio")
        assert r_eq.status_code == 200
        pts = r_eq.json()["points"]
        assert len(pts) == 1
        assert pts[0]["equity"] == 10125.50
        assert pts[0]["btc_benchmark"] > 10000.0

        r_pos = client.get("/api/positions?strategy=portfolio")
        assert r_pos.status_code == 200
        pos = r_pos.json()["positions"]
        assert len(pos) == 1
        assert pos[0]["symbol"] == "BTC-USDT"
        assert pos[0]["side"] == "LONG"

        r_tr = client.get("/api/trades?strategy=portfolio&limit=10")
        assert r_tr.status_code == 200
        assert len(r_tr.json()["trades"]) == 1

        r_lg = client.get("/api/logs?limit=10")
        assert r_lg.status_code == 200
        assert "logs" in r_lg.json()
