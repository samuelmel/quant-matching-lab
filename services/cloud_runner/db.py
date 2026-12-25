"""SQLite persistence layer for 24/7 Cloud Paper-Live Runner."""
from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS equity_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    strategy TEXT NOT NULL,
    total_equity REAL NOT NULL,
    realized_equity REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    drawdown_pct REAL NOT NULL,
    exposure_pct REAL NOT NULL,
    idle_cash_pct REAL NOT NULL,
    btc_price REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_eq_strat_ts ON equity_snapshots(strategy, ts_utc);

CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty REAL NOT NULL,
    entry_price REAL NOT NULL,
    current_price REAL NOT NULL,
    perp_entry_price REAL NOT NULL DEFAULT 0.0,
    perp_current_price REAL NOT NULL DEFAULT 0.0,
    notional REAL NOT NULL,
    stop_price REAL NOT NULL DEFAULT 0.0,
    highest_high REAL NOT NULL DEFAULT 0.0,
    unrealized_pnl REAL NOT NULL DEFAULT 0.0,
    unrealized_pnl_pct REAL NOT NULL DEFAULT 0.0,
    funding_accrued REAL NOT NULL DEFAULT 0.0,
    opened_at_utc TEXT NOT NULL,
    UNIQUE(strategy, symbol)
);

CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    event TEXT NOT NULL,
    qty REAL NOT NULL,
    price REAL NOT NULL,
    notional REAL NOT NULL,
    fee_usd REAL NOT NULL DEFAULT 0.0,
    slippage_usd REAL NOT NULL DEFAULT 0.0,
    pnl_usd REAL NOT NULL DEFAULT 0.0,
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_trades_strat_ts ON trades(strategy, ts_utc DESC);

CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    level TEXT NOT NULL,
    strategy TEXT NOT NULL,
    message TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS state_kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class PaperLiveDB:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._conn() as con:
            con.executescript(SCHEMA_SQL)
            # Initialize default cash balances if fresh DB
            for strat in ("v1", "cash_carry", "cross_sectional", "portfolio"):
                con.execute(
                    "INSERT OR IGNORE INTO state_kv(key, value) VALUES (?, ?)",
                    (f"realized_equity:{strat}", "10000.0"),
                )
                con.execute(
                    "INSERT OR IGNORE INTO state_kv(key, value) VALUES (?, ?)",
                    (f"peak_equity:{strat}", "10000.0"),
                )

    def get_kv(self, key: str, default: str = "") -> str:
        with self._conn() as con:
            row = con.execute("SELECT value FROM state_kv WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_kv(self, key: str, value: str) -> None:
        with self._conn() as con:
            con.execute(
                "INSERT INTO state_kv(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )

    def log(self, level: str, strategy: str, message: str) -> None:
        now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._conn() as con:
            con.execute(
                "INSERT INTO logs(ts_utc, level, strategy, message) VALUES (?, ?, ?, ?)",
                (now, level, strategy, message),
            )

    def record_trade(
        self,
        strategy: str,
        symbol: str,
        side: str,
        event: str,
        qty: float,
        price: float,
        notional: float,
        fee_usd: float,
        slippage_usd: float,
        pnl_usd: float,
        note: str = "",
    ) -> None:
        now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO trades(ts_utc, strategy, symbol, side, event, qty, price, notional, fee_usd, slippage_usd, pnl_usd, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, strategy, symbol, side, event, qty, price, notional, fee_usd, slippage_usd, pnl_usd, note),
            )

    def upsert_position(self, pos: Dict[str, Any]) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO positions(
                    strategy, symbol, side, qty, entry_price, current_price,
                    perp_entry_price, perp_current_price, notional, stop_price, highest_high,
                    unrealized_pnl, unrealized_pnl_pct, funding_accrued, opened_at_utc
                )
                VALUES (
                    :strategy, :symbol, :side, :qty, :entry_price, :current_price,
                    :perp_entry_price, :perp_current_price, :notional, :stop_price, :highest_high,
                    :unrealized_pnl, :unrealized_pnl_pct, :funding_accrued, :opened_at_utc
                )
                ON CONFLICT(strategy, symbol) DO UPDATE SET
                    side=excluded.side,
                    qty=excluded.qty,
                    entry_price=excluded.entry_price,
                    current_price=excluded.current_price,
                    perp_entry_price=excluded.perp_entry_price,
                    perp_current_price=excluded.perp_current_price,
                    notional=excluded.notional,
                    stop_price=excluded.stop_price,
                    highest_high=excluded.highest_high,
                    unrealized_pnl=excluded.unrealized_pnl,
                    unrealized_pnl_pct=excluded.unrealized_pnl_pct,
                    funding_accrued=excluded.funding_accrued
                """,
                pos,
            )

    def delete_position(self, strategy: str, symbol: str) -> None:
        with self._conn() as con:
            con.execute("DELETE FROM positions WHERE strategy = ? AND symbol = ?", (strategy, symbol))

    def get_positions(self, strategy: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._conn() as con:
            if strategy and strategy != "portfolio":
                rows = con.execute("SELECT * FROM positions WHERE strategy = ? ORDER BY opened_at_utc DESC", (strategy,)).fetchall()
            else:
                rows = con.execute("SELECT * FROM positions ORDER BY strategy, opened_at_utc DESC").fetchall()
            return [dict(r) for r in rows]

    def record_equity_snapshot(
        self,
        strategy: str,
        total_equity: float,
        realized_equity: float,
        unrealized_pnl: float,
        exposure_pct: float,
        btc_price: float,
    ) -> None:
        peak = max(float(self.get_kv(f"peak_equity:{strategy}", "10000.0")), total_equity)
        self.set_kv(f"peak_equity:{strategy}", f"{peak:.6f}")
        dd_pct = 100.0 * max(0.0, peak - total_equity) / peak if peak > 0 else 0.0
        idle_pct = max(0.0, 100.0 - exposure_pct)
        now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO equity_snapshots(
                    ts_utc, strategy, total_equity, realized_equity, unrealized_pnl,
                    drawdown_pct, exposure_pct, idle_cash_pct, btc_price
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, strategy, total_equity, realized_equity, unrealized_pnl, dd_pct, exposure_pct, idle_pct, btc_price),
            )

    def get_equity_curve(self, strategy: str = "portfolio", limit: int = 1000) -> List[Dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT ts_utc, total_equity, realized_equity, unrealized_pnl, drawdown_pct, exposure_pct, idle_cash_pct, btc_price
                FROM equity_snapshots
                WHERE strategy = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (strategy, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def get_trades(self, strategy: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as con:
            if strategy and strategy != "portfolio":
                rows = con.execute(
                    "SELECT * FROM trades WHERE strategy = ? ORDER BY id DESC LIMIT ?", (strategy, limit)
                ).fetchall()
            else:
                rows = con.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def get_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]
