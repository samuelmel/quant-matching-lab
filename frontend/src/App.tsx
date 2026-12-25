import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  CheckCircle2,
  Clock,
  DollarSign,
  Layers,
  Percent,
  RefreshCw,
  ShieldCheck,
  Terminal,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type StrategyKey = "portfolio" | "v1" | "cash_carry" | "cross_sectional";

interface OverviewData {
  strategy: string;
  initial_equity: number;
  current_equity: number;
  total_pnl_usd: number;
  total_return_pct: number;
  daily_pnl_usd: number;
  drawdown_pct: number;
  exposure_pct: number;
  idle_cash_pct: number;
  btc_price: number;
  open_positions_count: number;
  last_sync_utc: string;
  minutes_since_sync: number | null;
  scheduler_running: boolean;
  scheduler_health: string;
  cross_sectional_enabled: boolean;
}

interface EquityPoint {
  ts_utc: string;
  equity: number;
  btc_benchmark: number;
  drawdown_pct: number;
  exposure_pct: number;
}

interface Position {
  strategy: string;
  symbol: string;
  side: string;
  qty: number;
  entry_price: number;
  current_price: number;
  notional: number;
  unrealized_pnl: number;
  unrealized_pnl_pct: number;
  funding_accrued: number;
  stop_price: number;
  opened_at_utc: string;
}

interface Trade {
  id: number;
  ts_utc: string;
  strategy: string;
  symbol: string;
  event: string;
  side: string;
  qty: number;
  price: number;
  notional: number;
  fee_usd: number;
  slippage_usd: number;
  pnl_usd: number;
  note: string;
}

interface LogEntry {
  id: number;
  ts_utc: string;
  level: string;
  strategy: string;
  message: string;
}

const STRATEGIES: { key: StrategyKey; label: string; desc: string }[] = [
  { key: "portfolio", label: "Portfólio Geral", desc: "Consolidado Paper-Live" },
  { key: "v1", label: "v1 Trend 1D", desc: "Spot Long-Only (trail=4.0)" },
  { key: "cash_carry", label: "Cash & Carry", desc: "Delta-Neutro Funding 8H" },
  { key: "cross_sectional", label: "Cross-Sectional L/S", desc: "Market-Neutral (Research Gate)" },
];

const fmtUsd = (v: number, signed = false) => {
  const abs = Math.abs(v).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (signed) return v >= 0 ? `+$${abs}` : `-$${abs}`;
  return v < 0 ? `-$${abs}` : `$${abs}`;
};

const fmtPct = (v: number, signed = false) => {
  const s = Math.abs(v).toFixed(2);
  if (signed) return v >= 0 ? `+${s}%` : `-${s}%`;
  return `${v.toFixed(2)}%`;
};

const fmtShortTime = (iso: string) => {
  if (!iso) return "--";
  return iso.replace("T", " ").replace("Z", " UTC");
};

const fmtChartAxis = (iso: string) => {
  if (!iso || iso.length < 16) return iso;
  return `${iso.slice(5, 10)} ${iso.slice(11, 16)}`;
};

export default function App() {
  const [strategy, setStrategy] = useState<StrategyKey>("portfolio");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [curve, setCurve] = useState<EquityPoint[]>([]);
  const [positions, setPositions] = useState<Position[]>([]);
  const [trades, setTrades] = useState<Trade[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [activeFeedTab, setActiveFeedTab] = useState<"trades" | "logs">("trades");
  const [loading, setLoading] = useState<boolean>(true);
  const [syncing, setSyncing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const fetchAll = useCallback(async (strat: StrategyKey) => {
    try {
      setError(null);
      const [ovRes, eqRes, posRes, trRes, logRes] = await Promise.all([
        fetch(`/api/overview?strategy=${strat}`),
        fetch(`/api/equity-curve?strategy=${strat}&limit=500`),
        fetch(`/api/positions?strategy=${strat}`),
        fetch(`/api/trades?strategy=${strat}&limit=50`),
        fetch(`/api/logs?limit=50`),
      ]);
      if (!ovRes.ok) throw new Error(`HTTP ${ovRes.status}`);
      const [ov, eq, pos, tr, lg] = await Promise.all([
        ovRes.json(),
        eqRes.json(),
        posRes.json(),
        trRes.json(),
        logRes.json(),
      ]);
      setOverview(ov);
      setCurve(eq.points || []);
      setPositions(pos.positions || []);
      setTrades(tr.trades || []);
      setLogs(lg.logs || []);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Erro ao conectar na API");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchAll(strategy);
    const id = setInterval(() => fetchAll(strategy), 30_000);
    return () => clearInterval(id);
  }, [strategy, fetchAll]);

  const handleManualSync = async () => {
    setSyncing(true);
    try {
      const res = await fetch("/api/trigger-sync", { method: "POST" });
      if (!res.ok) throw new Error(`Sync falhou: HTTP ${res.status}`);
      await fetchAll(strategy);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Erro no sync manual");
    } finally {
      setSyncing(false);
    }
  };

  const isHealthy = overview?.scheduler_running && overview?.scheduler_health === "healthy";

  const sideBadge = (side: string) => {
    const s = side.toUpperCase();
    if (s === "LONG") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-400 border border-emerald-500/30">
          <ArrowUpRight className="h-3 w-3" /> LONG
        </span>
      );
    }
    if (s === "SHORT") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-400 border border-rose-500/30">
          <ArrowDownRight className="h-3 w-3" /> SHORT
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-sky-500/15 px-2.5 py-0.5 text-xs font-medium text-sky-400 border border-sky-500/30">
        <ShieldCheck className="h-3 w-3" /> DELTA-NEUTRO
      </span>
    );
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Top Status Header */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-4 flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/15 border border-emerald-500/30 text-emerald-400">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="text-lg font-semibold tracking-tight text-white">
                  Quant Matching Lab
                </h1>
                <span className="rounded-md bg-slate-800 px-2 py-0.5 text-[11px] font-medium uppercase tracking-wider text-slate-300 border border-slate-700">
                  Paper-Live 24/7
                </span>
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium border ${
                    isHealthy
                      ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30"
                      : "bg-rose-500/10 text-rose-400 border-rose-500/30"
                  }`}
                >
                  <span
                    className={`h-2 w-2 rounded-full ${
                      isHealthy ? "bg-emerald-400 animate-pulse" : "bg-rose-500"
                    }`}
                  />
                  {isHealthy ? "Online" : "Degradado"}
                </span>
              </div>
              <p className="text-xs text-slate-400 mt-0.5 flex items-center gap-2">
                <Clock className="h-3.5 w-3.5 text-slate-500" />
                {overview?.last_sync_utc
                  ? `Último sync: ${fmtShortTime(overview.last_sync_utc)} (${overview.minutes_since_sync ?? 0} min atrás)`
                  : "Aguardando primeiro sync com a OKX..."}
                {overview && overview.btc_price > 0 && (
                  <span className="text-slate-500">
                    • BTC Ref:{" "}
                    <span className="text-slate-300 font-mono">
                      ${overview.btc_price.toLocaleString("en-US", { maximumFractionDigits: 2 })}
                    </span>
                  </span>
                )}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Strategy Selector */}
            <div className="inline-flex rounded-xl bg-slate-900 p-1 border border-slate-800">
              {STRATEGIES.map((s) => {
                const active = strategy === s.key;
                const disabledTag =
                  s.key === "cross_sectional" && overview && !overview.cross_sectional_enabled;
                return (
                  <button
                    key={s.key}
                    onClick={() => setStrategy(s.key)}
                    title={s.desc}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                      active
                        ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 shadow-sm"
                        : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/60"
                    }`}
                  >
                    {s.label}
                    {disabledTag && (
                      <span className="ml-1 text-[10px] text-amber-400/80">(Off)</span>
                    )}
                  </button>
                );
              })}
            </div>

            {/* Manual Sync Button */}
            <button
              onClick={handleManualSync}
              disabled={syncing}
              className="inline-flex items-center gap-2 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-50 px-3.5 py-2 text-xs font-medium text-slate-100 border border-slate-700 transition-colors"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${syncing ? "animate-spin text-emerald-400" : ""}`} />
              {syncing ? "Sincronizando..." : "Sync OKX"}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl w-full px-4 sm:px-6 lg:px-8 py-6 space-y-6 flex-1">
        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300 flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* 5 KPI Cards */}
        <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
          <KpiCard
            title="Equity Atual"
            value={overview ? fmtUsd(overview.current_equity) : "--"}
            sub={overview ? `Capital inicial: ${fmtUsd(overview.initial_equity)}` : "Carregando..."}
            icon={<DollarSign className="h-4 w-4 text-emerald-400" />}
          />
          <KpiCard
            title="Retorno Total"
            value={overview ? fmtPct(overview.total_return_pct, true) : "--"}
            sub={overview ? `PnL: ${fmtUsd(overview.total_pnl_usd, true)}` : "--"}
            tone={overview ? (overview.total_pnl_usd >= 0 ? "pos" : "neg") : "neutral"}
            icon={
              overview && overview.total_pnl_usd < 0 ? (
                <TrendingDown className="h-4 w-4 text-rose-400" />
              ) : (
                <TrendingUp className="h-4 w-4 text-emerald-400" />
              )
            }
          />
          <KpiCard
            title="Drawdown Atual"
            value={overview ? fmtPct(-Math.abs(overview.drawdown_pct)) : "--"}
            sub="Pico-a-vale MTM"
            tone={overview && overview.drawdown_pct > 10 ? "neg" : "neutral"}
            icon={<TrendingDown className="h-4 w-4 text-amber-400" />}
          />
          <KpiCard
            title="Exposição / Caixa"
            value={overview ? `${fmtPct(overview.exposure_pct)} / ${fmtPct(overview.idle_cash_pct)}` : "--"}
            sub={overview ? `${overview.open_positions_count} posição(ões) aberta(s)` : "--"}
            icon={<Percent className="h-4 w-4 text-sky-400" />}
          />
          <KpiCard
            title="PnL Último Ciclo"
            value={overview ? fmtUsd(overview.daily_pnl_usd, true) : "--"}
            sub="Variação MTM recente"
            tone={overview ? (overview.daily_pnl_usd >= 0 ? "pos" : "neg") : "neutral"}
            icon={<Layers className="h-4 w-4 text-violet-400" />}
          />
        </section>

        {/* Equity Curve vs BTC Benchmark */}
        <section className="rounded-2xl border border-slate-800/90 bg-slate-900/60 p-5 shadow-lg">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
            <div>
              <h2 className="text-base font-semibold text-white">
                Curva de Equity vs. Benchmark BTC (Base $10,000)
              </h2>
              <p className="text-xs text-slate-400">
                Marcação a mercado contínua via dados públicos da OKX (sem execução real)
              </p>
            </div>
            <div className="text-xs text-slate-400 font-mono">
              {curve.length} snapshot(s)
            </div>
          </div>

          <div className="h-72 w-full">
            {loading ? (
              <div className="h-full flex items-center justify-center text-sm text-slate-500">
                Carregando curva de equity...
              </div>
            ) : curve.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-sm text-slate-500 gap-2">
                <p>Sem snapshots gravados ainda para esta estratégia.</p>
                <button
                  onClick={handleManualSync}
                  className="text-emerald-400 hover:underline text-xs"
                >
                  Clique em Sync OKX para registrar o primeiro ponto
                </button>
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curve} margin={{ top: 10, right: 20, left: 10, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="ts_utc"
                    tickFormatter={fmtChartAxis}
                    stroke="#64748b"
                    fontSize={11}
                    minTickGap={30}
                  />
                  <YAxis
                    stroke="#64748b"
                    fontSize={11}
                    domain={["auto", "auto"]}
                    tickFormatter={(v) => `$${Number(v).toLocaleString("en-US")}`}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "12px",
                      fontSize: "12px",
                    }}
                    labelFormatter={(lbl) => fmtShortTime(String(lbl))}
                    formatter={(val: unknown, name: string) => [
                      fmtUsd(Number(val)),
                      name === "equity" ? "Estratégia" : "BTC Buy & Hold",
                    ]}
                  />
                  <Legend
                    formatter={(val) =>
                      val === "equity" ? "Estratégia ($)" : "BTC Benchmark ($)"
                    }
                  />
                  <Line
                    type="monotone"
                    dataKey="equity"
                    stroke="#10b981"
                    strokeWidth={2.5}
                    dot={curve.length < 25}
                    activeDot={{ r: 5 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="btc_benchmark"
                    stroke="#f59e0b"
                    strokeWidth={1.8}
                    strokeDasharray="5 5"
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </section>

        {/* Open Positions + Activity Feed */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Open Positions Table (2 cols) */}
          <section className="lg:col-span-2 rounded-2xl border border-slate-800/90 bg-slate-900/60 p-5 shadow-lg">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h2 className="text-base font-semibold text-white">Posições Abertas</h2>
                <p className="text-xs text-slate-400">
                  Acompanhamento em tempo real de preço, stop móvel e funding acumulado
                </p>
              </div>
              <span className="rounded-full bg-slate-800 px-2.5 py-1 text-xs font-mono text-slate-300 border border-slate-700">
                {positions.length} aberta(s)
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase tracking-wider">
                    <th className="py-2.5 pr-3">Ativo</th>
                    <th className="py-2.5 px-3">Lado</th>
                    <th className="py-2.5 px-3 text-right">Notional</th>
                    <th className="py-2.5 px-3 text-right">Entrada / Atual</th>
                    <th className="py-2.5 px-3 text-right">Stop / Funding</th>
                    <th className="py-2.5 pl-3 text-right">PnL MTM</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {positions.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="py-10 text-center text-slate-500">
                        Nenhuma posição aberta no momento — capital em caixa USDT.
                      </td>
                    </tr>
                  ) : (
                    positions.map((p) => (
                      <tr key={`${p.strategy}-${p.symbol}`} className="hover:bg-slate-800/30 transition-colors">
                        <td className="py-3 pr-3 font-medium text-white">
                          <div>{p.symbol}</div>
                          <div className="text-[10px] text-slate-500 uppercase">{p.strategy}</div>
                        </td>
                        <td className="py-3 px-3">{sideBadge(p.side)}</td>
                        <td className="py-3 px-3 text-right font-mono text-slate-200">
                          {fmtUsd(p.notional)}
                        </td>
                        <td className="py-3 px-3 text-right font-mono">
                          <div className="text-slate-400">${p.entry_price.toFixed(4)}</div>
                          <div className="text-slate-100">${p.current_price.toFixed(4)}</div>
                        </td>
                        <td className="py-3 px-3 text-right font-mono">
                          {p.stop_price > 0 ? (
                            <span className="text-amber-400">SL ${p.stop_price.toFixed(4)}</span>
                          ) : (
                            <span className="text-sky-400">
                              Fund {fmtUsd(p.funding_accrued, true)}
                            </span>
                          )}
                        </td>
                        <td
                          className={`py-3 pl-3 text-right font-mono font-semibold ${
                            p.unrealized_pnl >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {fmtUsd(p.unrealized_pnl, true)}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>

          {/* Activity Feed: Trades & Scheduler Logs (1 col) */}
          <section className="rounded-2xl border border-slate-800/90 bg-slate-900/60 p-5 shadow-lg flex flex-col">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-base font-semibold text-white flex items-center gap-2">
                <Terminal className="h-4 w-4 text-emerald-400" /> Atividade
              </h2>
              <div className="inline-flex rounded-lg bg-slate-950 p-0.5 border border-slate-800 text-xs">
                <button
                  onClick={() => setActiveFeedTab("trades")}
                  className={`px-2.5 py-1 rounded-md font-medium ${
                    activeFeedTab === "trades"
                      ? "bg-slate-800 text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Trades ({trades.length})
                </button>
                <button
                  onClick={() => setActiveFeedTab("logs")}
                  className={`px-2.5 py-1 rounded-md font-medium ${
                    activeFeedTab === "logs"
                      ? "bg-slate-800 text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Logs ({logs.length})
                </button>
              </div>
            </div>

            <div className="space-y-2.5 overflow-y-auto max-h-80 pr-1">
              {activeFeedTab === "trades" ? (
                trades.length === 0 ? (
                  <p className="text-xs text-slate-500 py-8 text-center">
                    Nenhum trade simulado registrado ainda.
                  </p>
                ) : (
                  trades.map((t) => (
                    <div
                      key={t.id}
                      className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3 text-xs"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-white">
                          {t.event} {t.symbol}
                        </span>
                        <span
                          className={`font-mono font-medium ${
                            t.pnl_usd >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {t.event === "EXIT" || t.event === "CLOSE" ? fmtUsd(t.pnl_usd, true) : fmtUsd(t.notional)}
                        </span>
                      </div>
                      <div className="mt-1 flex items-center justify-between text-[11px] text-slate-400">
                        <span>
                          {t.strategy} • ${t.price.toFixed(4)}
                        </span>
                        <span>{fmtShortTime(t.ts_utc)}</span>
                      </div>
                      {t.note && (
                        <div className="mt-1 text-[11px] text-slate-500">{t.note}</div>
                      )}
                    </div>
                  ))
                )
              ) : logs.length === 0 ? (
                <p className="text-xs text-slate-500 py-8 text-center">Sem logs registrados.</p>
              ) : (
                logs.map((l) => (
                  <div
                    key={l.id}
                    className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-2.5 text-xs"
                  >
                    <div className="flex items-center justify-between text-[10px] mb-1">
                      <span
                        className={`font-semibold uppercase px-1.5 py-0.5 rounded ${
                          l.level === "ERROR"
                            ? "bg-rose-500/20 text-rose-400"
                            : "bg-emerald-500/15 text-emerald-400"
                        }`}
                      >
                        {l.level} • {l.strategy}
                      </span>
                      <span className="text-slate-500 font-mono">{fmtShortTime(l.ts_utc)}</span>
                    </div>
                    <p className="text-slate-300 leading-relaxed">{l.message}</p>
                  </div>
                ))
              )}
            </div>
          </section>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-900 py-4 text-center text-xs text-slate-500">
        <div className="mx-auto max-w-7xl px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
            Modo Paper-Live Seguro — Apenas leitura pública da OKX (zero chaves privadas)
          </span>
          <span>Agendamento UTC: v1 00:02 • Cash &amp; Carry 00:05/08:05/16:05 • MTM 15m</span>
        </div>
      </footer>
    </div>
  );
}

function KpiCard({
  title,
  value,
  sub,
  icon,
  tone = "neutral",
}: {
  title: string;
  value: string;
  sub: string;
  icon: React.ReactNode;
  tone?: "pos" | "neg" | "neutral";
}) {
  const valColor =
    tone === "pos"
      ? "text-emerald-400"
      : tone === "neg"
      ? "text-rose-400"
      : "text-white";

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-slate-900/60 p-4 shadow-md">
      <div className="flex items-center justify-between text-xs font-medium text-slate-400">
        <span>{title}</span>
        {icon}
      </div>
      <div className={`mt-2 text-2xl font-bold tracking-tight font-mono ${valColor}`}>
        {value}
      </div>
      <div className="mt-1 text-xs text-slate-500">{sub}</div>
    </div>
  );
}
