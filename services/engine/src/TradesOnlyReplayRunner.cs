namespace QuantEngine;

public enum EntryExecMode : byte
{
    MakerTradeThrough = 0,
    TakerMarket = 1
}

public sealed class BypassMetaModel : IMetaInferenceModel
{
    public ModelMetadata Metadata { get; }
    public BypassMetaModel(double k1Tp = 2.0, double k2Sl = 1.0)
    {
        Metadata = new ModelMetadata { K1Tp = k1Tp, K2Sl = k2Sl, Classes = new() { 0, 1 } };
    }
    public double PredictMetaProb(in DollarBarRecord bar) => 1.0;
    public void Dispose() { }
}

public readonly record struct PendingMakerOrder(
    ulong OrderId,
    Side Side,
    long LimitPriceRaw,
    long QtyRaw,
    long TsDecisionNs,
    long TsReleaseNs,
    long TsExpiresNs,
    ExitReason Reason,
    double Atr12F64,
    bool IsTakerMarket = false);

/// <summary>
/// Rota A Trades-Only Replay Engine (100% real trades, zero synthetic L1 book):
///   - Evaluates Primary Causal Model (+ optional Binary Meta-Label ONNX, or BypassMetaModel)
///   - Entry Modes:
///       * MakerTradeThrough: Buy Limit fills ONLY on strict trade < limit within TTL; Sell Limit ONLY on trade > limit
///       * TakerMarket: fills immediately on first real trade >= ts_release + taker_slippage_bps (zero adverse selection!)
///   - Exits:
///       * TP: Limit Maker (Trade-Through)
///       * SL: Taker Market at next real trade price + taker_slippage_bps
///       * VERTICAL_TIMEOUT (after vertical_barrier_bars): Maker Limit for vertical_maker_fallback_s, then Taker Market fallback
/// </summary>
public sealed class TradesOnlyReplayRunner
{
    private readonly InstrumentConfig _cfg;
    private readonly SimulationConfig _sim;
    private readonly DollarBarsConfig _barCfg;
    private readonly EntryExecMode _entryMode;
    private readonly bool _contrarian;
    private readonly int _verticalBars;

    public TradesOnlyReplayRunner(
        InstrumentConfig cfg,
        SimulationConfig sim,
        EntryExecMode entryMode = EntryExecMode.MakerTradeThrough,
        bool contrarian = false,
        int? verticalBarsOverride = null)
    {
        _cfg = cfg;
        _sim = sim;
        _barCfg = sim.DollarBars;
        _entryMode = entryMode;
        _contrarian = contrarian;
        _verticalBars = verticalBarsOverride ?? sim.DollarBars.VerticalBarrierBars;
    }

    /// <summary>
    /// Strict Trade-Through predicate: returns true ONLY if marketTradePrice is strictly better than limitPrice.
    /// </summary>
    public static bool IsTradeThrough(Side orderSide, long limitPriceRaw, long marketTradePriceRaw)
    {
        return orderSide == Side.Bid
            ? marketTradePriceRaw < limitPriceRaw
            : marketTradePriceRaw > limitPriceRaw;
    }

    public long ApplyTakerSlippage(Side orderSide, long refTradePriceRaw)
    {
        long slipRaw = (long)Math.Ceiling((double)refTradePriceRaw * _barCfg.TakerSlippageBps / 10_000.0);
        if (slipRaw < _cfg.TickSizeRaw) slipRaw = _cfg.TickSizeRaw;
        return orderSide == Side.Bid ? refTradePriceRaw + slipRaw : Math.Max(_cfg.TickSizeRaw, refTradePriceRaw - slipRaw);
    }

    /// <summary>
    /// Stateful continuous multi-day replay session. Keeps AccountingEngine, DeterministicRng,
    /// open positions, barriers, pending orders, and barsHeld intact across midnight UTC / local day boundaries.
    /// Resets ONLY daily_starting_equity and consecutive_stops_today on local trading day rollover.
    /// </summary>
    public sealed class ReplaySession
    {
        private readonly TradesOnlyReplayRunner _runner;
        private readonly InstrumentConfig _cfg;
        private readonly SimulationConfig _sim;
        private readonly DollarBarsConfig _barCfg;
        private readonly IMetaInferenceModel _metaModel;
        private readonly IReadOnlyList<FundingPoint>? _fundingHistory;
        private readonly DeterministicRng _rng;

        public AccountingEngine Accounting { get; }
        public int EventsProcessed { get; private set; }
        public int SignalsEvaluated { get; private set; }

        private ulong _nextOrderId = 1;
        private PendingMakerOrder? _pendingEntry;
        private PendingMakerOrder? _pendingTimeoutMaker;
        private long _tpPriceRaw;
        private long _slPriceRaw;
        private int _barsHeld;
        private int _consecutiveStops;
        private long _cooldownUntilNs;
        private bool _killSwitch;
        private int _fundingIdx;
        private bool _fundingInitialized;
        private DateOnly? _currentLocalDay;
        private long _lastTsNs;
        private long _lastMarkPx;

        public ReplaySession(
            TradesOnlyReplayRunner runner,
            IMetaInferenceModel metaModel,
            string runId,
            IReadOnlyList<FundingPoint>? fundingHistory = null)
        {
            _runner = runner;
            _cfg = runner._cfg;
            _sim = runner._sim;
            _barCfg = runner._barCfg;
            _metaModel = metaModel;
            _fundingHistory = fundingHistory;
            _rng = new DeterministicRng(_sim.PrngSeed);
            Accounting = new AccountingEngine(_cfg, _sim, runId);
        }

        public void ProcessDay(IReadOnlyList<MarketEvent> trades, IReadOnlyList<DollarBarRecord> bars)
        {
            int tradesCount = trades.Count;
            if (!_fundingInitialized && _fundingHistory != null && tradesCount > 0)
            {
                long firstTs = trades[0].TsExchangeNs;
                while (_fundingIdx < _fundingHistory.Count && _fundingHistory[_fundingIdx].TsEffectiveNs < firstTs)
                    _fundingIdx++;
                _fundingInitialized = true;
            }

            int barIdx = 0;
            for (int tIdx = 0; tIdx < tradesCount; tIdx++)
            {
                var tr = trades[tIdx];
                if (tr.Priority != MarketEventKind.Trade) continue;
                long nowNs = tr.TsExchangeNs;
                long tradePx = tr.PriceRaw;
                _lastTsNs = nowNs;
                _lastMarkPx = tradePx;
                EventsProcessed++;

                // Local trading day rollover: reset ONLY daily risk baselines (never position or pending orders)
                DateOnly localDay = GetLocalDate(nowNs, _cfg.TimeZone);
                if (!_currentLocalDay.HasValue)
                {
                    _currentLocalDay = localDay;
                }
                else if (localDay != _currentLocalDay.Value)
                {
                    _currentLocalDay = localDay;
                    Accounting.ResetDailyRiskBaseline(tradePx);
                    _consecutiveStops = 0;
                    _killSwitch = false;
                }

                // 0. Apply any 8h Funding Rate settlement crossed at <= nowNs for open positions
                if (_fundingHistory != null)
                {
                    while (_fundingIdx < _fundingHistory.Count && _fundingHistory[_fundingIdx].TsEffectiveNs <= nowNs)
                    {
                        if (Accounting.NetPositionRaw != 0)
                        {
                            Accounting.ApplyFundingSettlement(tradePx, _fundingHistory[_fundingIdx].FundingRateBps);
                        }
                        _fundingIdx++;
                    }
                }

                // 1. Check pending Entry (TakerMarket immediate on release OR MakerTradeThrough within TTL)
                if (_pendingEntry.HasValue)
                {
                    var pe = _pendingEntry.Value;
                    if (pe.IsTakerMarket)
                    {
                        if (nowNs >= pe.TsReleaseNs)
                        {
                            long fillPx = _runner.ApplyTakerSlippage(pe.Side, tradePx);
                            long ackVis = nowNs + _cfg.FeedLatencyNs;
                            Accounting.ApplyFill(
                                pe.OrderId, pe.Side, OrderType.Market, isMaker: false,
                                fillPx, pe.QtyRaw, tradePx,
                                pe.TsDecisionNs, pe.TsReleaseNs, nowNs, ackVis, ExitReason.Entry);

                            _runner.SetupBarriers(fillPx, pe.Side, pe.Atr12F64, _metaModel.Metadata, out _tpPriceRaw, out _slPriceRaw);
                            _barsHeld = 0;
                            _pendingEntry = null;
                        }
                    }
                    else if (nowNs >= pe.TsExpiresNs)
                    {
                        _pendingEntry = null; // Maker entry expired without chasing market
                    }
                    else if (nowNs >= pe.TsReleaseNs && IsTradeThrough(pe.Side, pe.LimitPriceRaw, tradePx))
                    {
                        long ackVis = nowNs + _cfg.FeedLatencyNs;
                        Accounting.ApplyFill(
                            pe.OrderId, pe.Side, OrderType.Limit, isMaker: true,
                            pe.LimitPriceRaw, pe.QtyRaw, pe.LimitPriceRaw,
                            pe.TsDecisionNs, pe.TsReleaseNs, nowNs, ackVis, ExitReason.Entry);

                        _runner.SetupBarriers(pe.LimitPriceRaw, pe.Side, pe.Atr12F64, _metaModel.Metadata, out _tpPriceRaw, out _slPriceRaw);
                        _barsHeld = 0;
                        _pendingEntry = null;
                    }
                }

                // 2. Check open position exits on every real tick (SL -> Timeout Maker/Fallback -> TP Trade-Through)
                if (Accounting.NetPositionRaw != 0)
                {
                    bool isLong = Accounting.NetPositionRaw > 0;
                    Side exitSide = isLong ? Side.Ask : Side.Bid;
                    long exitQty = Math.Abs(Accounting.NetPositionRaw);

                    bool hitSl = _slPriceRaw > 0 && (isLong ? (tradePx <= _slPriceRaw) : (tradePx >= _slPriceRaw));
                    if (hitSl)
                    {
                        long fillPx = _runner.ApplyTakerSlippage(exitSide, tradePx);
                        Accounting.ApplyFill(
                            _nextOrderId++, exitSide, OrderType.Market, isMaker: false,
                            fillPx, exitQty, tradePx, nowNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs, ExitReason.StopLoss);
                        _pendingTimeoutMaker = null;
                        _consecutiveStops++;
                        _cooldownUntilNs = nowNs + _sim.Execution.CooldownAfterExitNs;
                        _runner.CheckDailyKillSwitch(Accounting, tradePx, ref _killSwitch);
                    }
                    else if (_pendingTimeoutMaker.HasValue)
                    {
                        var ptm = _pendingTimeoutMaker.Value;
                        if (nowNs >= ptm.TsReleaseNs && IsTradeThrough(ptm.Side, ptm.LimitPriceRaw, tradePx))
                        {
                            Accounting.ApplyFill(
                                ptm.OrderId, ptm.Side, OrderType.Limit, isMaker: true,
                                ptm.LimitPriceRaw, ptm.QtyRaw, ptm.LimitPriceRaw,
                                ptm.TsDecisionNs, ptm.TsReleaseNs, nowNs, nowNs + _cfg.FeedLatencyNs, ExitReason.VerticalTimeout);
                            _pendingTimeoutMaker = null;
                            _cooldownUntilNs = nowNs + _sim.Execution.CooldownAfterExitNs;
                            _runner.CheckDailyKillSwitch(Accounting, tradePx, ref _killSwitch);
                        }
                        else if (nowNs >= ptm.TsExpiresNs)
                        {
                            long fillPx = _runner.ApplyTakerSlippage(exitSide, tradePx);
                            Accounting.ApplyFill(
                                _nextOrderId++, exitSide, OrderType.Market, isMaker: false,
                                fillPx, exitQty, tradePx, ptm.TsDecisionNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs, ExitReason.VerticalTimeout);
                            _pendingTimeoutMaker = null;
                            _cooldownUntilNs = nowNs + _sim.Execution.CooldownAfterExitNs;
                            _runner.CheckDailyKillSwitch(Accounting, tradePx, ref _killSwitch);
                        }
                    }
                    else if (_tpPriceRaw > 0 && IsTradeThrough(exitSide, _tpPriceRaw, tradePx))
                    {
                        Accounting.ApplyFill(
                            _nextOrderId++, exitSide, OrderType.Limit, isMaker: true,
                            _tpPriceRaw, exitQty, _tpPriceRaw, nowNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs, ExitReason.TakeProfit);
                        _consecutiveStops = 0;
                        _cooldownUntilNs = nowNs + _sim.Execution.CooldownAfterExitNs;
                        _runner.CheckDailyKillSwitch(Accounting, tradePx, ref _killSwitch);
                    }
                }

                // 3. Process any Dollar Bars that closed at or before nowNs
                while (barIdx < bars.Count && bars[barIdx].TsCloseNs <= nowNs)
                {
                    var bar = bars[barIdx++];
                    Accounting.RecordMarkToMarket(bar.TsCloseNs, bar.CloseRaw);
                    _runner.CheckDailyKillSwitch(Accounting, bar.CloseRaw, ref _killSwitch);

                    if (Accounting.NetPositionRaw != 0)
                    {
                        _barsHeld++;
                        if (_barsHeld >= _runner._verticalBars && !_pendingTimeoutMaker.HasValue)
                        {
                            bool isLong = Accounting.NetPositionRaw > 0;
                            Side exitSide = isLong ? Side.Ask : Side.Bid;
                            long jitter = _cfg.JitterNs > 0 ? _rng.NextInt64Inclusive(_cfg.JitterNs) : 0;
                            long tsDec = bar.TsVisibleNs;
                            long tsRel = tsDec + _cfg.OrderLatencyNs + jitter;
                            _pendingTimeoutMaker = new PendingMakerOrder(
                                _nextOrderId++,
                                exitSide,
                                bar.CloseRaw,
                                Math.Abs(Accounting.NetPositionRaw),
                                tsDec,
                                tsRel,
                                tsRel + _barCfg.VerticalMakerFallbackNs,
                                ExitReason.VerticalTimeout,
                                bar.Atr12F64);
                        }
                        continue;
                    }

                    if (_pendingEntry.HasValue || _killSwitch || nowNs < _cooldownUntilNs) continue;
                    if (_sim.Risk.MaxConsecutiveStops > 0 && _consecutiveStops >= _sim.Risk.MaxConsecutiveStops) continue;
                    if (bar.PrimarySignal == 0) continue;

                    SignalsEvaluated++;
                    double probTp = _metaModel.PredictMetaProb(in bar);
                    if (probTp < _barCfg.MetaProbThreshold) continue;

                    int effectiveSig = _runner._contrarian ? -bar.PrimarySignal : bar.PrimarySignal;
                    Side entrySide = effectiveSig > 0 ? Side.Bid : Side.Ask;
                    long entryJitter = _cfg.JitterNs > 0 ? _rng.NextInt64Inclusive(_cfg.JitterNs) : 0;
                    long entryDec = bar.TsVisibleNs;
                    long entryRel = entryDec + _cfg.OrderLatencyNs + entryJitter;

                    if (_runner._entryMode == EntryExecMode.TakerMarket)
                    {
                        _pendingEntry = new PendingMakerOrder(
                            _nextOrderId++,
                            entrySide,
                            bar.CloseRaw,
                            _cfg.OrderQtyRaw,
                            entryDec,
                            entryRel,
                            long.MaxValue,
                            ExitReason.Entry,
                            bar.Atr12F64,
                            IsTakerMarket: true);
                    }
                    else
                    {
                        long limitPx = entrySide == Side.Bid
                            ? Math.Max(_cfg.TickSizeRaw, bar.CloseRaw - _cfg.TickSizeRaw)
                            : bar.CloseRaw + _cfg.TickSizeRaw;

                        _pendingEntry = new PendingMakerOrder(
                            _nextOrderId++,
                            entrySide,
                            limitPx,
                            _cfg.OrderQtyRaw,
                            entryDec,
                            entryRel,
                            entryRel + _barCfg.MakerEntryTtlNs,
                            ExitReason.Entry,
                            bar.Atr12F64,
                            IsTakerMarket: false);
                    }
                }
            }
        }

        public ReplaySummary FinalizeSession()
        {
            if (EventsProcessed > 0 && _lastMarkPx > 0)
            {
                Accounting.RecordMarkToMarket(_lastTsNs, _lastMarkPx);
            }

            return new ReplaySummary(
                EventsProcessed,
                SignalsEvaluated,
                Accounting.Fills.Count,
                (long)Accounting.CalcTotalEquityQuoteRaw(_lastMarkPx),
                Accounting.MaxDrawdownBps);
        }

        private static DateOnly GetLocalDate(long tsNs, TimeZoneInfo tz)
        {
            long ms = tsNs / 1_000_000L;
            var utc = DateTimeOffset.FromUnixTimeMilliseconds(ms).UtcDateTime;
            var local = TimeZoneInfo.ConvertTimeFromUtc(utc, tz);
            return DateOnly.FromDateTime(local);
        }
    }

    public ReplaySession CreateSession(
        IMetaInferenceModel metaModel,
        string runId,
        IReadOnlyList<FundingPoint>? fundingHistory = null)
        => new ReplaySession(this, metaModel, runId, fundingHistory);

    public (ReplaySummary Summary, AccountingEngine Accounting) RunMultiDayReplay(
        IReadOnlyList<(IReadOnlyList<MarketEvent> Trades, IReadOnlyList<DollarBarRecord> Bars)> days,
        IMetaInferenceModel metaModel,
        string runId,
        IReadOnlyList<FundingPoint>? fundingHistory = null)
    {
        var session = CreateSession(metaModel, runId, fundingHistory);
        foreach (var (trades, bars) in days)
        {
            session.ProcessDay(trades, bars);
        }
        return (session.FinalizeSession(), session.Accounting);
    }

    public (ReplaySummary Summary, AccountingEngine Accounting) RunDayReplay(
        IReadOnlyList<MarketEvent> trades,
        IReadOnlyList<DollarBarRecord> bars,
        IMetaInferenceModel metaModel,
        string runId,
        IReadOnlyList<FundingPoint>? fundingHistory = null)
    {
        var session = CreateSession(metaModel, runId, fundingHistory);
        session.ProcessDay(trades, bars);
        return (session.FinalizeSession(), session.Accounting);
    }

    private void SetupBarriers(long entryPx, Side entrySide, double atr12F64, ModelMetadata meta, out long tpPriceRaw, out long slPriceRaw)
    {
        double rtCostFrac = _cfg.FeeModel == FeeModel.PercentagePpm
            ? (2.0 * _cfg.TakerFeePpm) / 1_000_000.0
            : 0.0004;
        long minTpDelta = (long)Math.Ceiling(entryPx * (3.0 * rtCostFrac));
        long atrRaw = (long)Math.Round(atr12F64 * _cfg.PriceScale);

        if (meta.K1Tp > 0)
        {
            long tpDelta = Math.Max(minTpDelta, (long)Math.Round(meta.K1Tp * atrRaw));
            tpPriceRaw = entrySide == Side.Bid ? entryPx + tpDelta : Math.Max(_cfg.TickSizeRaw, entryPx - tpDelta);
        }
        else
        {
            tpPriceRaw = 0;
        }

        if (meta.K2Sl > 0)
        {
            long slDelta = Math.Max(_cfg.TickSizeRaw * 2, (long)Math.Round(meta.K2Sl * atrRaw));
            slPriceRaw = entrySide == Side.Bid ? Math.Max(_cfg.TickSizeRaw, entryPx - slDelta) : entryPx + slDelta;
        }
        else
        {
            slPriceRaw = 0;
        }
    }

    private void CheckDailyKillSwitch(AccountingEngine accounting, long markPx, ref bool killSwitch)
    {
        if (killSwitch) return;
        Int128 eq = accounting.CalcTotalEquityQuoteRaw(markPx);
        Int128 baseline = accounting.DailyStartingEquityQuoteRaw;
        if (baseline > 0 && eq < baseline)
        {
            Int128 ddBps = FixedPoint.DivCeil((baseline - eq) * 10_000, baseline);
            if (ddBps >= _sim.Risk.MaxDailyDrawdownBps)
                killSwitch = true;
        }
    }
}
