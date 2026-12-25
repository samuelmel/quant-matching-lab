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

    public (ReplaySummary Summary, AccountingEngine Accounting) RunDayReplay(
        IReadOnlyList<MarketEvent> trades,
        IReadOnlyList<DollarBarRecord> bars,
        IMetaInferenceModel metaModel,
        string runId,
        IReadOnlyList<FundingPoint>? fundingHistory = null)
    {
        var rng = new DeterministicRng(_sim.PrngSeed);
        var accounting = new AccountingEngine(_cfg, _sim, runId);
        ulong nextOrderId = 1;

        PendingMakerOrder? pendingEntry = null;
        PendingMakerOrder? pendingTimeoutMaker = null;

        long tpPriceRaw = 0;
        long slPriceRaw = 0;
        int barsHeld = 0;
        int consecutiveStops = 0;
        long cooldownUntilNs = 0;
        bool killSwitch = false;

        int barIdx = 0;
        int fundingIdx = 0;
        if (fundingHistory != null && trades.Count > 0)
        {
            long firstTs = trades[0].TsExchangeNs;
            while (fundingIdx < fundingHistory.Count && fundingHistory[fundingIdx].TsEffectiveNs < firstTs)
                fundingIdx++;
        }

        int tradesCount = trades.Count;
        int signalsEvaluated = 0;

        for (int tIdx = 0; tIdx < tradesCount; tIdx++)
        {
            var tr = trades[tIdx];
            if (tr.Priority != MarketEventKind.Trade) continue;
            long nowNs = tr.TsExchangeNs;
            long tradePx = tr.PriceRaw;

            // 0. Apply any 8h Funding Rate settlement crossed at <= nowNs for open positions
            if (fundingHistory != null)
            {
                while (fundingIdx < fundingHistory.Count && fundingHistory[fundingIdx].TsEffectiveNs <= nowNs)
                {
                    if (accounting.NetPositionRaw != 0)
                    {
                        accounting.ApplyFundingSettlement(tradePx, fundingHistory[fundingIdx].FundingRateBps);
                    }
                    fundingIdx++;
                }
            }

            // 1. Check pending Entry (TakerMarket immediate on release OR MakerTradeThrough within TTL)
            if (pendingEntry.HasValue)
            {
                var pe = pendingEntry.Value;
                if (pe.IsTakerMarket)
                {
                    if (nowNs >= pe.TsReleaseNs)
                    {
                        long fillPx = ApplyTakerSlippage(pe.Side, tradePx);
                        long ackVis = nowNs + _cfg.FeedLatencyNs;
                        accounting.ApplyFill(
                            pe.OrderId, pe.Side, OrderType.Market, isMaker: false,
                            fillPx, pe.QtyRaw, tradePx,
                            pe.TsDecisionNs, pe.TsReleaseNs, nowNs, ackVis, ExitReason.Entry);

                        SetupBarriers(fillPx, pe.Side, pe.Atr12F64, metaModel.Metadata, out tpPriceRaw, out slPriceRaw);
                        barsHeld = 0;
                        pendingEntry = null;
                    }
                }
                else if (nowNs >= pe.TsExpiresNs)
                {
                    pendingEntry = null; // Maker entry expired without chasing market
                }
                else if (nowNs >= pe.TsReleaseNs && IsTradeThrough(pe.Side, pe.LimitPriceRaw, tradePx))
                {
                    long ackVis = nowNs + _cfg.FeedLatencyNs;
                    accounting.ApplyFill(
                        pe.OrderId, pe.Side, OrderType.Limit, isMaker: true,
                        pe.LimitPriceRaw, pe.QtyRaw, pe.LimitPriceRaw,
                        pe.TsDecisionNs, pe.TsReleaseNs, nowNs, ackVis, ExitReason.Entry);

                    SetupBarriers(pe.LimitPriceRaw, pe.Side, pe.Atr12F64, metaModel.Metadata, out tpPriceRaw, out slPriceRaw);
                    barsHeld = 0;
                    pendingEntry = null;
                }
            }

            // 2. Check open position exits on every real tick (SL -> Timeout Maker/Fallback -> TP Trade-Through)
            if (accounting.NetPositionRaw != 0)
            {
                bool isLong = accounting.NetPositionRaw > 0;
                Side exitSide = isLong ? Side.Ask : Side.Bid;
                long exitQty = Math.Abs(accounting.NetPositionRaw);

                bool hitSl = slPriceRaw > 0 && (isLong ? (tradePx <= slPriceRaw) : (tradePx >= slPriceRaw));
                if (hitSl)
                {
                    long fillPx = ApplyTakerSlippage(exitSide, tradePx);
                    accounting.ApplyFill(
                        nextOrderId++, exitSide, OrderType.Market, isMaker: false,
                        fillPx, exitQty, tradePx, nowNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs, ExitReason.StopLoss);
                    pendingTimeoutMaker = null;
                    consecutiveStops++;
                    cooldownUntilNs = nowNs + _sim.Execution.CooldownAfterExitNs;
                    CheckKillSwitch(accounting, tradePx, ref killSwitch);
                }
                else if (pendingTimeoutMaker.HasValue)
                {
                    var ptm = pendingTimeoutMaker.Value;
                    if (nowNs >= ptm.TsReleaseNs && IsTradeThrough(ptm.Side, ptm.LimitPriceRaw, tradePx))
                    {
                        accounting.ApplyFill(
                            ptm.OrderId, ptm.Side, OrderType.Limit, isMaker: true,
                            ptm.LimitPriceRaw, ptm.QtyRaw, ptm.LimitPriceRaw,
                            ptm.TsDecisionNs, ptm.TsReleaseNs, nowNs, nowNs + _cfg.FeedLatencyNs, ExitReason.VerticalTimeout);
                        pendingTimeoutMaker = null;
                        cooldownUntilNs = nowNs + _sim.Execution.CooldownAfterExitNs;
                        CheckKillSwitch(accounting, tradePx, ref killSwitch);
                    }
                    else if (nowNs >= ptm.TsExpiresNs)
                    {
                        long fillPx = ApplyTakerSlippage(exitSide, tradePx);
                        accounting.ApplyFill(
                            nextOrderId++, exitSide, OrderType.Market, isMaker: false,
                            fillPx, exitQty, tradePx, ptm.TsDecisionNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs, ExitReason.VerticalTimeout);
                        pendingTimeoutMaker = null;
                        cooldownUntilNs = nowNs + _sim.Execution.CooldownAfterExitNs;
                        CheckKillSwitch(accounting, tradePx, ref killSwitch);
                    }
                }
                else if (tpPriceRaw > 0 && IsTradeThrough(exitSide, tpPriceRaw, tradePx))
                {
                    accounting.ApplyFill(
                        nextOrderId++, exitSide, OrderType.Limit, isMaker: true,
                        tpPriceRaw, exitQty, tpPriceRaw, nowNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs, ExitReason.TakeProfit);
                    consecutiveStops = 0;
                    cooldownUntilNs = nowNs + _sim.Execution.CooldownAfterExitNs;
                    CheckKillSwitch(accounting, tradePx, ref killSwitch);
                }
            }

            // 3. Process any Dollar Bars that closed at or before nowNs
            while (barIdx < bars.Count && bars[barIdx].TsCloseNs <= nowNs)
            {
                var bar = bars[barIdx++];
                accounting.RecordMarkToMarket(bar.TsCloseNs, bar.CloseRaw);
                CheckKillSwitch(accounting, bar.CloseRaw, ref killSwitch);

                if (accounting.NetPositionRaw != 0)
                {
                    barsHeld++;
                    if (barsHeld >= _verticalBars && !pendingTimeoutMaker.HasValue)
                    {
                        bool isLong = accounting.NetPositionRaw > 0;
                        Side exitSide = isLong ? Side.Ask : Side.Bid;
                        long jitter = _cfg.JitterNs > 0 ? rng.NextInt64Inclusive(_cfg.JitterNs) : 0;
                        long tsDec = bar.TsVisibleNs;
                        long tsRel = tsDec + _cfg.OrderLatencyNs + jitter;
                        pendingTimeoutMaker = new PendingMakerOrder(
                            nextOrderId++,
                            exitSide,
                            bar.CloseRaw,
                            Math.Abs(accounting.NetPositionRaw),
                            tsDec,
                            tsRel,
                            tsRel + _barCfg.VerticalMakerFallbackNs,
                            ExitReason.VerticalTimeout,
                            bar.Atr12F64);
                    }
                    continue;
                }

                if (pendingEntry.HasValue || killSwitch || nowNs < cooldownUntilNs) continue;
                if (_sim.Risk.MaxConsecutiveStops > 0 && consecutiveStops >= _sim.Risk.MaxConsecutiveStops) continue;
                if (bar.PrimarySignal == 0) continue;

                signalsEvaluated++;
                double probTp = metaModel.PredictMetaProb(in bar);
                if (probTp < _barCfg.MetaProbThreshold) continue;

                int effectiveSig = _contrarian ? -bar.PrimarySignal : bar.PrimarySignal;
                Side entrySide = effectiveSig > 0 ? Side.Bid : Side.Ask;
                long entryJitter = _cfg.JitterNs > 0 ? rng.NextInt64Inclusive(_cfg.JitterNs) : 0;
                long entryDec = bar.TsVisibleNs;
                long entryRel = entryDec + _cfg.OrderLatencyNs + entryJitter;

                if (_entryMode == EntryExecMode.TakerMarket)
                {
                    pendingEntry = new PendingMakerOrder(
                        nextOrderId++,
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

                    pendingEntry = new PendingMakerOrder(
                        nextOrderId++,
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

        if (tradesCount > 0)
        {
            var last = trades[^1];
            accounting.RecordMarkToMarket(last.TsExchangeNs, last.PriceRaw);
        }

        long finalMark = tradesCount > 0 ? trades[^1].PriceRaw : 0;
        var summary = new ReplaySummary(
            tradesCount,
            signalsEvaluated,
            accounting.Fills.Count,
            (long)accounting.CalcTotalEquityQuoteRaw(finalMark),
            accounting.MaxDrawdownBps);

        return (summary, accounting);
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

    private void CheckKillSwitch(AccountingEngine accounting, long markPx, ref bool killSwitch)
    {
        if (killSwitch) return;
        Int128 eq = accounting.CalcTotalEquityQuoteRaw(markPx);
        if (accounting.PeakEquityQuoteRaw > 0 && eq < accounting.PeakEquityQuoteRaw)
        {
            Int128 ddBps = FixedPoint.DivCeil((accounting.PeakEquityQuoteRaw - eq) * 10_000, accounting.PeakEquityQuoteRaw);
            if (ddBps >= _sim.Risk.MaxDailyDrawdownBps)
                killSwitch = true;
        }
    }
}
