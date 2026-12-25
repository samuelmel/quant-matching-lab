namespace QuantEngine;

public readonly record struct PendingMakerOrder(
    ulong OrderId,
    Side Side,
    long LimitPriceRaw,
    long QtyRaw,
    long TsDecisionNs,
    long TsReleaseNs,
    long TsExpiresNs,
    ExitReason Reason,
    double Atr12F64);

/// <summary>
/// Rota A Trades-Only Replay Engine (100% real trades, zero synthetic L1 book):
///   - Evaluates Primary Causal Model + Binary Meta-Label ONNX at each DollarBar close
///   - Conservative Trade-Through Maker fill:
///       * Buy Limit fills ONLY when a real market trade prints strictly BELOW limitPrice (trade < limit) within TTL
///       * Sell Limit fills ONLY when a real market trade prints strictly ABOVE limitPrice (trade > limit) within TTL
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

    public TradesOnlyReplayRunner(InstrumentConfig cfg, SimulationConfig sim)
    {
        _cfg = cfg;
        _sim = sim;
        _barCfg = sim.DollarBars;
    }

    /// <summary>
    /// Strict Trade-Through predicate: returns true ONLY if marketTradePrice is strictly better than limitPrice.
    /// (Buy Limit at 100.00 does NOT fill at 100.00; fills at 99.99. Sell Limit at 100.00 fills at 100.01.)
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
        string runId)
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
        int tradesCount = trades.Count;
        int signalsEvaluated = 0;

        for (int tIdx = 0; tIdx < tradesCount; tIdx++)
        {
            var tr = trades[tIdx];
            if (tr.Priority != MarketEventKind.Trade) continue;
            long nowNs = tr.TsExchangeNs;
            long tradePx = tr.PriceRaw;

            // 1. Check pending Maker Entry (Trade-Through or TTL expiry)
            if (pendingEntry.HasValue)
            {
                var pe = pendingEntry.Value;
                if (nowNs >= pe.TsExpiresNs)
                {
                    pendingEntry = null; // Expired without chasing market
                }
                else if (nowNs >= pe.TsReleaseNs && IsTradeThrough(pe.Side, pe.LimitPriceRaw, tradePx))
                {
                    long ackVis = nowNs + _cfg.FeedLatencyNs;
                    accounting.ApplyFill(
                        pe.OrderId, pe.Side, OrderType.Limit, isMaker: true,
                        pe.LimitPriceRaw, pe.QtyRaw, pe.LimitPriceRaw,
                        pe.TsDecisionNs, pe.TsReleaseNs, nowNs, ackVis, ExitReason.Entry);

                    // Compute Triple Barrier TP/SL from bar's ATR_12
                    double rtCostFrac = _cfg.FeeModel == FeeModel.PercentagePpm
                        ? (2.0 * _cfg.TakerFeePpm) / 1_000_000.0
                        : 0.0004;
                    long minTpDelta = (long)Math.Ceiling(pe.LimitPriceRaw * (3.0 * rtCostFrac));
                    long atrRaw = (long)Math.Round(pe.Atr12F64 * _cfg.PriceScale);
                    long tpDelta = Math.Max(minTpDelta, (long)Math.Round(metaModel.Metadata.K1Tp * atrRaw));
                    long slDelta = Math.Max(_cfg.TickSizeRaw * 2, (long)Math.Round(metaModel.Metadata.K2Sl * atrRaw));

                    if (pe.Side == Side.Bid)
                    {
                        tpPriceRaw = pe.LimitPriceRaw + tpDelta;
                        slPriceRaw = Math.Max(_cfg.TickSizeRaw, pe.LimitPriceRaw - slDelta);
                    }
                    else
                    {
                        tpPriceRaw = Math.Max(_cfg.TickSizeRaw, pe.LimitPriceRaw - tpDelta);
                        slPriceRaw = pe.LimitPriceRaw + slDelta;
                    }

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

                // 2a. Stop Loss (immediate Taker Market + slippage)
                bool hitSl = isLong ? (tradePx <= slPriceRaw) : (tradePx >= slPriceRaw);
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
                // 2b. Vertical Timeout passive Maker exit or Taker fallback after 15s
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
                        // Fallback to Taker Market + slippage
                        long fillPx = ApplyTakerSlippage(exitSide, tradePx);
                        accounting.ApplyFill(
                            nextOrderId++, exitSide, OrderType.Market, isMaker: false,
                            fillPx, exitQty, tradePx, ptm.TsDecisionNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs, ExitReason.VerticalTimeout);
                        pendingTimeoutMaker = null;
                        cooldownUntilNs = nowNs + _sim.Execution.CooldownAfterExitNs;
                        CheckKillSwitch(accounting, tradePx, ref killSwitch);
                    }
                }
                // 2c. Take Profit (Trade-Through Maker Limit)
                else if (IsTradeThrough(exitSide, tpPriceRaw, tradePx))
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
                    if (barsHeld >= _barCfg.VerticalBarrierBars && !pendingTimeoutMaker.HasValue)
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

                // Entry evaluation only when flat, no pending entry, not locked, and PrimarySignal != 0
                if (pendingEntry.HasValue || killSwitch || nowNs < cooldownUntilNs) continue;
                if (_sim.Risk.MaxConsecutiveStops > 0 && consecutiveStops >= _sim.Risk.MaxConsecutiveStops) continue;
                if (bar.PrimarySignal == 0) continue;

                signalsEvaluated++;
                double probTp = metaModel.PredictMetaProb(in bar);
                if (probTp < _barCfg.MetaProbThreshold) continue;

                Side entrySide = bar.PrimarySignal > 0 ? Side.Bid : Side.Ask;
                long limitPx = entrySide == Side.Bid
                    ? Math.Max(_cfg.TickSizeRaw, bar.CloseRaw - _cfg.TickSizeRaw)
                    : bar.CloseRaw + _cfg.TickSizeRaw;

                long entryJitter = _cfg.JitterNs > 0 ? rng.NextInt64Inclusive(_cfg.JitterNs) : 0;
                long entryDec = bar.TsVisibleNs;
                long entryRel = entryDec + _cfg.OrderLatencyNs + entryJitter;

                pendingEntry = new PendingMakerOrder(
                    nextOrderId++,
                    entrySide,
                    limitPx,
                    _cfg.OrderQtyRaw,
                    entryDec,
                    entryRel,
                    entryRel + _barCfg.MakerEntryTtlNs,
                    ExitReason.Entry,
                    bar.Atr12F64);
            }
        }

        // Flush final mark-to-market snapshot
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
