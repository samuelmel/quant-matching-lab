namespace QuantEngine;

public readonly record struct ReplaySummary(
    int EventsProcessed,
    int FeaturesSampled,
    int TotalFills,
    long FinalEquityQuoteRaw,
    int MaxDrawdownBps);

/// <summary>
/// Single-threaded deterministic event loop for both `export-features` and `replay`.
/// Guarantees strict bidirectional causality:
///   1. Market events at exchange time T are drained only after OrderDelayQueue commands with release_ts <= T.
///   2. Feature samples & return events (Ack/Fill/CancelReject) become visible to Strategy at T + feed_latency_ns.
/// </summary>
public sealed class ReplayRunner
{
    private readonly InstrumentConfig _cfg;
    private readonly SimulationConfig _sim;
    private readonly HolidayCalendar _holidays;

    public ReplayRunner(InstrumentConfig cfg, SimulationConfig sim, HolidayCalendar holidays)
    {
        _cfg = cfg;
        _sim = sim;
        _holidays = holidays;
    }

    public List<FeatureRow> ExportFeatures(IReadOnlyList<MarketEvent> events)
    {
        var book = new MarketBookL2(_sim.ShadowTtlNs);
        var extractor = new FeatureExtractor(_cfg, _sim);
        var rows = new List<FeatureRow>();

        foreach (var ev in events)
        {
            long tsVisible = ev.TsExchangeNs + _cfg.FeedLatencyNs;
            if (ev.Priority == MarketEventKind.Derivatives)
            {
                extractor.OnDerivativesUpdate(ev.FundingRateBps, ev.OiDeltaPct);
            }
            else if (ev.Priority == MarketEventKind.Trade)
            {
                extractor.OnTrade(tsVisible, ev.QtyRaw, ev.AggressorSideRaw);
            }
            else
            {
                bool top10Changed = book.ApplyL2Event(ev.L2EventType, ev.Side, ev.PriceRaw, ev.QtyRaw, ev.SequenceId, ev.TsExchangeNs);
                var sampled = extractor.TrySample(book, top10Changed, tsVisible, ev.TsExchangeNs);
                if (sampled.HasValue)
                {
                    rows.Add(sampled.Value);
                }
            }
        }

        return rows;
    }

    public (ReplaySummary Summary, AccountingEngine Accounting) RunReplay(
        IReadOnlyList<MarketEvent> events,
        IInferenceModel model,
        string runId)
    {
        var book = new MarketBookL2(_sim.ShadowTtlNs);
        var botBook = new BotBook(_sim.ParsedQueueCancelPolicy);
        var queues = new DelayQueues(_sim.PrngSeed, _cfg.FeedLatencyNs, _cfg.OrderLatencyNs, _cfg.JitterNs);
        var accounting = new AccountingEngine(_cfg, _sim, runId);
        var risk = new RiskManager(_cfg, _sim, _holidays);
        var extractor = new FeatureExtractor(_cfg, _sim);
        var strategy = new StrategyEngine(_cfg, _sim, _holidays, model);

        var feedFeatureQueue = new PriorityQueue<FeatureRow, (long VisibleTsNs, ulong Seq)>();
        ulong featureSeq = 0;

        long nextEquitySnapTs = long.MinValue;
        int sampledCount = 0;

        foreach (var ev in events)
        {
            long nowExchangeNs = ev.TsExchangeNs;

            // 1. Drain all exchange-side commands due <= nowExchangeNs BEFORE applying event at nowExchangeNs
            DrainDueOrders(nowExchangeNs, queues, book, botBook, accounting, risk);

            // 2. Deliver any return events & delayed feature samples visible to strategy <= nowExchangeNs
            DrainStrategyVisibleEvents(nowExchangeNs, queues, feedFeatureQueue, strategy, risk.KillSwitchTriggered);

            // 3. Apply market event on exchange clock
            if (ev.Priority == MarketEventKind.Derivatives)
            {
                extractor.OnDerivativesUpdate(ev.FundingRateBps, ev.OiDeltaPct);
            }
            else if (ev.Priority == MarketEventKind.Trade)
            {
                long tsVisible = nowExchangeNs + _cfg.FeedLatencyNs;
                extractor.OnTrade(tsVisible, ev.QtyRaw, ev.AggressorSideRaw);

                if (book.Health == BookHealth.Healthy)
                {
                    long lastBidDelta = book.GetLastDeltaTsNs(Side.Bid, ev.PriceRaw);
                    long lastAskDelta = book.GetLastDeltaTsNs(Side.Ask, ev.PriceRaw);
                    var makerFills = botBook.OnMarketTrade(ev.PriceRaw, ev.QtyRaw, nowExchangeNs, lastBidDelta, lastAskDelta);
                    foreach (var mf in makerFills)
                    {
                        long ackVis = queues.ScheduleReturn(
                            ReturnEventKind.Fill,
                            mf.OrderId,
                            mf.Side,
                            mf.PriceRaw,
                            mf.FillQtyRaw,
                            isMaker: true,
                            mf.FullyFilled,
                            mf.TsExecutionNs,
                            mf.Reason);
                        accounting.ApplyFill(
                            mf.OrderId,
                            mf.Side,
                            OrderType.Limit,
                            isMaker: true,
                            mf.PriceRaw,
                            mf.FillQtyRaw,
                            mf.PriceRaw,
                            mf.TsDecisionNs,
                            mf.TsReleaseNs,
                            mf.TsExecutionNs,
                            ackVis,
                            mf.Reason);
                    }
                }
            }
            else
            {
                long oldQty = ev.L2EventType == 3 ? book.GetMarketQty(ev.Side, ev.PriceRaw) : 0;
                bool top10Changed = book.ApplyL2Event(ev.L2EventType, ev.Side, ev.PriceRaw, ev.QtyRaw, ev.SequenceId, nowExchangeNs);

                if (ev.L2EventType == 3 && book.Health == BookHealth.Healthy)
                {
                    botBook.OnMarketDeltaUpdate(ev.Side, ev.PriceRaw, oldQty, ev.QtyRaw);
                }

                if (book.Health == BookHealth.Healthy && book.HasBbo)
                {
                    // Price-Through maker fills
                    var ptFills = botBook.ProcessPriceThrough(book.BestBidPrice, book.BestAskPrice, nowExchangeNs);
                    foreach (var mf in ptFills)
                    {
                        long ackVis = queues.ScheduleReturn(
                            ReturnEventKind.Fill,
                            mf.OrderId,
                            mf.Side,
                            mf.PriceRaw,
                            mf.FillQtyRaw,
                            isMaker: true,
                            mf.FullyFilled,
                            mf.TsExecutionNs,
                            mf.Reason);
                        accounting.ApplyFill(
                            mf.OrderId,
                            mf.Side,
                            OrderType.Limit,
                            isMaker: true,
                            mf.PriceRaw,
                            mf.FillQtyRaw,
                            mf.PriceRaw,
                            mf.TsDecisionNs,
                            mf.TsReleaseNs,
                            mf.TsExecutionNs,
                            ackVis,
                            mf.Reason);
                    }

                    // Mark-to-market periodic snapshot & Kill Switch check
                    long markPrice = (book.BestBidPrice + book.BestAskPrice) / 2;
                    risk.CheckKillSwitch(accounting, markPrice);

                    if (nextEquitySnapTs == long.MinValue)
                        nextEquitySnapTs = nowExchangeNs;

                    if (nowExchangeNs >= nextEquitySnapTs)
                    {
                        accounting.RecordMarkToMarket(nowExchangeNs, markPrice);
                        nextEquitySnapTs = nowExchangeNs + _sim.EquitySnapshotIntervalNs;
                    }

                    // Feature extraction (scheduled for strategy visibility at nowExchangeNs + feed_latency_ns)
                    long tsVisible = nowExchangeNs + _cfg.FeedLatencyNs;
                    var sampled = extractor.TrySample(book, top10Changed, tsVisible, nowExchangeNs);
                    if (sampled.HasValue)
                    {
                        sampledCount++;
                        feedFeatureQueue.Enqueue(sampled.Value, (tsVisible, ++featureSeq));
                    }
                }
            }
        }

        // Flush remaining queued returns / orders at final timestamp + margin
        long finalTs = events.Count > 0 ? events[^1].TsExchangeNs + _cfg.FeedLatencyNs + _cfg.OrderLatencyNs + _cfg.JitterNs + 1_000_000L : 0;
        DrainDueOrders(finalTs, queues, book, botBook, accounting, risk);
        DrainStrategyVisibleEvents(finalTs, queues, feedFeatureQueue, strategy, risk.KillSwitchTriggered);
        if (book.HasBbo)
        {
            accounting.RecordMarkToMarket(finalTs, (book.BestBidPrice + book.BestAskPrice) / 2);
        }

        var summary = new ReplaySummary(
            events.Count,
            sampledCount,
            accounting.Fills.Count,
            (long)accounting.CalcTotalEquityQuoteRaw(book.HasBbo ? (book.BestBidPrice + book.BestAskPrice) / 2 : 0),
            accounting.MaxDrawdownBps);

        return (summary, accounting);
    }

    private void DrainDueOrders(
        long upToTsNs,
        DelayQueues queues,
        MarketBookL2 book,
        BotBook botBook,
        AccountingEngine accounting,
        RiskManager risk)
    {
        while (queues.TryDequeueOrderDue(upToTsNs, out var cmd))
        {
            long execTs = cmd.TsReleaseNs;
            if (cmd.Kind == CommandKind.CancelOrder)
            {
                bool removed = botBook.CancelOrder(cmd.OrderId);
                if (removed)
                {
                    queues.ScheduleReturn(ReturnEventKind.CancelAck, cmd.OrderId, cmd.Side, 0, 0, false, false, execTs, cmd.Reason);
                }
                else
                {
                    queues.ScheduleReturn(ReturnEventKind.CancelReject, cmd.OrderId, cmd.Side, 0, 0, false, false, execTs, cmd.Reason, RejectReason.AlreadyFilled);
                }
                continue;
            }

            // NewOrder
            var reject = risk.ValidateNewOrder(cmd, book, botBook, accounting, execTs);
            if (reject != RejectReason.None)
            {
                queues.ScheduleReturn(ReturnEventKind.OrderReject, cmd.OrderId, cmd.Side, 0, 0, false, false, execTs, cmd.Reason, reject);
                continue;
            }

            long refPrice = cmd.Side == Side.Bid ? book.BestAskPrice : book.BestBidPrice;
            bool crossesSpread = cmd.OrderType == OrderType.Market
                || (cmd.Side == Side.Bid && book.BestAskPrice > 0 && cmd.PriceRaw >= book.BestAskPrice)
                || (cmd.Side == Side.Ask && book.BestBidPrice > 0 && cmd.PriceRaw <= book.BestBidPrice);

            if (crossesSpread)
            {
                long? limitCap = cmd.OrderType == OrderType.Limit ? cmd.PriceRaw : null;
                var takerFills = book.ConsumeTakerLiquidity(cmd.Side, cmd.QtyRaw, limitCap, execTs);
                long filledTotal = 0;

                for (int i = 0; i < takerFills.Count; i++)
                {
                    var (fp, fq) = takerFills[i];
                    filledTotal += fq;
                    bool isLast = (i == takerFills.Count - 1) && (filledTotal == cmd.QtyRaw || cmd.OrderType == OrderType.Market);
                    long ackVis = queues.ScheduleReturn(
                        ReturnEventKind.Fill,
                        cmd.OrderId,
                        cmd.Side,
                        fp,
                        fq,
                        isMaker: false,
                        fullyFilled: isLast,
                        execTs,
                        cmd.Reason);
                    accounting.ApplyFill(
                        cmd.OrderId,
                        cmd.Side,
                        cmd.OrderType,
                        isMaker: false,
                        fp,
                        fq,
                        refPrice,
                        cmd.TsDecisionNs,
                        cmd.TsReleaseNs,
                        execTs,
                        ackVis,
                        cmd.Reason);
                }

                // If Limit order partially filled and still has remaining qty, rest remainder as passive Maker
                long rem = cmd.QtyRaw - filledTotal;
                if (cmd.OrderType == OrderType.Limit && rem > 0)
                {
                    long qtyAhead = book.GetEffectiveQty(cmd.Side, cmd.PriceRaw, execTs);
                    botBook.AddPassiveOrder(cmd.OrderId, cmd.Side, cmd.PriceRaw, rem, qtyAhead, cmd.TsDecisionNs, cmd.TsReleaseNs, cmd.Reason);
                    queues.ScheduleReturn(ReturnEventKind.OrderAck, cmd.OrderId, cmd.Side, cmd.PriceRaw, rem, true, false, execTs, cmd.Reason);
                }
                else if (filledTotal == 0)
                {
                    queues.ScheduleReturn(ReturnEventKind.OrderReject, cmd.OrderId, cmd.Side, 0, 0, false, false, execTs, cmd.Reason, RejectReason.BookDegraded);
                }
            }
            else
            {
                // Passive Maker limit order
                long qtyAhead = book.GetEffectiveQty(cmd.Side, cmd.PriceRaw, execTs);
                botBook.AddPassiveOrder(cmd.OrderId, cmd.Side, cmd.PriceRaw, cmd.QtyRaw, qtyAhead, cmd.TsDecisionNs, cmd.TsReleaseNs, cmd.Reason);
                queues.ScheduleReturn(ReturnEventKind.OrderAck, cmd.OrderId, cmd.Side, cmd.PriceRaw, cmd.QtyRaw, true, false, execTs, cmd.Reason);
            }
        }
    }

    private static void DrainStrategyVisibleEvents(
        long upToTsNs,
        DelayQueues queues,
        PriorityQueue<FeatureRow, (long VisibleTsNs, ulong Seq)> feedFeatureQueue,
        StrategyEngine strategy,
        bool killSwitchTriggered)
    {
        // Interleave return events and feature samples in strict timestamp order
        while (true)
        {
            long? nextRet = queues.PeekNextReturnTs();
            long? nextFeat = feedFeatureQueue.TryPeek(out _, out var fp) ? fp.VisibleTsNs : null;

            bool hasRet = nextRet.HasValue && nextRet.Value <= upToTsNs;
            bool hasFeat = nextFeat.HasValue && nextFeat.Value <= upToTsNs;

            if (!hasRet && !hasFeat) break;

            if (hasRet && (!hasFeat || nextRet!.Value <= nextFeat!.Value))
            {
                if (queues.TryDequeueReturnDue(upToTsNs, out var retEv))
                {
                    strategy.OnReturnEvent(in retEv, queues);
                }
            }
            else
            {
                var feat = feedFeatureQueue.Dequeue();
                strategy.OnFeatureSample(in feat, queues, killSwitchTriggered);
            }
        }
    }
}
