using System.Globalization;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;

namespace QuantEngine;

/// <summary>
/// Production-hardened 24h-72h Live Paper Trading (Shadow Mode) connected to OKX v5 public WebSocket:
///   - Subscribes to books (400-level L2), trades, funding-rate, and open-interest
///   - Automatic reconnection with exponential backoff (1s -> 30s) + OKX "ping" keepalive
///   - Periodic Parquet checkpoint flushes (every 5 minutes) + graceful Ctrl+C flush
///   - Real-time telemetry: BBO, Maker Fill Rate %, GC Heap MB, reconnects, PnL, and MaxDD
/// </summary>
public sealed class PaperLiveRunner
{
    private const string OkxWsUrl = "wss://ws.okx.com/ws/v5/public";

    private readonly InstrumentConfig _cfg;
    private readonly SimulationConfig _sim;
    private readonly HolidayCalendar _holidays;

    public PaperLiveRunner(InstrumentConfig cfg, SimulationConfig sim, HolidayCalendar holidays)
    {
        _cfg = cfg;
        _sim = sim;
        _holidays = holidays;
    }

    public async Task<(ReplaySummary Summary, AccountingEngine Accounting)> RunAsync(
        string instId,
        IInferenceModel model,
        string runId,
        int durationSeconds,
        string? checkpointDir = null,
        CancellationToken ct = default)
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
        int eventsProcessed = 0;
        int sampledCount = 0;
        int reconnectCount = 0;
        int makerOrdersSubmitted = 0;
        int makerOrdersFilled = 0;

        float currentFundingBps = 0f;
        double prevOpenInterest = 0.0;
        float currentOiDeltaPct = 0f;

        ulong monotonicSeq = 0;
        long? lastOkxSeq = null;

        var deadline = DateTime.UtcNow.AddSeconds(durationSeconds);
        var lastLogTime = DateTime.UtcNow;
        var lastCheckpointTime = DateTime.UtcNow;
        int backoffSeconds = 1;

        var recvBuf = new byte[1024 * 256];
        using var ms = new MemoryStream();

        bool isPerp = instId.EndsWith("-SWAP", StringComparison.OrdinalIgnoreCase);

        while (DateTime.UtcNow < deadline && !ct.IsCancellationRequested)
        {
            using var ws = new ClientWebSocket();
            ws.Options.KeepAliveInterval = TimeSpan.FromSeconds(15);

            try
            {
                Console.WriteLine($"[paper-live] Connecting to OKX WebSocket ({OkxWsUrl}) for {instId} ({_cfg.Symbol}), remaining={(int)(deadline - DateTime.UtcNow).TotalSeconds}s (reconnects={reconnectCount})...");
                await ws.ConnectAsync(new Uri(OkxWsUrl), ct);
                backoffSeconds = 1;
                lastOkxSeq = null;

                var channels = new List<object>
                {
                    new { channel = "books", instId },
                    new { channel = "trades", instId }
                };
                if (isPerp)
                {
                    channels.Add(new { channel = "funding-rate", instId });
                    channels.Add(new { channel = "open-interest", instId });
                }

                string subJson = JsonSerializer.Serialize(new { op = "subscribe", args = channels });
                await ws.SendAsync(Encoding.UTF8.GetBytes(subJson), WebSocketMessageType.Text, true, ct);

                var lastPingTime = DateTime.UtcNow;

                while (DateTime.UtcNow < deadline && ws.State == WebSocketState.Open && !ct.IsCancellationRequested)
                {
                    // OKX application-level ping keepalive every 20s
                    if ((DateTime.UtcNow - lastPingTime).TotalSeconds >= 20)
                    {
                        lastPingTime = DateTime.UtcNow;
                        await ws.SendAsync(Encoding.UTF8.GetBytes("ping"), WebSocketMessageType.Text, true, ct);
                    }

                    ms.SetLength(0);
                    WebSocketReceiveResult result;
                    try
                    {
                        using var readCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                        readCts.CancelAfter(TimeSpan.FromSeconds(5));
                        do
                        {
                            result = await ws.ReceiveAsync(recvBuf, readCts.Token);
                            if (result.MessageType == WebSocketMessageType.Close) break;
                            ms.Write(recvBuf, 0, result.Count);
                        } while (!result.EndOfMessage);
                    }
                    catch (OperationCanceledException) when (!ct.IsCancellationRequested)
                    {
                        continue;
                    }

                    if (ms.Length == 0) continue;

                    // Ignore OKX "pong" keepalive responses
                    if (ms.Length == 4 && ms.GetBuffer()[0] == (byte)'p' && ms.GetBuffer()[1] == (byte)'o')
                        continue;

                    using var doc = JsonDocument.Parse(ms.GetBuffer().AsMemory(0, (int)ms.Length));
                    var root = doc.RootElement;
                    if (root.TryGetProperty("event", out _)) continue;
                    if (!root.TryGetProperty("arg", out var argEl) || !root.TryGetProperty("data", out var dataArr)) continue;

                    string channel = argEl.GetProperty("channel").GetString() ?? "";
                    string action = root.TryGetProperty("action", out var actEl) ? (actEl.GetString() ?? "") : "";

                    if (channel == "funding-rate")
                    {
                        foreach (var item in dataArr.EnumerateArray())
                        {
                            if (item.TryGetProperty("fundingRate", out var frEl) &&
                                double.TryParse(frEl.GetString(), CultureInfo.InvariantCulture, out double fr))
                            {
                                currentFundingBps = (float)(fr * 10_000.0);
                                extractor.OnDerivativesUpdate(currentFundingBps, currentOiDeltaPct);
                            }
                        }
                    }
                    else if (channel == "open-interest")
                    {
                        foreach (var item in dataArr.EnumerateArray())
                        {
                            if (item.TryGetProperty("oi", out var oiEl) &&
                                double.TryParse(oiEl.GetString(), CultureInfo.InvariantCulture, out double oi) &&
                                oi > 0)
                            {
                                if (prevOpenInterest > 0)
                                    currentOiDeltaPct = (float)((oi - prevOpenInterest) / prevOpenInterest * 100.0);
                                prevOpenInterest = oi;
                                extractor.OnDerivativesUpdate(currentFundingBps, currentOiDeltaPct);
                            }
                        }
                    }
                    else if (channel == "books")
                    {
                        foreach (var item in dataArr.EnumerateArray())
                        {
                            long tsEx = long.Parse(item.GetProperty("ts").GetString()!, CultureInfo.InvariantCulture) * 1_000_000L;
                            long okxSeq = item.TryGetProperty("seqId", out var sEl) ? sEl.GetInt64() : 0;
                            long prevSeq = item.TryGetProperty("prevSeqId", out var pEl) ? pEl.GetInt64() : okxSeq;

                            var bids = item.GetProperty("bids");
                            var asks = item.GetProperty("asks");

                            if (action == "snapshot")
                            {
                                monotonicSeq++;
                                lastOkxSeq = okxSeq;
                                int total = bids.GetArrayLength() + asks.GetArrayLength();
                                int idx = 0;

                                foreach (var lvl in bids.EnumerateArray())
                                {
                                    byte evType = idx == 0 ? (byte)0 : (idx == total - 1 ? (byte)2 : (byte)1);
                                    ProcessL2(tsEx, evType, Side.Bid, ParseRaw(lvl[0].GetString()!, _cfg.PriceScale), ParseRaw(lvl[1].GetString()!, _cfg.QtyScale), monotonicSeq);
                                    idx++;
                                }
                                foreach (var lvl in asks.EnumerateArray())
                                {
                                    byte evType = idx == 0 ? (byte)0 : (idx == total - 1 ? (byte)2 : (byte)1);
                                    ProcessL2(tsEx, evType, Side.Ask, ParseRaw(lvl[0].GetString()!, _cfg.PriceScale), ParseRaw(lvl[1].GetString()!, _cfg.QtyScale), monotonicSeq);
                                    idx++;
                                }
                            }
                            else if (action == "update")
                            {
                                if (!lastOkxSeq.HasValue || prevSeq == okxSeq) continue;
                                monotonicSeq += (prevSeq != lastOkxSeq.Value) ? 2UL : 1UL;
                                lastOkxSeq = okxSeq;

                                foreach (var lvl in bids.EnumerateArray())
                                    ProcessL2(tsEx, 3, Side.Bid, ParseRaw(lvl[0].GetString()!, _cfg.PriceScale), ParseRaw(lvl[1].GetString()!, _cfg.QtyScale), monotonicSeq);
                                foreach (var lvl in asks.EnumerateArray())
                                    ProcessL2(tsEx, 3, Side.Ask, ParseRaw(lvl[0].GetString()!, _cfg.PriceScale), ParseRaw(lvl[1].GetString()!, _cfg.QtyScale), monotonicSeq);
                            }
                        }
                    }
                    else if (channel == "trades")
                    {
                        foreach (var item in dataArr.EnumerateArray())
                        {
                            long tsEx = long.Parse(item.GetProperty("ts").GetString()!, CultureInfo.InvariantCulture) * 1_000_000L;
                            long priceRaw = ParseRaw(item.GetProperty("px").GetString()!, _cfg.PriceScale);
                            long qtyRaw = ParseRaw(item.GetProperty("sz").GetString()!, _cfg.QtyScale);
                            byte aggSide = string.Equals(item.GetProperty("side").GetString(), "buy", StringComparison.OrdinalIgnoreCase) ? (byte)0 : (byte)1;

                            eventsProcessed++;
                            DrainOrders(tsEx);
                            DrainStrategy(tsEx);

                            long tsVis = tsEx + _cfg.FeedLatencyNs;
                            extractor.OnTrade(tsVis, qtyRaw, aggSide);

                            if (book.Health == BookHealth.Healthy)
                            {
                                long lastBidDelta = book.GetLastDeltaTsNs(Side.Bid, priceRaw);
                                long lastAskDelta = book.GetLastDeltaTsNs(Side.Ask, priceRaw);
                                foreach (var mf in botBook.OnMarketTrade(priceRaw, qtyRaw, tsEx, lastBidDelta, lastAskDelta))
                                {
                                    if (mf.FullyFilled) makerOrdersFilled++;
                                    long ackVis = queues.ScheduleReturn(ReturnEventKind.Fill, mf.OrderId, mf.Side, mf.PriceRaw, mf.FillQtyRaw, true, mf.FullyFilled, mf.TsExecutionNs, mf.Reason);
                                    accounting.ApplyFill(mf.OrderId, mf.Side, OrderType.Limit, true, mf.PriceRaw, mf.FillQtyRaw, mf.PriceRaw, mf.TsDecisionNs, mf.TsReleaseNs, mf.TsExecutionNs, ackVis, mf.Reason);
                                }
                            }
                        }
                    }

                    // Telemetry every 5s
                    if ((DateTime.UtcNow - lastLogTime).TotalSeconds >= 5 && book.HasBbo)
                    {
                        lastLogTime = DateTime.UtcNow;
                        long mark = (book.BestBidPrice + book.BestAskPrice) / 2;
                        double bid = (double)book.BestBidPrice / _cfg.PriceScale;
                        double ask = (double)book.BestAskPrice / _cfg.PriceScale;
                        double eq = (double)accounting.CalcTotalEquityQuoteRaw(mark) / _cfg.QuoteScale;
                        double heapMb = GC.GetTotalMemory(false) / (1024.0 * 1024.0);
                        double fillRate = makerOrdersSubmitted > 0 ? (100.0 * makerOrdersFilled / makerOrdersSubmitted) : 0.0;
                        Console.WriteLine($"[paper-live] BBO={bid:F2}/{ask:F2} | Events={eventsProcessed} | Samples={sampledCount} | Fills={accounting.Fills.Count} | MakerFillRate={fillRate:F1}% | FR={currentFundingBps:F2}bps | Eq={eq:F2} | MaxDD={accounting.MaxDrawdownBps}bps | Heap={heapMb:F1}MB | Reconn={reconnectCount}");
                    }

                    // Periodic Parquet checkpoint every 5 minutes (safe for 24h-72h runs)
                    if (!string.IsNullOrEmpty(checkpointDir) && (DateTime.UtcNow - lastCheckpointTime).TotalMinutes >= 5)
                    {
                        lastCheckpointTime = DateTime.UtcNow;
                        await ParquetWriters.WriteFillsAsync(Path.Combine(checkpointDir, "fills.parquet"), accounting.Fills);
                        await ParquetWriters.WriteEquityCurveAsync(Path.Combine(checkpointDir, "equity_curve.parquet"), accounting.EquitySnapshots);
                        Console.WriteLine($"[paper-live] Checkpoint saved ({accounting.Fills.Count} fills, {accounting.EquitySnapshots.Count} equity snapshots).");
                    }
                }
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                Console.WriteLine("[paper-live] Graceful shutdown requested (Ctrl+C).");
                break;
            }
            catch (Exception ex)
            {
                reconnectCount++;
                Console.Error.WriteLine($"[paper-live] WebSocket error: {ex.Message}. Reconnecting in {backoffSeconds}s...");
                try { await Task.Delay(TimeSpan.FromSeconds(backoffSeconds), ct); }
                catch (OperationCanceledException) { break; }
                backoffSeconds = Math.Min(30, backoffSeconds * 2);
            }
        }

        long finalMark = book.HasBbo ? (book.BestBidPrice + book.BestAskPrice) / 2 : 0;
        if (finalMark > 0)
            accounting.RecordMarkToMarket(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() * 1_000_000L, finalMark);

        var summary = new ReplaySummary(
            eventsProcessed,
            sampledCount,
            accounting.Fills.Count,
            (long)accounting.CalcTotalEquityQuoteRaw(finalMark),
            accounting.MaxDrawdownBps);

        return (summary, accounting);

        void ProcessL2(long tsEx, byte evType, Side side, long priceRaw, long qtyRaw, ulong seq)
        {
            eventsProcessed++;
            DrainOrders(tsEx);
            DrainStrategy(tsEx);

            long oldQty = evType == 3 ? book.GetMarketQty(side, priceRaw) : 0;
            bool top10Changed = book.ApplyL2Event(evType, side, priceRaw, qtyRaw, seq, tsEx);

            if (evType == 3 && book.Health == BookHealth.Healthy)
                botBook.OnMarketDeltaUpdate(side, priceRaw, oldQty, qtyRaw);

            if (book.Health == BookHealth.Healthy && book.HasBbo)
            {
                foreach (var mf in botBook.ProcessPriceThrough(book.BestBidPrice, book.BestAskPrice, tsEx))
                {
                    if (mf.FullyFilled) makerOrdersFilled++;
                    long ackVis = queues.ScheduleReturn(ReturnEventKind.Fill, mf.OrderId, mf.Side, mf.PriceRaw, mf.FillQtyRaw, true, mf.FullyFilled, mf.TsExecutionNs, mf.Reason);
                    accounting.ApplyFill(mf.OrderId, mf.Side, OrderType.Limit, true, mf.PriceRaw, mf.FillQtyRaw, mf.PriceRaw, mf.TsDecisionNs, mf.TsReleaseNs, mf.TsExecutionNs, ackVis, mf.Reason);
                }

                long markPrice = (book.BestBidPrice + book.BestAskPrice) / 2;
                risk.CheckKillSwitch(accounting, markPrice);

                if (nextEquitySnapTs == long.MinValue) nextEquitySnapTs = tsEx;
                if (tsEx >= nextEquitySnapTs)
                {
                    accounting.RecordMarkToMarket(tsEx, markPrice);
                    nextEquitySnapTs = tsEx + _sim.EquitySnapshotIntervalNs;
                }

                long tsVis = tsEx + _cfg.FeedLatencyNs;
                var sampled = extractor.TrySample(book, top10Changed, tsVis, tsEx);
                if (sampled.HasValue)
                {
                    sampledCount++;
                    feedFeatureQueue.Enqueue(sampled.Value, (tsVis, ++featureSeq));
                }
            }
        }

        void DrainOrders(long upToTs)
        {
            while (queues.TryDequeueOrderDue(upToTs, out var cmd))
            {
                long execTs = cmd.TsReleaseNs;
                if (cmd.Kind == CommandKind.CancelOrder)
                {
                    bool removed = botBook.CancelOrder(cmd.OrderId);
                    queues.ScheduleReturn(
                        removed ? ReturnEventKind.CancelAck : ReturnEventKind.CancelReject,
                        cmd.OrderId, cmd.Side, 0, 0, false, false, execTs, cmd.Reason,
                        removed ? RejectReason.None : RejectReason.AlreadyFilled);
                    continue;
                }

                var reject = risk.ValidateNewOrder(cmd, book, botBook, accounting, execTs);
                if (reject != RejectReason.None)
                {
                    queues.ScheduleReturn(ReturnEventKind.OrderReject, cmd.OrderId, cmd.Side, 0, 0, false, false, execTs, cmd.Reason, reject);
                    continue;
                }

                long refPrice = cmd.Side == Side.Bid ? book.BestAskPrice : book.BestBidPrice;
                bool crosses = cmd.OrderType == OrderType.Market
                    || (cmd.Side == Side.Bid && book.BestAskPrice > 0 && cmd.PriceRaw >= book.BestAskPrice)
                    || (cmd.Side == Side.Ask && book.BestBidPrice > 0 && cmd.PriceRaw <= book.BestBidPrice);

                if (crosses)
                {
                    var takerFills = book.ConsumeTakerLiquidity(cmd.Side, cmd.QtyRaw, cmd.OrderType == OrderType.Limit ? cmd.PriceRaw : null, execTs);
                    long filledTotal = 0;
                    for (int i = 0; i < takerFills.Count; i++)
                    {
                        var (fp, fq) = takerFills[i];
                        filledTotal += fq;
                        bool isLast = (i == takerFills.Count - 1) && (filledTotal == cmd.QtyRaw || cmd.OrderType == OrderType.Market);
                        long ackVis = queues.ScheduleReturn(ReturnEventKind.Fill, cmd.OrderId, cmd.Side, fp, fq, false, isLast, execTs, cmd.Reason);
                        accounting.ApplyFill(cmd.OrderId, cmd.Side, cmd.OrderType, false, fp, fq, refPrice, cmd.TsDecisionNs, cmd.TsReleaseNs, execTs, ackVis, cmd.Reason);
                    }
                    long rem = cmd.QtyRaw - filledTotal;
                    if (cmd.OrderType == OrderType.Limit && rem > 0)
                    {
                        makerOrdersSubmitted++;
                        long qtyAhead = book.GetEffectiveQty(cmd.Side, cmd.PriceRaw, execTs);
                        botBook.AddPassiveOrder(cmd.OrderId, cmd.Side, cmd.PriceRaw, rem, qtyAhead, cmd.TsDecisionNs, cmd.TsReleaseNs, cmd.Reason);
                        queues.ScheduleReturn(ReturnEventKind.OrderAck, cmd.OrderId, cmd.Side, cmd.PriceRaw, rem, true, false, execTs, cmd.Reason);
                    }
                }
                else
                {
                    makerOrdersSubmitted++;
                    long qtyAhead = book.GetEffectiveQty(cmd.Side, cmd.PriceRaw, execTs);
                    botBook.AddPassiveOrder(cmd.OrderId, cmd.Side, cmd.PriceRaw, cmd.QtyRaw, qtyAhead, cmd.TsDecisionNs, cmd.TsReleaseNs, cmd.Reason);
                    queues.ScheduleReturn(ReturnEventKind.OrderAck, cmd.OrderId, cmd.Side, cmd.PriceRaw, cmd.QtyRaw, true, false, execTs, cmd.Reason);
                }
            }
        }

        void DrainStrategy(long upToTs)
        {
            while (true)
            {
                long? nextRet = queues.PeekNextReturnTs();
                long? nextFeat = feedFeatureQueue.TryPeek(out _, out var fp) ? fp.VisibleTsNs : null;
                bool hasRet = nextRet.HasValue && nextRet.Value <= upToTs;
                bool hasFeat = nextFeat.HasValue && nextFeat.Value <= upToTs;
                if (!hasRet && !hasFeat) break;

                if (hasRet && (!hasFeat || nextRet!.Value <= nextFeat!.Value))
                {
                    if (queues.TryDequeueReturnDue(upToTs, out var retEv))
                        strategy.OnReturnEvent(in retEv, queues);
                }
                else
                {
                    var feat = feedFeatureQueue.Dequeue();
                    strategy.OnFeatureSample(in feat, queues, risk.KillSwitchTriggered);
                }
            }
        }
    }

    private static long ParseRaw(string s, long scale)
    {
        double v = double.Parse(s, CultureInfo.InvariantCulture);
        return (long)Math.Round(v * scale);
    }
}
