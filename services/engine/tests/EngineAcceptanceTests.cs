using System.Security.Cryptography;
using QuantEngine;
using Xunit;

namespace QuantEngine.Tests;

internal sealed class MockInferenceModel : IInferenceModel
{
    private readonly Func<FeatureRow, ModelPrediction> _fn;
    public ModelMetadata Metadata { get; }

    public MockInferenceModel(Func<FeatureRow, ModelPrediction> fn, double k1 = 2.0, double k2 = 1.5, long maxHoldS = 60)
    {
        _fn = fn;
        Metadata = new ModelMetadata
        {
            Symbol = "MOCK",
            Features = new List<string> { "obi_l1" },
            K1Tp = k1,
            K2Sl = k2,
            MaxHoldS = maxHoldS
        };
    }

    public ModelPrediction Predict(in FeatureRow row) => _fn(row);
    public void Dispose() { }
}

public class EngineAcceptanceTests
{
    private static string ConfigDir => Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "../../../../../../config"));

    private static (Dictionary<string, InstrumentConfig> Instruments, SimulationConfig Sim, HolidayCalendar Holidays) LoadConfigs()
    {
        var inst = ConfigLoader.LoadInstruments(Path.Combine(ConfigDir, "instruments.yaml"));
        var sim = ConfigLoader.LoadSimulation(Path.Combine(ConfigDir, "simulation.yaml"));
        var hol = HolidayCalendar.Load(Path.Combine(ConfigDir, "holidays.yaml"));
        return (inst, sim, hol);
    }

    private static string Sha256File(string path)
    {
        using var sha = SHA256.Create();
        using var fs = File.OpenRead(path);
        return Convert.ToHexString(sha.ComputeHash(fs));
    }

    // 1. Aritmetica Int128 por Classe de Ativo
    [Fact]
    public void Test01_Int128ArithmeticByAssetClass_NoOverflowAndConservativeRounding()
    {
        var (inst, _, _) = LoadConfigs();

        // BTCUSDT_PERP: 10 BTC at $150,000 (price_scale = 10^8, qty_scale = 10^8)
        var btc = inst["BTCUSDT_PERP"];
        long btcPrice = 150_000L * btc.PriceScale;
        long btcQty = 10L * btc.QtyScale;
        Int128 btcNotional = FixedPoint.CalcNotionalQuoteRaw(btc, btcPrice, btcQty);
        Assert.Equal((Int128)1_500_000 * btc.QuoteScale, btcNotional);

        Int128 btcTakerFee = FixedPoint.CalcFeeQuoteRaw(btc, btcPrice, btcQty, isMaker: false);
        Assert.Equal((Int128)750 * btc.QuoteScale, btcTakerFee); // 0.05% of $1.5M = $750

        Int128 btcMakerFee = FixedPoint.CalcFeeQuoteRaw(btc, btcPrice, btcQty, isMaker: true);
        Assert.Equal((Int128)300 * btc.QuoteScale, btcMakerFee); // 0.02% of $1.5M = $300

        Int128 btcPnl = FixedPoint.CalcPnlQuoteRaw(btc, btcPrice, btcPrice + 100L * btc.PriceScale, btcQty);
        Assert.Equal((Int128)1_000 * btc.QuoteScale, btcPnl);

        // WIN_FUT: 5 contracts moving +150 points, point_value = R$ 0.20 -> R$ 150.00
        var win = inst["WIN_FUT"];
        Int128 winPnl = FixedPoint.CalcPnlQuoteRaw(win, 130_000 * win.PriceScale, 130_150 * win.PriceScale, 5);
        Assert.Equal((Int128)150 * win.QuoteScale, winPnl);
        Int128 winFee = FixedPoint.CalcFeeQuoteRaw(win, 130_000 * win.PriceScale, 5, isMaker: false);
        Assert.Equal((Int128)12_500, winFee); // 5 * R$ 0.25 = R$ 1.25 * 10^4

        // EURUSD: 2 micro-lots (200 raw = 2,000 EUR) moving +12 pips (120 pipetes) -> $2.40
        var fx = inst["EURUSD"];
        Int128 fxPnl = FixedPoint.CalcPnlQuoteRaw(fx, 110_000, 110_120, 200);
        Assert.Equal((Int128)24_000, fxPnl); // $2.40 * 10^4
        Int128 fxFee = FixedPoint.CalcFeeQuoteRaw(fx, 110_000, 200, isMaker: false);
        Assert.Equal((Int128)700, fxFee); // $0.07 * 10^4

        // Conservative rounding
        Assert.Equal((Int128)1, FixedPoint.DivCeil(1, 1_000_000));
        Assert.Equal((Int128)(-1), FixedPoint.DivFloor(-1, 100));
    }

    // 2. Normalizacao de Capital e Risco por Ativo
    [Fact]
    public void Test02_CapitalNormalizationAndPerAssetRiskLimits()
    {
        var (inst, sim, _) = LoadConfigs();
        var btc = inst["BTCUSDT_PERP"];
        var win = inst["WIN_FUT"];

        Assert.Equal((Int128)10_000 * btc.QuoteScale, btc.InitialEquityQuoteRaw(sim));
        Assert.Equal((Int128)10_000 * win.QuoteScale, win.InitialEquityQuoteRaw(sim));
        Assert.Equal(5_000_000L, btc.MaxPositionRaw); // 0.05 BTC
        Assert.Equal(5L, win.MaxPositionRaw);         // 5 contracts
    }

    // 3. Cancelamento O(1) no meio da fila e integridade do BotBook (Slab/Arena)
    [Fact]
    public void Test03_BotBook_O1MiddleCancel_PreservesFifoAndPointers()
    {
        var botBook = new BotBook(QueueCancelPolicy.Conservative);
        botBook.AddPassiveOrder(1, Side.Bid, 100, 10, 0, 0, 0, ExitReason.Entry);
        botBook.AddPassiveOrder(2, Side.Bid, 100, 20, 0, 0, 0, ExitReason.Entry);
        botBook.AddPassiveOrder(3, Side.Bid, 100, 30, 0, 0, 0, ExitReason.Entry);

        Assert.Equal(3, botBook.OpenOrderCount);
        Assert.True(botBook.CancelOrder(2)); // O(1) cancel in middle
        Assert.False(botBook.CancelOrder(2)); // Already removed
        Assert.Equal(2, botBook.OpenOrderCount);

        var remaining = botBook.GetLevelOrderIds(Side.Bid, 100);
        Assert.Equal(new ulong[] { 1, 3 }, remaining);

        // Trade of 15 fills order 1 (10) and 5 of order 3 (leaving 25)
        var fills = botBook.OnMarketTrade(100, 15, 1000, 500, 500);
        Assert.Equal(2, fills.Count);
        Assert.Equal(1UL, fills[0].OrderId);
        Assert.Equal(10L, fills[0].FillQtyRaw);
        Assert.True(fills[0].FullyFilled);
        Assert.Equal(3UL, fills[1].OrderId);
        Assert.Equal(5L, fills[1].FillQtyRaw);
        Assert.False(fills[1].FullyFilled);
    }

    // 4. Determinismo SHA-256 Bit-a-Bit no Replay
    [Fact]
    public async Task Test04_BitForBitSha256DeterminismInReplay()
    {
        var (inst, sim, hol) = LoadConfigs();
        var btc = inst["BTCUSDT_PERP"];
        var events = BuildSyntheticBtcStream(btc, 1_700_000_000_000_000_000L, 40);

        var model1 = new MockInferenceModel(f => f.ObiL1 > 0 ? new ModelPrediction(0.1, 0.1, 0.8) : new ModelPrediction(0.8, 0.1, 0.1));
        var model2 = new MockInferenceModel(f => f.ObiL1 > 0 ? new ModelPrediction(0.1, 0.1, 0.8) : new ModelPrediction(0.8, 0.1, 0.1));

        var runner1 = new ReplayRunner(btc, sim, hol);
        var runner2 = new ReplayRunner(btc, sim, hol);

        var (_, acc1) = runner1.RunReplay(events, model1, "det_test");
        var (_, acc2) = runner2.RunReplay(events, model2, "det_test");

        string tmpDir = Path.Combine(Path.GetTempPath(), $"quant_det_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            string f1 = Path.Combine(tmpDir, "fills_1.parquet");
            string f2 = Path.Combine(tmpDir, "fills_2.parquet");
            string e1 = Path.Combine(tmpDir, "eq_1.parquet");
            string e2 = Path.Combine(tmpDir, "eq_2.parquet");

            await ParquetWriters.WriteFillsAsync(f1, acc1.Fills);
            await ParquetWriters.WriteFillsAsync(f2, acc2.Fills);
            await ParquetWriters.WriteEquityCurveAsync(e1, acc1.EquitySnapshots);
            await ParquetWriters.WriteEquityCurveAsync(e2, acc2.EquitySnapshots);

            Assert.True(acc1.Fills.Count > 0, "Expected at least one fill in determinism test");
            Assert.Equal(Sha256File(f1), Sha256File(f2));
            Assert.Equal(Sha256File(e1), Sha256File(e2));
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    // 5. Latencia Completa + in_flight + CancelReject(ALREADY_FILLED)
    [Fact]
    public void Test05_BidirectionalLatency_InFlightAndCancelReject()
    {
        var (inst, sim, hol) = LoadConfigs();
        var btc = inst["BTCUSDT_PERP"];
        // Force zero jitter for exact timestamp assertions
        var deterministicBtc = new InstrumentConfig
        {
            Symbol = btc.Symbol,
            AssetClass = btc.AssetClass,
            AllowShort = btc.AllowShort,
            BookCapability = btc.BookCapability,
            PriceScale = btc.PriceScale,
            QtyScale = btc.QtyScale,
            QuoteScale = btc.QuoteScale,
            TickSizeRaw = btc.TickSizeRaw,
            LotStepRaw = btc.LotStepRaw,
            OrderQtyRaw = btc.OrderQtyRaw,
            MaxPositionRaw = btc.MaxPositionRaw,
            FeeModel = btc.FeeModel,
            MakerFeePpm = btc.MakerFeePpm,
            TakerFeePpm = btc.TakerFeePpm,
            TimeZone = btc.TimeZone,
            Is24x7 = true,
            FeedLatencyNs = 25_000_000L,  // 25ms
            OrderLatencyNs = 25_000_000L, // 25ms
            JitterNs = 0
        };

        long ms = 1_000_000L;
        long t0 = 1_000L * ms;
        var queues = new DelayQueues(42, deterministicBtc.FeedLatencyNs, deterministicBtc.OrderLatencyNs, 0);
        var botBook = new BotBook();

        // Market event at t = 1000ms -> visible to strategy at 1025ms -> order released at 1050ms
        long tsVisible = t0 + deterministicBtc.FeedLatencyNs;
        Assert.Equal(1025L * ms, tsVisible);

        long releaseTs = queues.ScheduleOrder(CommandKind.NewOrder, 1, Side.Bid, OrderType.Market, 0, btc.OrderQtyRaw, tsVisible, ExitReason.Entry);
        Assert.Equal(1050L * ms, releaseTs);

        // Before 1050ms, order cannot be dequeued
        Assert.False(queues.TryDequeueOrderDue(1049L * ms, out _));
        Assert.True(queues.TryDequeueOrderDue(1050L * ms, out var execCmd));
        Assert.Equal(1UL, execCmd.OrderId);

        // Fill executes at 1050ms -> visible to strategy at 1075ms
        long fillVisibleTs = queues.ScheduleReturn(ReturnEventKind.Fill, 1, Side.Bid, 100_000 * btc.PriceScale, btc.OrderQtyRaw, false, true, 1050L * ms, ExitReason.Entry);
        Assert.Equal(1075L * ms, fillVisibleTs);

        // Bot sends CancelOrder at 1055ms (before seeing Fill at 1075ms) -> arrives at exchange at 1080ms
        long cancelRelease = queues.ScheduleOrder(CommandKind.CancelOrder, 1, Side.Bid, OrderType.Limit, 0, 0, 1055L * ms, ExitReason.Entry);
        Assert.Equal(1080L * ms, cancelRelease);

        // Exchange processes cancel at 1080ms -> order is not in BotBook (already filled!) -> CancelReject(AlreadyFilled)
        Assert.True(queues.TryDequeueOrderDue(1080L * ms, out var cancelCmd));
        Assert.False(botBook.CancelOrder(cancelCmd.OrderId));
        queues.ScheduleReturn(ReturnEventKind.CancelReject, cancelCmd.OrderId, cancelCmd.Side, 0, 0, false, false, 1080L * ms, ExitReason.Entry, RejectReason.AlreadyFilled);

        Assert.True(queues.TryDequeueReturnDue(1075L * ms, out var fillRet));
        Assert.Equal(ReturnEventKind.Fill, fillRet.Kind);
        Assert.True(queues.TryDequeueReturnDue(1105L * ms, out var cancelRej));
        Assert.Equal(ReturnEventKind.CancelReject, cancelRej.Kind);
        Assert.Equal(RejectReason.AlreadyFilled, cancelRej.RejectReason);
    }

    // 6. Shadow Depletion com TTL
    [Fact]
    public void Test06_ShadowDepletionWithTtl()
    {
        long ms = 1_000_000L;
        var book = new MarketBookL2(shadowTtlNs: 750L * ms);
        long t0 = 1_000L * ms;

        book.ApplyL2Event(0, Side.Bid, 100, 10, 1, t0);
        book.ApplyL2Event(1, Side.Ask, 101, 5, 1, t0);
        book.ApplyL2Event(2, Side.Ask, 102, 10, 1, t0);

        // First Market BUY consumes 5 at price 101
        var fills1 = book.ConsumeTakerLiquidity(Side.Bid, 5, null, t0);
        Assert.Single(fills1);
        Assert.Equal((101L, 5L), fills1[0]);

        // DELTA_UPDATE +0.1 (5 -> 6) at t0 + 100ms does NOT reset shadow_consumed (5) -> effective = 1
        book.ApplyL2Event(3, Side.Ask, 101, 6, 2, t0 + 100L * ms);
        Assert.Equal(1L, book.GetEffectiveQty(Side.Ask, 101, t0 + 100L * ms));

        // Second Market BUY of 5 at t0 + 100ms takes 1 at 101 and sweeps 4 at 102
        var fills2 = book.ConsumeTakerLiquidity(Side.Bid, 5, null, t0 + 100L * ms);
        Assert.Equal(2, fills2.Count);
        Assert.Equal((101L, 1L), fills2[0]);
        Assert.Equal((102L, 4L), fills2[1]);

        // After shadow_ttl_ms (750ms after last consumption at t0+100ms = t0+850ms), liquidity is restored
        Assert.Equal(6L, book.GetEffectiveQty(Side.Ask, 101, t0 + 900L * ms));
    }

    // 7. Queue Position + Cancelamentos + Price-Through
    [Fact]
    public void Test07_QueuePosition_StaleTradeIgnored_CancelAndPriceThrough()
    {
        var botBook = new BotBook(QueueCancelPolicy.Conservative);
        botBook.AddPassiveOrder(10, Side.Bid, 100, 5, qtyAheadRaw: 10, 0, 0, ExitReason.Entry);

        // Stale trade (tsExchange <= lastDeltaTs) MUST be ignored
        var staleFills = botBook.OnMarketTrade(100, 20, tradeTsExchangeNs: 500, lastBidDeltaTsNs: 500, lastAskDeltaTsNs: 500);
        Assert.Empty(staleFills);

        // Valid trade of 6 -> qty_ahead goes 10 -> 4, 0 fill
        var f1 = botBook.OnMarketTrade(100, 6, tradeTsExchangeNs: 600, lastBidDeltaTsNs: 500, lastAskDeltaTsNs: 500);
        Assert.Empty(f1);
        Assert.True(botBook.TryGetOrder(10, out var nodeAfterTrade));
        Assert.Equal(4L, nodeAfterTrade.QtyAheadRaw);

        // L2 cancel reduces market qty from 4 to 1 -> conservative policy caps qty_ahead to 1
        botBook.OnMarketDeltaUpdate(Side.Bid, 100, oldMarketQty: 4, newMarketQty: 1);
        Assert.True(botBook.TryGetOrder(10, out var nodeAfterCancel));
        Assert.Equal(1L, nodeAfterCancel.QtyAheadRaw);

        // Trade of 3 -> 1 ahead + 2 fills on bot order (remaining = 3)
        var f2 = botBook.OnMarketTrade(100, 3, tradeTsExchangeNs: 700, lastBidDeltaTsNs: 650, lastAskDeltaTsNs: 650);
        Assert.Single(f2);
        Assert.Equal(2L, f2[0].FillQtyRaw);
        Assert.False(f2[0].FullyFilled);

        // Price-Through: bestAsk drops to 99 (< bot bid 100) -> fills remaining 3 units 100%
        var f3 = botBook.ProcessPriceThrough(bestBidPrice: 98, bestAskPrice: 99, tsExecutionNs: 800);
        Assert.Single(f3);
        Assert.Equal(3L, f3[0].FillQtyRaw);
        Assert.True(f3[0].FullyFilled);
        Assert.Equal(0, botBook.OpenOrderCount);
    }

    // 8. Throttle, Gap DEGRADED, Leilao IN_AUCTION, Triple Barrier & Kill Switch Drawdown
    [Fact]
    public void Test08_Throttle_GapDegraded_AuctionReject_AndKillSwitch()
    {
        var (inst, sim, hol) = LoadConfigs();
        var btc = inst["BTCUSDT_PERP"];
        var win = inst["WIN_FUT"];

        // 8a. Throttle: 100 deltas in 100ms with min_sample_interval_ms = 250 -> exactly 1 sample
        long ms = 1_000_000L;
        long baseTs = 1_700_000_000_000_000_000L;
        var throttleEvents = new List<MarketEvent>
        {
            new(baseTs, baseTs, MarketEventKind.Snapshot, 1, 0, Side.Bid, 2, 100_000 * btc.PriceScale, 10 * btc.QtyScale),
            new(baseTs, baseTs, MarketEventKind.Snapshot, 1, 2, Side.Ask, 2, 100_001 * btc.PriceScale, 10 * btc.QtyScale)
        };
        for (int i = 1; i <= 100; i++)
        {
            long t = baseTs + i * ms; // 1ms apart -> 100ms total
            throttleEvents.Add(new MarketEvent(t, t, MarketEventKind.DeltaUpdate, (ulong)(1 + i), 3, Side.Bid, 2, 100_000 * btc.PriceScale, (10 + i) * btc.QtyScale));
        }
        var runner = new ReplayRunner(btc, sim, hol);
        var sampled = runner.ExportFeatures(throttleEvents);
        Assert.Single(sampled);

        // 8b. Sequence gap -> DEGRADED -> rejects order until new SNAPSHOT
        var book = new MarketBookL2(sim.ShadowTtlNs);
        book.ApplyL2Event(0, Side.Bid, 100_000 * btc.PriceScale, 10 * btc.QtyScale, 1, baseTs);
        book.ApplyL2Event(2, Side.Ask, 100_001 * btc.PriceScale, 10 * btc.QtyScale, 1, baseTs);
        Assert.Equal(BookHealth.Healthy, book.Health);

        // Gap: seq 1 -> 5
        book.ApplyL2Event(3, Side.Bid, 100_000 * btc.PriceScale, 11 * btc.QtyScale, 5, baseTs + ms);
        Assert.Equal(BookHealth.Degraded, book.Health);

        var accBtc = new AccountingEngine(btc, sim, "gap_test");
        var riskBtc = new RiskManager(btc, sim, hol);
        var dummyCmd = new OrderCommand(CommandKind.NewOrder, 1, Side.Bid, OrderType.Market, 0, btc.OrderQtyRaw, baseTs, baseTs, ExitReason.Entry);
        Assert.Equal(RejectReason.BookDegraded, riskBtc.ValidateNewOrder(dummyCmd, book, new BotBook(), accBtc, baseTs + ms));

        // 8c. WIN_FUT auction at 17:52 America/Sao_Paulo -> IN_AUCTION; EOD flatten at 17:41 -> true
        long auctionTs = InstrumentConfig.LocalToUnixNanos(win.TimeZone, 2026, 12, 23, 17, 52, 0);
        Assert.Equal(MarketSessionState.InAuction, win.GetSessionState(auctionTs, hol));
        long eodTs = InstrumentConfig.LocalToUnixNanos(win.TimeZone, 2026, 12, 23, 17, 41, 0);
        Assert.True(win.ShouldFlattenEod(eodTs, hol));

        // 8d. Kill Switch + Mark-to-Market Max Drawdown (-4% intermediate drop then recovery)
        var accDd = new AccountingEngine(btc, sim, "dd_test");
        var riskDd = new RiskManager(btc, sim, hol);
        // Open 0.05 BTC long at $100,000 (notional $5,000, equity $10,000)
        // Drop to $92,000 -> unrealized PnL = -$400 (-4.00% = 400 bps > 300 bps kill switch!)
        accDd.ApplyFill(1, Side.Bid, OrderType.Market, false, 100_000 * btc.PriceScale, 5_000_000, 100_000 * btc.PriceScale, baseTs, baseTs, baseTs, baseTs, ExitReason.Entry);
        accDd.RecordMarkToMarket(baseTs + 1000 * ms, 92_000 * btc.PriceScale);
        Assert.True(riskDd.CheckKillSwitch(accDd, 92_000 * btc.PriceScale));
        // Recover back to $100,000
        accDd.RecordMarkToMarket(baseTs + 2000 * ms, 100_000 * btc.PriceScale);
        Assert.True(accDd.MaxDrawdownBps >= 400, $"Expected MaxDrawdownBps >= 400, got {accDd.MaxDrawdownBps}");
    }

    // 9. VERTICAL_TIMEOUT Maker->Taker Fallback + CVD / VolCompression / Funding / OI Features
    [Fact]
    public void Test09_VerticalTimeoutMakerFallbackAndDerivativesFeatures()
    {
        var (inst, sim, hol) = LoadConfigs();
        var eth = inst["ETHUSDT_PERP"];
        long ms = 1_000_000L;
        long sec = 1_000L * ms;

        // 9a. Verify CVD 300s, VolCompression, FundingRateBps, OiDeltaPct
        var book = new MarketBookL2(sim.ShadowTtlNs);
        var extractor = new FeatureExtractor(eth, sim);
        long t0 = 1_700_000_000L * sec;
        book.ApplyL2Event(0, Side.Bid, 3000 * eth.PriceScale, 10 * eth.QtyScale, 1, t0);
        book.ApplyL2Event(2, Side.Ask, 3001 * eth.PriceScale, 10 * eth.QtyScale, 1, t0);

        extractor.OnDerivativesUpdate(fundingRateBps: 1.25f, oiDeltaPct: 2.5f);
        extractor.OnTrade(t0 + 100 * ms, 3 * eth.QtyScale, 0); // +3 ETH buy aggressor
        extractor.OnTrade(t0 + 200 * ms, 1 * eth.QtyScale, 1); // -1 ETH sell aggressor

        var row = extractor.TrySample(book, true, t0 + 300 * ms, t0 + 275 * ms);
        Assert.True(row.HasValue);
        Assert.Equal(2.0f, row.Value.Cvd300s!.Value, 2);
        Assert.Equal(1.25f, row.Value.FundingRateBps, 2);
        Assert.Equal(2.5f, row.Value.OiDeltaPct, 2);
        Assert.True(row.Value.VolCompression > 0f);

        // 9b. Verify VERTICAL_TIMEOUT places Maker Limit first, then falls back to Cancel + Taker Market after vertical_maker_fallback_ms
        var mockModel = new MockInferenceModel(_ => new ModelPrediction(0.0, 1.0, 0.0), k1: 2.0, k2: 1.0, maxHoldS: 5);
        var strat = new StrategyEngine(eth, sim, hol, mockModel);
        var queues = new DelayQueues(42, eth.FeedLatencyNs, eth.OrderLatencyNs, 0);

        // Simulate filled long entry at t = 10s (vertical deadline = 15s)
        var entryFill = new ReturnEvent(ReturnEventKind.Fill, 999, Side.Bid, 3000 * eth.PriceScale, eth.OrderQtyRaw, true, true, 10 * sec, 10 * sec, ExitReason.Entry, RejectReason.None);
        strat.OnReturnEvent(in entryFill, queues);
        Assert.True(queues.TryDequeueOrderDue(long.MaxValue, out var tpCmd));
        var tpAck = new ReturnEvent(ReturnEventKind.OrderAck, tpCmd.OrderId, Side.Ask, 0, 0, true, false, 10 * sec, 10 * sec, ExitReason.TakeProfit, RejectReason.None);
        strat.OnReturnEvent(in tpAck, queues);

        // At t = 16s (> 15s deadline): Strategy should cancel TP and send Maker Limit exit (orderId=3)
        var sample16 = new FeatureRow(16 * sec, eth.Symbol, 2, 3000 * eth.PriceScale, 3001 * eth.PriceScale, 3000.5, 3000.5, 0.3f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0.001f, 1.0f, 0f, 0f);
        strat.OnFeatureSample(in sample16, queues, false);

        var cmds16 = new List<OrderCommand>();
        while (queues.TryDequeueOrderDue(long.MaxValue, out var c)) cmds16.Add(c);
        Assert.Contains(cmds16, c => c.Kind == CommandKind.NewOrder && c.OrderType == OrderType.Limit && c.Reason == ExitReason.VerticalTimeout);
        ulong makerTimeoutId = cmds16.First(c => c.Kind == CommandKind.NewOrder && c.OrderType == OrderType.Limit).OrderId;

        // Ack the passive timeout exit so it is resting (not in-flight)
        var mAck = new ReturnEvent(ReturnEventKind.OrderAck, makerTimeoutId, Side.Ask, 0, 0, true, false, 16 * sec, 16 * sec, ExitReason.VerticalTimeout, RejectReason.None);
        strat.OnReturnEvent(in mAck, queues);

        // At t = 27s (11s later > 10s fallback window): Strategy MUST cancel makerTimeoutId and send Taker Market fallback!
        var sample27 = sample16 with { TsVisibleNs = 27 * sec };
        strat.OnFeatureSample(in sample27, queues, false);

        var cmds27 = new List<OrderCommand>();
        while (queues.TryDequeueOrderDue(long.MaxValue, out var c)) cmds27.Add(c);
        Assert.Contains(cmds27, c => c.Kind == CommandKind.CancelOrder && c.OrderId == makerTimeoutId);
        Assert.Contains(cmds27, c => c.Kind == CommandKind.NewOrder && c.OrderType == OrderType.Market && c.Reason == ExitReason.VerticalTimeout);
    }

    // 10. DollarBar Threshold & Funding Rate Zero Look-Ahead
    [Fact]
    public void Test10_DollarBarNoLookAhead()
    {
        // Day D threshold computed strictly from previous 7 days (< D): median([100, 200, 300, 400, 500]) = 300
        var prevDays = new List<Int128> { 500, 100, 300, 400, 200 };
        Int128 thresh = DollarBarBuilder.ComputeCausalDailyThreshold(prevDays, targetBarsPerDay: 10, fallbackThresholdQuoteRaw: 1);
        Assert.Equal((Int128)30, thresh);

        // Funding rate lookup MUST ignore future settlement (ts_effective_ns > ts_close_ns)
        var funding = new List<FundingPoint>
        {
            new(1_000_000_000L, 1.0f),
            new(2_000_000_000L, 2.5f),
            new(3_000_000_000L, 99.9f), // future relative to ts_close = 2.5s
        };
        var (fr, _) = DollarBarBuilder.LookupCausalFunding(funding, tsCloseNs: 2_500_000_000L);
        Assert.Equal(2.5f, fr, 2);

        // Before first settlement -> 0.0
        var (frBefore, _) = DollarBarBuilder.LookupCausalFunding(funding, tsCloseNs: 500_000_000L);
        Assert.Equal(0.0f, frBefore, 2);
    }

    // 11. Conservative Trade-Through Maker Fill
    [Fact]
    public void Test11_TradeThroughMakerFill()
    {
        var (inst, sim, _) = LoadConfigs();
        var eth = inst["ETHUSDT_PERP"];
        long p100 = 100 * eth.PriceScale;
        long p9999 = p100 - eth.TickSizeRaw; // 99.99
        long p10001 = p100 + eth.TickSizeRaw; // 100.01

        // Buy Limit at 100.00: does NOT fill at 100.00 or 100.01; fills ONLY at 99.99
        Assert.False(TradesOnlyReplayRunner.IsTradeThrough(Side.Bid, p100, p100));
        Assert.False(TradesOnlyReplayRunner.IsTradeThrough(Side.Bid, p100, p10001));
        Assert.True(TradesOnlyReplayRunner.IsTradeThrough(Side.Bid, p100, p9999));

        // Sell Limit at 100.00: does NOT fill at 100.00 or 99.99; fills ONLY at 100.01
        Assert.False(TradesOnlyReplayRunner.IsTradeThrough(Side.Ask, p100, p100));
        Assert.False(TradesOnlyReplayRunner.IsTradeThrough(Side.Ask, p100, p9999));
        Assert.True(TradesOnlyReplayRunner.IsTradeThrough(Side.Ask, p100, p10001));

        // Full TradesOnlyReplayRunner integration: entry limit at 100.00 (close 100.01 - 1 tick)
        long sec = 1_000_000_000L;
        var bar = new DollarBarRecord(
            1, 10 * sec, 20 * sec, 20 * sec + eth.FeedLatencyNs,
            p10001, p10001, p10001, p10001,
            eth.QtyScale, eth.QuoteScale, eth.QtyScale, 0, 1, false,
            0.5f, 0.8f, 2.0f, 1.0f, 0.5f, 0f, 0f, 0f, 0f, 3f, 0f, 1f,
            1.0, PrimarySignal: 1);

        // Trade at 21s prints 100.00 (touch only -> NO fill); trade at 22s prints 99.99 (trade-through -> 100% MAKER fill!)
        var trades = new List<MarketEvent>
        {
            new(20 * sec, 20 * sec, MarketEventKind.Trade, 1, 255, Side.Bid, 0, p10001, eth.QtyScale),
            new(21 * sec, 21 * sec, MarketEventKind.Trade, 2, 255, Side.Ask, 1, p100, eth.QtyScale),
            new(22 * sec, 22 * sec, MarketEventKind.Trade, 3, 255, Side.Ask, 1, p9999, eth.QtyScale),
        };

        using var metaModel = new AlwaysApproveMetaModel();
        var runner = new TradesOnlyReplayRunner(eth, sim);
        var (_, acc) = runner.RunDayReplay(trades, new List<DollarBarRecord> { bar }, metaModel, "tt_test");

        Assert.Single(acc.Fills);
        Assert.Equal((byte)0, acc.Fills[0].LiquidityFlag); // MAKER
        Assert.Equal(p100, acc.Fills[0].FillPriceRaw);
        Assert.Equal(22 * sec, acc.Fills[0].TsExecutionNs); // Filled at 22s (99.99), NOT 21s (100.00)!
    }

    // 13. 8h Perpetual Funding Rate Settlement Accounting
    [Fact]
    public void Test13_FundingSettlementAccounting()
    {
        var (inst, sim, _) = LoadConfigs();
        var eth = inst["ETHUSDT_PERP"];
        var accLong = new AccountingEngine(eth, sim, "fund_long");
        var accShort = new AccountingEngine(eth, sim, "fund_short");

        long price = 2000 * eth.PriceScale; // $2,000 ETH
        long qty = eth.QtyScale;            // 1.0 ETH -> notional = $2,000

        // Open Long 1 ETH and Short 1 ETH
        accLong.ApplyFill(1, Side.Bid, OrderType.Limit, true, price, qty, price, 0, 0, 0, 0, ExitReason.Entry);
        accShort.ApplyFill(2, Side.Ask, OrderType.Limit, true, price, qty, price, 0, 0, 0, 0, ExitReason.Entry);

        // Positive funding rate of +1.00 bps (0.01% of $2,000 = $0.20): Long pays -$0.20, Short receives +$0.20
        Int128 longFund = accLong.ApplyFundingSettlement(price, fundingRateBps: 1.0f);
        Int128 shortFund = accShort.ApplyFundingSettlement(price, fundingRateBps: 1.0f);

        Assert.Equal(-(Int128)(20_000_000L), longFund);  // -$0.20 * 10^8
        Assert.Equal((Int128)(20_000_000L), shortFund);  // +$0.20 * 10^8
        Assert.Equal(longFund, accLong.TotalFundingQuoteRaw);
        Assert.Equal(shortFund, accShort.TotalFundingQuoteRaw);
    }

    private sealed class AlwaysApproveMetaModel : IMetaInferenceModel
    {
        public ModelMetadata Metadata { get; } = new() { K1Tp = 2.0, K2Sl = 1.0, Classes = new() { 0, 1 } };
        public double PredictMetaProb(in DollarBarRecord bar) => 0.90;
        public void Dispose() { }
    }

    private static List<MarketEvent> BuildSyntheticBtcStream(InstrumentConfig btc, long startNs, int steps)
    {
        var list = new List<MarketEvent>();
        long basePrice = 100_000L * btc.PriceScale;
        long tick = btc.TickSizeRaw;
        long qty = 10L * btc.QtyScale;

        // Initial snapshot
        list.Add(new MarketEvent(startNs, startNs, MarketEventKind.Snapshot, 1, 0, Side.Bid, 2, basePrice, qty));
        list.Add(new MarketEvent(startNs, startNs, MarketEventKind.Snapshot, 1, 1, Side.Bid, 2, basePrice - tick, qty));
        list.Add(new MarketEvent(startNs, startNs, MarketEventKind.Snapshot, 1, 1, Side.Ask, 2, basePrice + tick, qty));
        list.Add(new MarketEvent(startNs, startNs, MarketEventKind.Snapshot, 1, 2, Side.Ask, 2, basePrice + 2 * tick, qty));

        ulong seq = 2;
        for (int i = 1; i <= steps; i++)
        {
            long t = startNs + i * 300_000_000L; // 300ms apart (> 250ms throttle)
            long bidQty = (i % 2 == 0) ? 15 * btc.QtyScale : 5 * btc.QtyScale;
            list.Add(new MarketEvent(t, t, MarketEventKind.DeltaUpdate, seq++, 3, Side.Bid, 2, basePrice, bidQty));
            list.Add(new MarketEvent(t + 10_000_000L, t + 10_000_000L, MarketEventKind.Trade, (ulong)i, 255, Side.Bid, 0, basePrice + tick, 1 * btc.QtyScale));
        }

        return list;
    }

    // -------------------------------------------------------------------------
    // TEST 14: Continuous Multi-Day Carry-Over (Position crosses 00:00 UTC)
    // -------------------------------------------------------------------------
    [Fact]
    public async Task Test14_MultiDayCarryOver()
    {
        var instruments = ConfigLoader.LoadInstruments(Path.Combine(ConfigDir, "instruments.yaml"));
        var sim = ConfigLoader.LoadSimulation(Path.Combine(ConfigDir, "simulation.yaml"));
        var eth = instruments["ETHUSDT_PERP"];

        long day1StartNs = new DateTimeOffset(2026, 6, 1, 0, 0, 0, TimeSpan.Zero).ToUnixTimeMilliseconds() * 1_000_000L;
        long day2StartNs = new DateTimeOffset(2026, 6, 2, 0, 0, 0, TimeSpan.Zero).ToUnixTimeMilliseconds() * 1_000_000L;
        long t2330 = day1StartNs + (23L * 3600 + 30L * 60) * 1_000_000_000L;
        long t2355 = day1StartNs + (23L * 3600 + 55L * 60) * 1_000_000_000L;
        long t0015 = day2StartNs + (15L * 60) * 1_000_000_000L;
        long t0115 = day2StartNs + (1L * 3600 + 15L * 60) * 1_000_000_000L;

        long basePx = 3000L * eth.PriceScale; // $3,000.00
        long tpCrossPx = 3050L * eth.PriceScale; // +$50 (> TP of 1.5 * $10 ATR = $15)

        // Day 1: signal closes at 23:30 UTC, trade-through fills Long at 23:30:05 UTC, stays open at 23:55 UTC
        var day1Trades = new List<MarketEvent>
        {
            new(t2330, t2330, MarketEventKind.Trade, 1, 255, Side.Bid, 0, basePx, eth.OrderQtyRaw),
            new(t2330 + 5_000_000_000L, t2330 + 5_000_000_000L, MarketEventKind.Trade, 2, 255, Side.Ask, 1, basePx - 2 * eth.TickSizeRaw, eth.OrderQtyRaw),
            new(t2355, t2355, MarketEventKind.Trade, 3, 255, Side.Bid, 0, basePx + 2L * eth.PriceScale, eth.OrderQtyRaw),
        };
        var day1Bars = new List<DollarBarRecord>
        {
            new(1, t2330 - 600_000_000_000L, t2330, t2330 + eth.FeedLatencyNs,
                basePx, basePx, basePx, basePx, eth.OrderQtyRaw, 0, eth.OrderQtyRaw, 0, 1, false,
                0.5f, 0.5f, 2.0f, 1.0f, 0f, 0f, 0f, 0f, 0f, 6f, 0f, 1f, 10.0, 1) // PrimarySignal=+1, ATR=$10
        };

        // Day 2: crosses midnight intact, MTM at 00:15 UTC still open, hits TP at 01:15 UTC
        var day2Trades = new List<MarketEvent>
        {
            new(t0015, t0015, MarketEventKind.Trade, 4, 255, Side.Bid, 0, basePx + 5L * eth.PriceScale, eth.OrderQtyRaw),
            new(t0115, t0115, MarketEventKind.Trade, 5, 255, Side.Bid, 0, tpCrossPx, eth.OrderQtyRaw),
        };
        var day2Bars = new List<DollarBarRecord>
        {
            new(2, day2StartNs, t0015, t0015 + eth.FeedLatencyNs,
                basePx, basePx + 5L * eth.PriceScale, basePx, basePx + 5L * eth.PriceScale, eth.OrderQtyRaw, 0, eth.OrderQtyRaw, 0, 1, false,
                0.9f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 6f, 0f, 1f, 10.0, 0),
        };

        var runner = new TradesOnlyReplayRunner(eth, sim, EntryExecMode.MakerTradeThrough, contrarian: false, verticalBarsOverride: 12);
        var model = new BypassMetaModel(k1Tp: 1.5, k2Sl: 1.0);
        var days = new List<(IReadOnlyList<MarketEvent>, IReadOnlyList<DollarBarRecord>)>
        {
            (day1Trades, day1Bars),
            (day2Trades, day2Bars)
        };

        var (sum1, acc1) = runner.RunMultiDayReplay(days, model, "test14_carryover");
        var (sum2, acc2) = runner.RunMultiDayReplay(days, model, "test14_carryover");

        // (a) Exactly 2 fills: ENTRY on Day 1, TP on Day 2
        Assert.Equal(2, acc1.Fills.Count);
        Assert.Equal("ENTRY", acc1.Fills[0].ExitReason);
        Assert.True(acc1.Fills[0].TsExecutionNs < day2StartNs);
        Assert.Equal("TP", acc1.Fills[1].ExitReason);
        Assert.True(acc1.Fills[1].TsExecutionNs >= day2StartNs);

        // (b) Position carried across 00:00 UTC intact (00:15 UTC bar MTM snapshot still has open position)
        var snapDay2Open = acc1.EquitySnapshots.First(s => s.TsNs == t0015);
        Assert.Equal(eth.OrderQtyRaw, snapDay2Open.NetPositionRaw);
        Assert.True(snapDay2Open.UnrealizedPnlQuoteRaw > 0);
        Assert.Equal(0L, acc1.NetPositionRaw); // Closed at TP on Day 2

        // (c) Realized PnL settled positively on Day 2
        Assert.True(acc1.RealizedPnlQuoteRaw > 0);
        Assert.Equal(sum1.FinalEquityQuoteRaw, sum2.FinalEquityQuoteRaw);

        // (d) Bit-for-bit SHA-256 determinism across two runs
        string tmpDir = Path.Combine(Path.GetTempPath(), $"qengine_t14_{Guid.NewGuid():N}");
        try
        {
            string f1 = Path.Combine(tmpDir, "fills1.parquet");
            string f2 = Path.Combine(tmpDir, "fills2.parquet");
            string e1 = Path.Combine(tmpDir, "eq1.parquet");
            string e2 = Path.Combine(tmpDir, "eq2.parquet");
            await ParquetWriters.WriteFillsAsync(f1, acc1.Fills);
            await ParquetWriters.WriteFillsAsync(f2, acc2.Fills);
            await ParquetWriters.WriteEquityCurveAsync(e1, acc1.EquitySnapshots);
            await ParquetWriters.WriteEquityCurveAsync(e2, acc2.EquitySnapshots);

            static string Sha256Hex(string p) => Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(p)));
            Assert.Equal(Sha256Hex(f1), Sha256Hex(f2));
            Assert.Equal(Sha256Hex(e1), Sha256Hex(e2));
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, true);
        }
    }

    // -------------------------------------------------------------------------
    // TEST 15: Dukascopy EURUSD Real L1 Execution, Int128 Commission & 16:30 EOD_FLATTEN
    // -------------------------------------------------------------------------
    [Fact]
    public void Test15_DukascopyL1Execution()
    {
        var instruments = ConfigLoader.LoadInstruments(Path.Combine(ConfigDir, "instruments.yaml"));
        var sim = ConfigLoader.LoadSimulation(Path.Combine(ConfigDir, "simulation.yaml"));
        var eur = instruments["EURUSD"];

        var runner = new QuotesOnlyReplayRunner(eur, sim, slippageRaw: 1, minAsianRangeRaw: 100, compressionRatioMax: 0.75, maxSpreadBps: 1.5, tpMult: 1.5, slMult: 0.75);
        var session = runner.CreateSession("test15_eurusd_l1");

        // 14 warmup trading days with 80 pips (800 pipettes) daily range -> daily_atr_14 = 800
        for (int d = 0; d < 14; d++)
        {
            long dayNs = new DateTimeOffset(2026, 5, 10 + d, 0, 0, 0, TimeSpan.Zero).ToUnixTimeMilliseconds() * 1_000_000L;
            var wQuotes = new List<L1QuoteEvent>
            {
                new(dayNs + 3600_000_000_000L, 110_000, 110_010, 100, 100),
                new(dayNs + 10 * 3600_000_000_000L, 110_800, 110_810, 100, 100),
                new(dayNs + 16 * 3600_000_000_000L, 110_400, 110_410, 100, 100),
            };
            session.ProcessDay(wQuotes, isWarmup: true);
        }

        // Day 15 (Long breakout -> TP):
        // Asian session (00:00-06:59 UTC): bid low = 110_000, ask high = 110_200 -> asian_range = 200 (< 0.75 * 800 = 600, >= 100)
        long d15 = new DateTimeOffset(2026, 6, 1, 0, 0, 0, TimeSpan.Zero).ToUnixTimeMilliseconds() * 1_000_000L;
        long h(long hrs, long mins = 0, long secs = 0) => d15 + (hrs * 3600L + mins * 60L + secs) * 1_000_000_000L;

        var day15Quotes = new List<L1QuoteEvent>
        {
            new(h(1, 0), 110_000, 110_010, 100, 100),      // asian_low = 110_000
            new(h(5, 0), 110_190, 110_200, 100, 100),      // asian_high = 110_200 (range = 200)
            new(h(7, 10), 110_240, 110_250, 100, 100),     // 07:00-07:15 bar mid = 110_245 > 110_200, spread = 0.91 bps <= 1.5
            new(h(7, 15, 0), 110_245, 110_255, 100, 100),  // triggers 07:15 bar close -> schedules Long entry (+35..40ms)
            new(h(7, 15, 1), 110_250, 110_260, 100, 100),  // fills Long at ask_raw + 1 = 110_261 (TP = 110_261 + 300 = 110_561)
            new(h(10, 0), 110_570, 110_580, 100, 100),     // bid_raw=110_570 >= 110_561 -> TP exit at bid_raw - 1 = 110_569
        };
        session.ProcessDay(day15Quotes, isWarmup: false);

        Assert.Equal(2, session.Accounting.Fills.Count);
        var entry1 = session.Accounting.Fills[0];
        var exit1 = session.Accounting.Fills[1];
        Assert.Equal("ENTRY", entry1.ExitReason);
        Assert.Equal((byte)Side.Bid, entry1.Side);
        Assert.Equal(110_261L, entry1.FillPriceRaw); // strictly ask_raw (110_260) + 1 pipette
        Assert.Equal(350L, entry1.FeeQuoteRaw);      // $0.035 * 10^4 per micro-lot per side
        Assert.Equal("TP", exit1.ExitReason);
        Assert.Equal(110_569L, exit1.FillPriceRaw);  // strictly bid_raw (110_570) - 1 pipette
        Assert.Equal(350L, exit1.FeeQuoteRaw);       // $0.070 round-trip total commission

        // Day 16 (Short breakout -> EOD_FLATTEN at 16:30 UTC):
        long d16 = new DateTimeOffset(2026, 6, 2, 0, 0, 0, TimeSpan.Zero).ToUnixTimeMilliseconds() * 1_000_000L;
        long h2(long hrs, long mins = 0, long secs = 0) => d16 + (hrs * 3600L + mins * 60L + secs) * 1_000_000_000L;

        var day16Quotes = new List<L1QuoteEvent>
        {
            new(h2(1, 0), 110_500, 110_510, 100, 100),     // asian_low = 110_500
            new(h2(5, 0), 110_690, 110_700, 100, 100),     // asian_high = 110_700 (range = 200)
            new(h2(7, 10), 110_450, 110_460, 100, 100),    // mid = 110_455 < 110_500 -> Short breakout
            new(h2(7, 15, 0), 110_445, 110_455, 100, 100), // closes 07:15 bar
            new(h2(7, 15, 1), 110_440, 110_450, 100, 100), // fills Short at bid_raw - 1 = 110_439
            new(h2(16, 30, 0), 110_390, 110_400, 100, 100),// 16:30 UTC -> mandatory EOD_FLATTEN at ask_raw + 1 = 110_401
            new(h2(18, 0, 0), 110_900, 110_910, 100, 100), // post-flatten move has zero effect
        };
        session.ProcessDay(day16Quotes, isWarmup: false);

        Assert.Equal(4, session.Accounting.Fills.Count);
        var entry2 = session.Accounting.Fills[2];
        var exit2 = session.Accounting.Fills[3];
        Assert.Equal("ENTRY", entry2.ExitReason);
        Assert.Equal((byte)Side.Ask, entry2.Side);
        Assert.Equal(110_439L, entry2.FillPriceRaw); // strictly bid_raw (110_440) - 1 pipette
        Assert.Equal("EOD_FLATTEN", exit2.ExitReason);
        Assert.Equal(110_401L, exit2.FillPriceRaw);  // strictly ask_raw (110_400) + 1 pipette
        Assert.Equal(0L, session.Accounting.NetPositionRaw); // flat overnight
        Assert.Equal(1400L, (long)session.Accounting.TotalFeesQuoteRaw); // 4 fills * $0.035 = $0.14
    }
}

