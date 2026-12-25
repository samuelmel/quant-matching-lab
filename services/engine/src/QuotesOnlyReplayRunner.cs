using Parquet;

namespace QuantEngine;

public readonly record struct L1QuoteEvent(
    long TsExchangeNs,
    long BidRaw,
    long AskRaw,
    long BidQtyRaw,
    long AskQtyRaw);

public readonly record struct L1ReplaySummary(
    int QuotesProcessed,
    int DaysProcessed,
    int DaysQualified,
    int SignalsTriggered,
    int TotalFills,
    long FinalEquityQuoteRaw,
    int MaxDrawdownBps);

/// <summary>
/// Conservative L1 Quotes-Only Replay Engine for Forex ECN (Dukascopy real Bid/Ask ticks).
/// Implements the causal Asian Range Compression Breakout primary rule:
///   - Asian Session (00:00-06:59 UTC): asian_high = max(ask_raw), asian_low = min(bid_raw)
///   - Regime Compression Filter (strictly causal):
///       * asian_range &lt; 0.75 * daily_atr_14 (14 prior trading days, zero look-ahead)
///       * asian_range &gt;= 10 pips (100 pipettes at price_scale=100,000)
///       * spread_bps &lt;= 1.5 bps at breakout bar close
///   - Directional Trigger (07:00-13:00 UTC): 15-minute mid-price bars; max 1 trade per day
///       * Long: first 15m bar closing with close &gt; asian_high
///       * Short: first 15m bar closing with close &lt; asian_low
///   - ECN Execution (no Maker rebates):
///       * Buy executes at ask_raw + slippage_raw (1 pipette = 0.1 pip)
///       * Sell executes at bid_raw - slippage_raw (1 pipette = 0.1 pip)
///       * Fixed commission in Int128 ($3.50/std lot per side = $7.00 RT)
///   - Exits:
///       * TP: 1.5 * asian_range (Long when bid_raw &gt;= tp; Short when ask_raw &lt;= tp)
///       * SL: 0.75 * asian_range (Long when bid_raw &lt;= sl; Short when ask_raw &gt;= sl)
///       * EOD_FLATTEN: mandatory flatten at 16:30 UTC (no overnight swap / weekend gap)
/// </summary>
public sealed class QuotesOnlyReplayRunner
{
    private readonly InstrumentConfig _cfg;
    private readonly SimulationConfig _sim;
    private readonly long _slippageRaw;
    private readonly long _minAsianRangeRaw;
    private readonly double _compressionRatioMax;
    private readonly double _maxSpreadBps;
    private readonly double _tpMult;
    private readonly double _slMult;

    public QuotesOnlyReplayRunner(
        InstrumentConfig cfg,
        SimulationConfig sim,
        long slippageRaw = 1,            // 0.1 pip = 1 pipette at price_scale=100_000
        long minAsianRangeRaw = 100,     // 10 pips = 100 pipettes
        double compressionRatioMax = 0.75,
        double maxSpreadBps = 1.5,
        double tpMult = 1.5,
        double slMult = 0.75)
    {
        _cfg = cfg;
        _sim = sim;
        _slippageRaw = slippageRaw;
        _minAsianRangeRaw = minAsianRangeRaw;
        _compressionRatioMax = compressionRatioMax;
        _maxSpreadBps = maxSpreadBps;
        _tpMult = tpMult;
        _slMult = slMult;
    }

    public sealed class L1ReplaySession
    {
        private readonly QuotesOnlyReplayRunner _runner;
        private readonly InstrumentConfig _cfg;
        private readonly SimulationConfig _sim;
        private readonly DeterministicRng _rng;

        public AccountingEngine Accounting { get; }
        public int QuotesProcessed { get; private set; }
        public int DaysProcessed { get; private set; }
        public int DaysQualified { get; private set; }
        public int SignalsTriggered { get; private set; }

        // Causal 14-day True Range history (from prior completed trading days only)
        private readonly Queue<long> _dailyTrueRanges = new();
        private long _prevDayCloseMidRaw;

        private ulong _nextOrderId = 1;
        private int _consecutiveStops;
        private bool _killSwitch;
        private long _lastTsNs;
        private long _lastMidRaw;

        // Pending ECN entry order (delayed by feed_latency + order_latency + jitter)
        private bool _hasPendingEntry;
        private ulong _pendingOrderId;
        private Side _pendingSide;
        private long _pendingTsDecisionNs;
        private long _pendingTsReleaseNs;
        private long _pendingAsianRangeRaw;

        // Active position barriers
        private long _tpPriceRaw;
        private long _slPriceRaw;

        public L1ReplaySession(QuotesOnlyReplayRunner runner, string runId)
        {
            _runner = runner;
            _cfg = runner._cfg;
            _sim = runner._sim;
            _rng = new DeterministicRng(_sim.PrngSeed);
            Accounting = new AccountingEngine(_cfg, _sim, runId);
        }

        /// <summary>
        /// Feeds one UTC trading day of real L1 Bid/Ask quotes into the continuous multi-day session.
        /// If isWarmup == true, updates daily True Range history without trading or recording equity.
        /// </summary>
        public void ProcessDay(IReadOnlyList<L1QuoteEvent> quotes, bool isWarmup = false)
        {
            if (quotes.Count == 0) return;

            long firstTsNs = quotes[0].TsExchangeNs;
            DateTime utcDate = DateTimeOffset.FromUnixTimeMilliseconds(firstTsNs / 1_000_000L).UtcDateTime.Date;
            long dayStartNs = new DateTimeOffset(utcDate, TimeSpan.Zero).ToUnixTimeMilliseconds() * 1_000_000L;

            long asianEndNs = dayStartNs + 7L * 3600L * 1_000_000_000L;                   // 07:00:00 UTC
            long triggerEndNs = dayStartNs + 13L * 3600L * 1_000_000_000L;               // 13:00:00 UTC
            long eodFlattenNs = dayStartNs + (16L * 3600L + 30L * 60L) * 1_000_000_000L; // 16:30:00 UTC
            const long Bar15mNs = 15L * 60L * 1_000_000_000L;

            // Compute causal daily_atr_14 strictly from prior trading days
            double dailyAtr14Raw = _dailyTrueRanges.Count >= 14
                ? _dailyTrueRanges.Average()
                : 0.0;

            long dayHighMid = long.MinValue;
            long dayLowMid = long.MaxValue;
            long dayCloseMid = 0;

            if (isWarmup)
            {
                for (int i = 0; i < quotes.Count; i++)
                {
                    var q = quotes[i];
                    if (q.BidRaw <= 0 || q.AskRaw <= 0 || q.AskRaw < q.BidRaw) continue;
                    long mid = (q.BidRaw + q.AskRaw) / 2;
                    if (mid > dayHighMid) dayHighMid = mid;
                    if (mid < dayLowMid) dayLowMid = mid;
                    dayCloseMid = mid;
                }
                RecordDayTrueRange(dayHighMid, dayLowMid, dayCloseMid);
                return;
            }

            // Reset daily risk baselines at start of trading day (never reset open position)
            long firstMid = (quotes[0].BidRaw + quotes[0].AskRaw) / 2;
            if (DaysProcessed > 0 && firstMid > 0)
            {
                Accounting.ResetDailyRiskBaseline(firstMid);
                _consecutiveStops = 0;
                _killSwitch = false;
            }
            DaysProcessed++;

            long asianHighAsk = long.MinValue;
            long asianLowBid = long.MaxValue;
            bool asianEvaluated = false;
            bool dayQualified = false;
            long asianRangeRaw = 0;
            bool tradedToday = false;

            // 15m bar aggregation state
            long currentBucket = -1;
            long barCloseMid = 0;
            long barCloseBid = 0;
            long barCloseAsk = 0;

            for (int i = 0; i < quotes.Count; i++)
            {
                var q = quotes[i];
                if (q.BidRaw <= 0 || q.AskRaw <= 0 || q.AskRaw < q.BidRaw) continue;

                long nowNs = q.TsExchangeNs;
                long mid = (q.BidRaw + q.AskRaw) / 2;
                QuotesProcessed++;
                _lastTsNs = nowNs;
                _lastMidRaw = mid;

                if (mid > dayHighMid) dayHighMid = mid;
                if (mid < dayLowMid) dayLowMid = mid;
                dayCloseMid = mid;

                // 1. Track Asian session (00:00 - 06:59:59.999 UTC)
                if (nowNs < asianEndNs)
                {
                    if (q.AskRaw > asianHighAsk) asianHighAsk = q.AskRaw;
                    if (q.BidRaw < asianLowBid) asianLowBid = q.BidRaw;
                }
                else if (!asianEvaluated)
                {
                    asianEvaluated = true;
                    if (asianHighAsk > long.MinValue && asianLowBid < long.MaxValue && asianHighAsk > asianLowBid)
                    {
                        asianRangeRaw = asianHighAsk - asianLowBid;
                        bool atrReady = dailyAtr14Raw > 0.0;
                        if (atrReady
                            && asianRangeRaw >= _runner._minAsianRangeRaw
                            && asianRangeRaw < _runner._compressionRatioMax * dailyAtr14Raw)
                        {
                            dayQualified = true;
                            DaysQualified++;
                        }
                    }
                }

                // 2. Check pending delayed ECN entry execution
                if (_hasPendingEntry && nowNs >= _pendingTsReleaseNs)
                {
                    if (nowNs < eodFlattenNs && !_killSwitch && Accounting.NetPositionRaw == 0)
                    {
                        long fillPx = _pendingSide == Side.Bid
                            ? q.AskRaw + _runner._slippageRaw
                            : Math.Max(_cfg.TickSizeRaw, q.BidRaw - _runner._slippageRaw);
                        long refPx = _pendingSide == Side.Bid ? q.AskRaw : q.BidRaw;

                        Accounting.ApplyFill(
                            _pendingOrderId, _pendingSide, OrderType.Market, isMaker: false,
                            fillPx, _cfg.OrderQtyRaw, refPx,
                            _pendingTsDecisionNs, _pendingTsReleaseNs, nowNs, nowNs + _cfg.FeedLatencyNs,
                            ExitReason.Entry);

                        long tpDelta = Math.Max(_cfg.TickSizeRaw, (long)Math.Round(_runner._tpMult * _pendingAsianRangeRaw));
                        long slDelta = Math.Max(_cfg.TickSizeRaw, (long)Math.Round(_runner._slMult * _pendingAsianRangeRaw));
                        if (_pendingSide == Side.Bid)
                        {
                            _tpPriceRaw = fillPx + tpDelta;
                            _slPriceRaw = Math.Max(_cfg.TickSizeRaw, fillPx - slDelta);
                        }
                        else
                        {
                            _tpPriceRaw = Math.Max(_cfg.TickSizeRaw, fillPx - tpDelta);
                            _slPriceRaw = fillPx + slDelta;
                        }
                    }
                    _hasPendingEntry = false;
                }

                // 3. Check active position exits on every real L1 quote (EOD_FLATTEN -> SL -> TP)
                if (Accounting.NetPositionRaw != 0)
                {
                    bool isLong = Accounting.NetPositionRaw > 0;
                    Side exitSide = isLong ? Side.Ask : Side.Bid;
                    long exitQty = Math.Abs(Accounting.NetPositionRaw);

                    if (nowNs >= eodFlattenNs)
                    {
                        long fillPx = isLong
                            ? Math.Max(_cfg.TickSizeRaw, q.BidRaw - _runner._slippageRaw)
                            : q.AskRaw + _runner._slippageRaw;
                        long refPx = isLong ? q.BidRaw : q.AskRaw;
                        Accounting.ApplyFill(
                            _nextOrderId++, exitSide, OrderType.Market, isMaker: false,
                            fillPx, exitQty, refPx, nowNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs,
                            ExitReason.EodFlatten);
                        CheckDailyKillSwitch(mid);
                    }
                    else
                    {
                        bool hitSl = isLong ? (q.BidRaw <= _slPriceRaw) : (q.AskRaw >= _slPriceRaw);
                        bool hitTp = isLong ? (q.BidRaw >= _tpPriceRaw) : (q.AskRaw <= _tpPriceRaw);

                        if (hitSl)
                        {
                            long fillPx = isLong
                                ? Math.Max(_cfg.TickSizeRaw, q.BidRaw - _runner._slippageRaw)
                                : q.AskRaw + _runner._slippageRaw;
                            long refPx = isLong ? q.BidRaw : q.AskRaw;
                            Accounting.ApplyFill(
                                _nextOrderId++, exitSide, OrderType.Market, isMaker: false,
                                fillPx, exitQty, refPx, nowNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs,
                                ExitReason.StopLoss);
                            _consecutiveStops++;
                            CheckDailyKillSwitch(mid);
                        }
                        else if (hitTp)
                        {
                            long fillPx = isLong
                                ? Math.Max(_cfg.TickSizeRaw, q.BidRaw - _runner._slippageRaw)
                                : q.AskRaw + _runner._slippageRaw;
                            long refPx = isLong ? q.BidRaw : q.AskRaw;
                            Accounting.ApplyFill(
                                _nextOrderId++, exitSide, OrderType.Market, isMaker: false,
                                fillPx, exitQty, refPx, nowNs, nowNs, nowNs, nowNs + _cfg.FeedLatencyNs,
                                ExitReason.TakeProfit);
                            _consecutiveStops = 0;
                            CheckDailyKillSwitch(mid);
                        }
                    }
                }

                // 4. 15-minute bar rollover check (close previous 15m bar when bucket advances)
                long bucket = (nowNs - dayStartNs) / Bar15mNs;
                if (currentBucket >= 0 && bucket > currentBucket)
                {
                    long barCloseTsNs = dayStartNs + (currentBucket + 1) * Bar15mNs;
                    Accounting.RecordMarkToMarket(barCloseTsNs, barCloseMid);
                    CheckDailyKillSwitch(barCloseMid);

                    // Evaluate breakout trigger strictly on 15m bar closes within [07:15, 13:00] UTC
                    if (dayQualified
                        && !tradedToday
                        && !_hasPendingEntry
                        && Accounting.NetPositionRaw == 0
                        && !_killSwitch
                        && barCloseTsNs > asianEndNs
                        && barCloseTsNs <= triggerEndNs)
                    {
                        double spreadBps = barCloseMid > 0
                            ? ((double)(barCloseAsk - barCloseBid) / barCloseMid) * 10_000.0
                            : double.MaxValue;

                        if (spreadBps <= _runner._maxSpreadBps)
                        {
                            int sig = 0;
                            if (barCloseMid > asianHighAsk) sig = 1;
                            else if (barCloseMid < asianLowBid) sig = -1;

                            if (sig != 0)
                            {
                                tradedToday = true;
                                SignalsTriggered++;
                                long jitter = _cfg.JitterNs > 0 ? _rng.NextInt64Inclusive(_cfg.JitterNs) : 0;
                                _hasPendingEntry = true;
                                _pendingOrderId = _nextOrderId++;
                                _pendingSide = sig > 0 ? Side.Bid : Side.Ask;
                                _pendingTsDecisionNs = barCloseTsNs + _cfg.FeedLatencyNs;
                                _pendingTsReleaseNs = _pendingTsDecisionNs + _cfg.OrderLatencyNs + jitter;
                                _pendingAsianRangeRaw = asianRangeRaw;
                            }
                        }
                    }
                }

                currentBucket = bucket;
                barCloseMid = mid;
                barCloseBid = q.BidRaw;
                barCloseAsk = q.AskRaw;
            }

            // Safety EOD flatten if day's last quote occurred before 16:30 UTC (e.g., holiday early close)
            if (Accounting.NetPositionRaw != 0 && quotes.Count > 0)
            {
                var lastQ = quotes[^1];
                bool isLong = Accounting.NetPositionRaw > 0;
                Side exitSide = isLong ? Side.Ask : Side.Bid;
                long exitQty = Math.Abs(Accounting.NetPositionRaw);
                long fillPx = isLong
                    ? Math.Max(_cfg.TickSizeRaw, lastQ.BidRaw - _runner._slippageRaw)
                    : lastQ.AskRaw + _runner._slippageRaw;
                long refPx = isLong ? lastQ.BidRaw : lastQ.AskRaw;
                Accounting.ApplyFill(
                    _nextOrderId++, exitSide, OrderType.Market, isMaker: false,
                    fillPx, exitQty, refPx, lastQ.TsExchangeNs, lastQ.TsExchangeNs, lastQ.TsExchangeNs,
                    lastQ.TsExchangeNs + _cfg.FeedLatencyNs, ExitReason.EodFlatten);
            }
            _hasPendingEntry = false;

            if (dayCloseMid > 0)
            {
                Accounting.RecordMarkToMarket(_lastTsNs, dayCloseMid);
                RecordDayTrueRange(dayHighMid, dayLowMid, dayCloseMid);
            }
        }

        public L1ReplaySummary FinalizeSession()
        {
            if (QuotesProcessed > 0 && _lastMidRaw > 0)
            {
                Accounting.RecordMarkToMarket(_lastTsNs, _lastMidRaw);
            }

            return new L1ReplaySummary(
                QuotesProcessed,
                DaysProcessed,
                DaysQualified,
                SignalsTriggered,
                Accounting.Fills.Count,
                (long)Accounting.CalcTotalEquityQuoteRaw(_lastMidRaw),
                Accounting.MaxDrawdownBps);
        }

        private void RecordDayTrueRange(long dayHighMid, long dayLowMid, long dayCloseMid)
        {
            if (dayHighMid <= long.MinValue || dayLowMid >= long.MaxValue || dayCloseMid <= 0) return;
            long tr = dayHighMid - dayLowMid;
            if (_prevDayCloseMidRaw > 0)
            {
                tr = Math.Max(tr, Math.Abs(dayHighMid - _prevDayCloseMidRaw));
                tr = Math.Max(tr, Math.Abs(dayLowMid - _prevDayCloseMidRaw));
            }
            _prevDayCloseMidRaw = dayCloseMid;
            _dailyTrueRanges.Enqueue(tr);
            while (_dailyTrueRanges.Count > 14) _dailyTrueRanges.Dequeue();
        }

        private void CheckDailyKillSwitch(long markPx)
        {
            if (_killSwitch) return;
            Int128 eq = Accounting.CalcTotalEquityQuoteRaw(markPx);
            Int128 baseline = Accounting.DailyStartingEquityQuoteRaw;
            if (baseline > 0 && eq < baseline)
            {
                Int128 ddBps = FixedPoint.DivCeil((baseline - eq) * 10_000, baseline);
                if (ddBps >= _sim.Risk.MaxDailyDrawdownBps)
                    _killSwitch = true;
            }
        }
    }

    public L1ReplaySession CreateSession(string runId) => new L1ReplaySession(this, runId);

    public static async Task<List<L1QuoteEvent>> ReadL1QuotesAsync(string dirOrFile)
    {
        var result = new List<L1QuoteEvent>();
        string[] files;
        if (File.Exists(dirOrFile))
            files = new[] { dirOrFile };
        else if (Directory.Exists(dirOrFile))
            files = Directory.GetFiles(dirOrFile, "*.parquet").OrderBy(f => f, StringComparer.Ordinal).ToArray();
        else
            return result;

        foreach (var file in files)
        {
            await using var fs = File.OpenRead(file);
            using var reader = await ParquetReader.CreateAsync(fs);
            var fields = reader.Schema.GetDataFields().ToDictionary(f => f.Name, f => f);

            for (int rg = 0; rg < reader.RowGroupCount; rg++)
            {
                using var rgr = reader.OpenRowGroupReader(rg);
                var ts = AsLongArray((await rgr.ReadColumnAsync(fields["ts_exchange_ns"])).Data);
                var bid = AsLongArray((await rgr.ReadColumnAsync(fields["bid_raw"])).Data);
                var ask = AsLongArray((await rgr.ReadColumnAsync(fields["ask_raw"])).Data);
                var bidQty = AsLongArray((await rgr.ReadColumnAsync(fields["bid_qty_raw"])).Data);
                var askQty = AsLongArray((await rgr.ReadColumnAsync(fields["ask_qty_raw"])).Data);

                result.Capacity = Math.Max(result.Capacity, result.Count + ts.Length);
                for (int i = 0; i < ts.Length; i++)
                {
                    result.Add(new L1QuoteEvent(ts[i], bid[i], ask[i], bidQty[i], askQty[i]));
                }
            }
        }

        return result;
    }

    private static long[] AsLongArray(Array data)
    {
        if (data is long[] arr) return arr;
        if (data is long?[] narr)
        {
            var res = new long[narr.Length];
            for (int i = 0; i < narr.Length; i++) res[i] = narr[i] ?? 0L;
            return res;
        }
        throw new InvalidCastException($"Expected long[] or long?[], got {data.GetType().Name}");
    }
}
