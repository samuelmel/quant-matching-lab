using Parquet;
using Parquet.Data;
using Parquet.Schema;

namespace QuantEngine;

public readonly record struct FundingPoint(long TsEffectiveNs, float FundingRateBps);

public readonly record struct DollarBarRecord(
    long BarId,
    long TsOpenNs,
    long TsCloseNs,
    long TsVisibleNs,
    long OpenRaw,
    long HighRaw,
    long LowRaw,
    long CloseRaw,
    long VolumeRaw,
    long NotionalQuoteRaw,
    long BuyVolumeRaw,
    long SellVolumeRaw,
    int TradeCount,
    bool ClosedByTimeout,
    // Causal DollarBar features (computed strictly at bar close)
    float VolCompression,    // ATR_4 / ATR_24
    float CvdBarNorm,        // (buy_vol - sell_vol) / total_vol
    float CvdZscore20,       // Z-score of cumulative CVD over 20 bars
    float AbsorptionScore,   // |cvd_bar_norm| / (|ret_1| + 1e-6)
    float FundingRateBps,    // Latest settled funding with ts_effective_ns <= ts_close_ns
    float FundingZscore30,   // Z-score over last 30 funding settlements
    float Ret1,              // Log return over 1 bar
    float Ret4,              // Log return over 4 bars
    float Ret12,             // Log return over 12 bars
    float BarDurationLog,    // ln(duration_s)
    float HourSin,           // sin(2*pi*hour_utc/24)
    float HourCos,           // cos(2*pi*hour_utc/24)
    double Atr12F64,         // ATR_12 in real price units (for Triple Barrier TP/SL)
    sbyte PrimarySignal      // Causal Primary Model: +1 (Long), -1 (Short), 0 (None)
);

/// <summary>
/// Builds adaptive Dollar Bars (15-30m target, ~64 bars/day) from 100% real trades
/// with zero look-ahead bias:
///   - Day D's dollar threshold = median(daily notional of strictly previous lookback days < D) / target_bars_per_day
///   - Accumulates notional in Int128 tick-by-tick; closes on threshold or max_bar_duration_s timeout
///   - Computes all 12 causal DollarBar features + Primary Causal Model signal identically for export-bars and replay-bars
/// </summary>
public sealed class DollarBarBuilder
{
    private readonly InstrumentConfig _cfg;
    private readonly DollarBarsConfig _barCfg;
    private readonly long _feedLatencyNs;

    private long _nextBarId = 1;
    private readonly List<double> _trueRanges = new();
    private readonly List<double> _closePrices = new();
    private readonly List<double> _cumCvdHistory = new();
    private double _runningCumCvd;
    private double _prevClosePrice;
    private bool _hasPrevBar;

    public DollarBarBuilder(InstrumentConfig cfg, SimulationConfig sim)
    {
        _cfg = cfg;
        _barCfg = sim.DollarBars;
        _feedLatencyNs = cfg.FeedLatencyNs;
    }

    /// <summary>
    /// Computes Day D's dollar threshold strictly from previous days' total notionals (zero look-ahead).
    /// </summary>
    public static Int128 ComputeCausalDailyThreshold(
        IReadOnlyList<Int128> previousDaysNotionals,
        int targetBarsPerDay,
        Int128 fallbackThresholdQuoteRaw)
    {
        if (previousDaysNotionals.Count == 0 || targetBarsPerDay <= 0)
            return fallbackThresholdQuoteRaw;

        var sorted = new List<Int128>(previousDaysNotionals);
        sorted.Sort();
        Int128 median = sorted.Count % 2 == 1
            ? sorted[sorted.Count / 2]
            : (sorted[sorted.Count / 2 - 1] + sorted[sorted.Count / 2]) / 2;

        Int128 threshold = median / targetBarsPerDay;
        return threshold > 0 ? threshold : fallbackThresholdQuoteRaw;
    }

    public static Int128 ComputeDayTotalNotional(InstrumentConfig cfg, IReadOnlyList<MarketEvent> trades)
    {
        Int128 total = 0;
        for (int i = 0; i < trades.Count; i++)
        {
            var t = trades[i];
            if (t.Priority != MarketEventKind.Trade) continue;
            total += FixedPoint.CalcNotionalQuoteRaw(cfg, t.PriceRaw, t.QtyRaw);
        }
        return total;
    }

    public static (float LatestFundingBps, float FundingZscore30) LookupCausalFunding(
        IReadOnlyList<FundingPoint> fundingHistory,
        long tsCloseNs)
    {
        if (fundingHistory.Count == 0) return (0f, 0f);

        // Binary search for last index with TsEffectiveNs <= tsCloseNs (strictly causal)
        int lo = 0, hi = fundingHistory.Count - 1, idx = -1;
        while (lo <= hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (fundingHistory[mid].TsEffectiveNs <= tsCloseNs)
            {
                idx = mid;
                lo = mid + 1;
            }
            else
            {
                hi = mid - 1;
            }
        }

        if (idx < 0) return (0f, 0f);
        float latest = fundingHistory[idx].FundingRateBps;

        int start = Math.Max(0, idx - 29);
        int count = idx - start + 1;
        if (count < 2) return (latest, 0f);

        double sum = 0;
        for (int i = start; i <= idx; i++) sum += fundingHistory[i].FundingRateBps;
        double mean = sum / count;

        double varSum = 0;
        for (int i = start; i <= idx; i++)
        {
            double d = fundingHistory[i].FundingRateBps - mean;
            varSum += d * d;
        }
        double std = Math.Sqrt(varSum / (count - 1));
        float z = std > 1e-6 ? (float)((latest - mean) / std) : 0f;
        return (latest, z);
    }

    public List<DollarBarRecord> BuildBarsForDay(
        IReadOnlyList<MarketEvent> trades,
        Int128 dollarThresholdQuoteRaw,
        IReadOnlyList<FundingPoint> fundingHistory)
    {
        var bars = new List<DollarBarRecord>(96);
        int timeoutCount = 0;

        bool barOpen = false;
        long tsOpen = 0, tsClose = 0;
        long openRaw = 0, highRaw = 0, lowRaw = 0, closeRaw = 0;
        long volRaw = 0, buyVolRaw = 0, sellVolRaw = 0;
        Int128 notional = 0;
        int tradeCount = 0;

        for (int i = 0; i < trades.Count; i++)
        {
            var t = trades[i];
            if (t.Priority != MarketEventKind.Trade) continue;

            if (!barOpen)
            {
                barOpen = true;
                tsOpen = t.TsExchangeNs;
                tsClose = t.TsExchangeNs;
                openRaw = highRaw = lowRaw = closeRaw = t.PriceRaw;
                volRaw = buyVolRaw = sellVolRaw = 0;
                notional = 0;
                tradeCount = 0;
            }

            // Check timeout before or with current tick
            bool timedOut = (t.TsExchangeNs - tsOpen) >= _barCfg.MaxBarDurationNs;

            tsClose = t.TsExchangeNs;
            if (t.PriceRaw > highRaw) highRaw = t.PriceRaw;
            if (t.PriceRaw < lowRaw) lowRaw = t.PriceRaw;
            closeRaw = t.PriceRaw;
            volRaw += t.QtyRaw;
            if (t.AggressorSideRaw == 0) buyVolRaw += t.QtyRaw;
            else if (t.AggressorSideRaw == 1) sellVolRaw += t.QtyRaw;
            notional += FixedPoint.CalcNotionalQuoteRaw(_cfg, t.PriceRaw, t.QtyRaw);
            tradeCount++;

            if (notional >= dollarThresholdQuoteRaw || timedOut)
            {
                bool closedByTimeout = timedOut && notional < dollarThresholdQuoteRaw;
                if (closedByTimeout) timeoutCount++;

                bars.Add(FinalizeBar(
                    tsOpen, tsClose, openRaw, highRaw, lowRaw, closeRaw,
                    volRaw, (long)Int128.Min(notional, long.MaxValue),
                    buyVolRaw, sellVolRaw, tradeCount, closedByTimeout, fundingHistory));

                barOpen = false;
            }
        }

        if (bars.Count > 0)
        {
            double timeoutPct = 100.0 * timeoutCount / bars.Count;
            if (timeoutPct > 10.0)
            {
                Console.Error.WriteLine($"[DollarBarBuilder] WARNING: {timeoutPct:F1}% of bars closed by timeout ({timeoutCount}/{bars.Count} > 10%). Recalibrate target_bars_per_day.");
            }
        }

        return bars;
    }

    private DollarBarRecord FinalizeBar(
        long tsOpen, long tsClose,
        long openRaw, long highRaw, long lowRaw, long closeRaw,
        long volRaw, long notionalQuoteRaw,
        long buyVolRaw, long sellVolRaw,
        int tradeCount, bool closedByTimeout,
        IReadOnlyList<FundingPoint> fundingHistory)
    {
        double ps = _cfg.PriceScale;
        double high = highRaw / ps;
        double low = lowRaw / ps;
        double close = closeRaw / ps;

        double tr = _hasPrevBar
            ? Math.Max(high - low, Math.Max(Math.Abs(high - _prevClosePrice), Math.Abs(low - _prevClosePrice)))
            : (high - low);
        _trueRanges.Add(tr);
        _closePrices.Add(close);

        double atr4 = MeanTail(_trueRanges, 4);
        double atr12 = MeanTail(_trueRanges, 12);
        double atr24 = MeanTail(_trueRanges, 24);
        float volComp = atr24 > 1e-9 ? (float)(atr4 / atr24) : 1.0f;

        float cvdBarNorm = volRaw > 0 ? (float)((double)(buyVolRaw - sellVolRaw) / volRaw) : 0f;
        _runningCumCvd += (double)(buyVolRaw - sellVolRaw) / _cfg.QtyScale;
        _cumCvdHistory.Add(_runningCumCvd);
        float cvdZ20 = ZScoreTail(_cumCvdHistory, 20);

        float ret1 = LogReturnBack(_closePrices, 1);
        float ret4 = LogReturnBack(_closePrices, 4);
        float ret12 = LogReturnBack(_closePrices, 12);
        float absorption = Math.Abs(cvdBarNorm) / (Math.Abs(ret1) + 1e-6f);
        // Clamp extreme absorption spikes for tree stability
        if (absorption > 10_000f) absorption = 10_000f;

        var (fundingBps, fundingZ30) = LookupCausalFunding(fundingHistory, tsClose);

        double durSec = Math.Max(1.0, (tsClose - tsOpen) / 1_000_000_000.0);
        float barDurLog = (float)Math.Log(durSec);

        var utcClose = InstrumentConfig.UnixNanosToUtc(tsClose);
        double hourAngle = 2.0 * Math.PI * (utcClose.Hour + utcClose.Minute / 60.0) / 24.0;
        float hourSin = (float)Math.Sin(hourAngle);
        float hourCos = (float)Math.Cos(hourAngle);

        // Causal Primary Model: volatility compression + strong directional flow (CVD z-score)
        sbyte primarySignal = 0;
        if (_trueRanges.Count >= 24 && volComp < _barCfg.PrimaryVolCompMax)
        {
            if (cvdZ20 > _barCfg.PrimaryCvdZscoreMin) primarySignal = 1;
            else if (cvdZ20 < -_barCfg.PrimaryCvdZscoreMin && _cfg.AllowShort) primarySignal = -1;
        }

        _prevClosePrice = close;
        _hasPrevBar = true;

        return new DollarBarRecord(
            _nextBarId++,
            tsOpen,
            tsClose,
            tsClose + _feedLatencyNs,
            openRaw,
            highRaw,
            lowRaw,
            closeRaw,
            volRaw,
            notionalQuoteRaw,
            buyVolRaw,
            sellVolRaw,
            tradeCount,
            closedByTimeout,
            volComp,
            cvdBarNorm,
            cvdZ20,
            absorption,
            fundingBps,
            fundingZ30,
            ret1,
            ret4,
            ret12,
            barDurLog,
            hourSin,
            hourCos,
            atr12,
            primarySignal);
    }

    public static float ExtractBarFeature(in DollarBarRecord bar, string name) => name switch
    {
        "vol_compression" => bar.VolCompression,
        "cvd_bar_norm" => bar.CvdBarNorm,
        "cvd_zscore_20" => bar.CvdZscore20,
        "absorption_score" => bar.AbsorptionScore,
        "funding_rate_bps" => bar.FundingRateBps,
        "funding_zscore_30" => bar.FundingZscore30,
        "ret_1" => bar.Ret1,
        "ret_4" => bar.Ret4,
        "ret_12" => bar.Ret12,
        "bar_duration_log" => bar.BarDurationLog,
        "hour_sin" => bar.HourSin,
        "hour_cos" => bar.HourCos,
        "primary_signal" => bar.PrimarySignal,
        _ => throw new ArgumentException($"Unknown DollarBar feature '{name}'")
    };

    public static async Task<List<FundingPoint>> ReadFundingHistoryAsync(string fundingParquetPath)
    {
        var list = new List<FundingPoint>();
        if (!File.Exists(fundingParquetPath)) return list;

        using Stream fs = File.OpenRead(fundingParquetPath);
        using var reader = await ParquetReader.CreateAsync(fs);
        var schema = reader.Schema;
        var fTs = schema.FindDataField("ts_effective_ns");
        var fRate = schema.FindDataField("funding_rate_bps");

        for (int rg = 0; rg < reader.RowGroupCount; rg++)
        {
            using var rgr = reader.OpenRowGroupReader(rg);
            var tsData = (await rgr.ReadColumnAsync(fTs)).Data;
            var frData = (await rgr.ReadColumnAsync(fRate)).Data;

            long[] ts = tsData is long[] la ? la : Array.ConvertAll((long?[])tsData, v => v ?? 0L);
            float[] fr = frData is float[] fa ? fa : (frData is float?[] nfa
                ? Array.ConvertAll(nfa, v => v ?? 0f)
                : Array.ConvertAll((double[])frData, v => (float)v));

            for (int i = 0; i < ts.Length; i++)
                list.Add(new FundingPoint(ts[i], fr[i]));
        }

        list.Sort((a, b) => a.TsEffectiveNs.CompareTo(b.TsEffectiveNs));
        return list;
    }

    public static async Task WriteDollarBarsAsync(string outputPath, IReadOnlyList<DollarBarRecord> rows)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);

        var schema = new ParquetSchema(
            new DataField<long>("bar_id"),
            new DataField<long>("ts_open_ns"),
            new DataField<long>("ts_close_ns"),
            new DataField<long>("ts_visible_ns"),
            new DataField<long>("open_raw"),
            new DataField<long>("high_raw"),
            new DataField<long>("low_raw"),
            new DataField<long>("close_raw"),
            new DataField<long>("volume_raw"),
            new DataField<long>("notional_quote_raw"),
            new DataField<long>("buy_volume_raw"),
            new DataField<long>("sell_volume_raw"),
            new DataField<int>("trade_count"),
            new DataField<bool>("closed_by_timeout"),
            new DataField<float>("vol_compression"),
            new DataField<float>("cvd_bar_norm"),
            new DataField<float>("cvd_zscore_20"),
            new DataField<float>("absorption_score"),
            new DataField<float>("funding_rate_bps"),
            new DataField<float>("funding_zscore_30"),
            new DataField<float>("ret_1"),
            new DataField<float>("ret_4"),
            new DataField<float>("ret_12"),
            new DataField<float>("bar_duration_log"),
            new DataField<float>("hour_sin"),
            new DataField<float>("hour_cos"),
            new DataField<double>("atr_12_f64"),
            new DataField<sbyte>("primary_signal")
        );

        int n = rows.Count;
        var barId = new long[n];
        var tsOpen = new long[n];
        var tsClose = new long[n];
        var tsVis = new long[n];
        var open = new long[n];
        var high = new long[n];
        var low = new long[n];
        var close = new long[n];
        var vol = new long[n];
        var notional = new long[n];
        var buyVol = new long[n];
        var sellVol = new long[n];
        var tCount = new int[n];
        var byTo = new bool[n];
        var volComp = new float[n];
        var cvdNorm = new float[n];
        var cvdZ = new float[n];
        var absorb = new float[n];
        var fr = new float[n];
        var frZ = new float[n];
        var r1 = new float[n];
        var r4 = new float[n];
        var r12 = new float[n];
        var durLog = new float[n];
        var hSin = new float[n];
        var hCos = new float[n];
        var atr12 = new double[n];
        var pSig = new sbyte[n];

        for (int i = 0; i < n; i++)
        {
            var b = rows[i];
            barId[i] = b.BarId;
            tsOpen[i] = b.TsOpenNs;
            tsClose[i] = b.TsCloseNs;
            tsVis[i] = b.TsVisibleNs;
            open[i] = b.OpenRaw;
            high[i] = b.HighRaw;
            low[i] = b.LowRaw;
            close[i] = b.CloseRaw;
            vol[i] = b.VolumeRaw;
            notional[i] = b.NotionalQuoteRaw;
            buyVol[i] = b.BuyVolumeRaw;
            sellVol[i] = b.SellVolumeRaw;
            tCount[i] = b.TradeCount;
            byTo[i] = b.ClosedByTimeout;
            volComp[i] = b.VolCompression;
            cvdNorm[i] = b.CvdBarNorm;
            cvdZ[i] = b.CvdZscore20;
            absorb[i] = b.AbsorptionScore;
            fr[i] = b.FundingRateBps;
            frZ[i] = b.FundingZscore30;
            r1[i] = b.Ret1;
            r4[i] = b.Ret4;
            r12[i] = b.Ret12;
            durLog[i] = b.BarDurationLog;
            hSin[i] = b.HourSin;
            hCos[i] = b.HourCos;
            atr12[i] = b.Atr12F64;
            pSig[i] = b.PrimarySignal;
        }

        string tmpPath = outputPath + ".tmp";
        using (Stream fs = File.Create(tmpPath))
        using (var writer = await ParquetWriter.CreateAsync(schema, fs))
        {
            writer.CompressionMethod = CompressionMethod.Zstd;
            using var rg = writer.CreateRowGroup();
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[0], barId));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[1], tsOpen));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[2], tsClose));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[3], tsVis));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[4], open));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[5], high));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[6], low));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[7], close));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[8], vol));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[9], notional));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[10], buyVol));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[11], sellVol));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[12], tCount));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[13], byTo));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[14], volComp));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[15], cvdNorm));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[16], cvdZ));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[17], absorb));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[18], fr));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[19], frZ));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[20], r1));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[21], r4));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[22], r12));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[23], durLog));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[24], hSin));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[25], hCos));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[26], atr12));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[27], pSig));
        }
        File.Move(tmpPath, outputPath, overwrite: true);
    }

    private static double MeanTail(List<double> list, int window)
    {
        int n = list.Count;
        if (n == 0) return 0;
        int start = Math.Max(0, n - window);
        double sum = 0;
        for (int i = start; i < n; i++) sum += list[i];
        return sum / (n - start);
    }

    private static float ZScoreTail(List<double> list, int window)
    {
        int n = list.Count;
        if (n < 2) return 0f;
        int start = Math.Max(0, n - window);
        int count = n - start;
        double sum = 0;
        for (int i = start; i < n; i++) sum += list[i];
        double mean = sum / count;
        double varSum = 0;
        for (int i = start; i < n; i++)
        {
            double d = list[i] - mean;
            varSum += d * d;
        }
        double std = Math.Sqrt(varSum / (count - 1));
        return std > 1e-9 ? (float)((list[n - 1] - mean) / std) : 0f;
    }

    private static float LogReturnBack(List<double> closes, int lag)
    {
        int n = closes.Count;
        if (n <= lag) return 0f;
        double p0 = closes[n - 1 - lag];
        double p1 = closes[n - 1];
        if (p0 <= 0 || p1 <= 0) return 0f;
        return (float)Math.Log(p1 / p0);
    }
}
