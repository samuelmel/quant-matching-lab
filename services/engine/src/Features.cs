namespace QuantEngine;

public readonly record struct FeatureRow(
    long TsVisibleNs,
    string Symbol,
    byte BookCapability,
    long BestBidRaw,
    long BestAskRaw,
    double MidPriceF64,
    double MicroPriceF64,
    float SpreadBps,
    float ObiL1,
    float? ObiL5,
    float? ObiL10,
    float OfiL1,
    float? TradeImb5s,
    float? TradeImb15s,
    float? TradeImb60s,
    float? Cvd300s,
    float RealizedVol30s,
    float VolCompression,
    float FundingRateBps,
    float OiDeltaPct);

internal readonly record struct TradeWindowItem(long TsNs, long SignedQty);
internal readonly record struct MidReturnItem(long TsNs, double RetSq);

/// <summary>
/// Single source of truth for microstructure + derivatives feature extraction (L1/L2)
/// and inference throttling. Used identically by `export-features`, `replay`, and `paper-live`.
/// Includes: OBI (L1/L5/L10), OFI, Micro-Price, Spread, Trade Imbalance (5s/15s/60s),
/// CVD (300s), Volatility Compression (vol_30s / vol_300s), Funding Rate (bps), and OI Delta (%).
/// </summary>
public sealed class FeatureExtractor
{
    private readonly InstrumentConfig _cfg;
    private readonly long _minSampleIntervalNs;

    private long _lastSampleTsNs = long.MinValue;
    private long _prevBestBid;
    private long _prevBestBidQty;
    private long _prevBestAsk;
    private long _prevBestAskQty;
    private double _prevMidPrice;
    private bool _hasPrevBbo;

    private readonly Queue<TradeWindowItem> _trades5s = new();
    private readonly Queue<TradeWindowItem> _trades15s = new();
    private readonly Queue<TradeWindowItem> _trades60s = new();
    private readonly Queue<TradeWindowItem> _trades300s = new();
    private long _sumTrade5s;
    private long _sumTrade15s;
    private long _sumTrade60s;
    private long _sumTrade300s;
    private bool _sawKnownAggressor;

    private readonly Queue<MidReturnItem> _vol30s = new();
    private readonly Queue<MidReturnItem> _vol300s = new();
    private double _sumRetSq30s;
    private double _sumRetSq300s;

    // Latest derivatives state (Funding Rate in bps, Open Interest % delta)
    private float _fundingRateBps;
    private float _oiDeltaPct;

    public FeatureExtractor(InstrumentConfig cfg, SimulationConfig sim)
    {
        _cfg = cfg;
        _minSampleIntervalNs = sim.Sampling.MinSampleIntervalNs;
    }

    public void OnDerivativesUpdate(float fundingRateBps, float oiDeltaPct)
    {
        _fundingRateBps = fundingRateBps;
        _oiDeltaPct = oiDeltaPct;
    }

    public void OnTrade(long tsVisibleNs, long qtyRaw, byte aggressorSideRaw)
    {
        if (aggressorSideRaw == 2) return; // UNKNOWN
        _sawKnownAggressor = true;
        long signed = aggressorSideRaw == 0 ? qtyRaw : -qtyRaw;

        _trades5s.Enqueue(new TradeWindowItem(tsVisibleNs, signed));
        _sumTrade5s += signed;

        _trades15s.Enqueue(new TradeWindowItem(tsVisibleNs, signed));
        _sumTrade15s += signed;

        _trades60s.Enqueue(new TradeWindowItem(tsVisibleNs, signed));
        _sumTrade60s += signed;

        _trades300s.Enqueue(new TradeWindowItem(tsVisibleNs, signed));
        _sumTrade300s += signed;
    }

    private void PruneWindows(long nowNs)
    {
        long cut5 = nowNs - 5_000_000_000L;
        while (_trades5s.Count > 0 && _trades5s.Peek().TsNs < cut5)
            _sumTrade5s -= _trades5s.Dequeue().SignedQty;

        long cut15 = nowNs - 15_000_000_000L;
        while (_trades15s.Count > 0 && _trades15s.Peek().TsNs < cut15)
            _sumTrade15s -= _trades15s.Dequeue().SignedQty;

        long cut60 = nowNs - 60_000_000_000L;
        while (_trades60s.Count > 0 && _trades60s.Peek().TsNs < cut60)
            _sumTrade60s -= _trades60s.Dequeue().SignedQty;

        long cut300 = nowNs - 300_000_000_000L;
        while (_trades300s.Count > 0 && _trades300s.Peek().TsNs < cut300)
            _sumTrade300s -= _trades300s.Dequeue().SignedQty;

        long cutVol30 = nowNs - 30_000_000_000L;
        while (_vol30s.Count > 0 && _vol30s.Peek().TsNs < cutVol30)
            _sumRetSq30s -= _vol30s.Dequeue().RetSq;
        if (_sumRetSq30s < 0) _sumRetSq30s = 0;

        while (_vol300s.Count > 0 && _vol300s.Peek().TsNs < cut300)
            _sumRetSq300s -= _vol300s.Dequeue().RetSq;
        if (_sumRetSq300s < 0) _sumRetSq300s = 0;
    }

    /// <summary>
    /// Evaluates sample_policy and min_sample_interval_ms strictly on simulated tsVisibleNs.
    /// Returns a FeatureRow if sampled, otherwise null.
    /// </summary>
    public FeatureRow? TrySample(MarketBookL2 book, bool top10Changed, long tsVisibleNs, long nowExchangeNs)
    {
        if (book.Health != BookHealth.Healthy || !book.HasBbo) return null;
        if (!top10Changed) return null;

        if (_lastSampleTsNs != long.MinValue && (tsVisibleNs - _lastSampleTsNs) < _minSampleIntervalNs)
            return null;

        PruneWindows(tsVisibleNs);

        long bb = book.BestBidPrice;
        long bbQty = book.BestBidQty;
        long ba = book.BestAskPrice;
        long baQty = book.BestAskQty;

        double pBid = (double)bb / _cfg.PriceScale;
        double pAsk = (double)ba / _cfg.PriceScale;
        double mid = 0.5 * (pBid + pAsk);
        double denomBbo = (double)bbQty + baQty;
        double micro = denomBbo > 0
            ? (pAsk * bbQty + pBid * baQty) / denomBbo
            : mid;
        float spreadBps = mid > 0 ? (float)((pAsk - pBid) / mid * 10_000.0) : 0f;

        float obi1 = denomBbo > 0 ? (float)(((double)bbQty - baQty) / denomBbo) : 0f;
        float? obi5 = null;
        float? obi10 = null;

        if (_cfg.BookCapability == BookCapability.L2Full)
        {
            var (b5, a5) = book.GetTopNVolumes(5, nowExchangeNs);
            double d5 = (double)b5 + a5;
            obi5 = d5 > 0 ? (float)(((double)b5 - a5) / d5) : 0f;

            var (b10, a10) = book.GetTopNVolumes(10, nowExchangeNs);
            double d10 = (double)b10 + a10;
            obi10 = d10 > 0 ? (float)(((double)b10 - a10) / d10) : 0f;
        }

        float ofi1 = 0f;
        if (_hasPrevBbo)
        {
            double deltaBid = bb > _prevBestBid ? bbQty : (bb == _prevBestBid ? bbQty - _prevBestBidQty : -_prevBestBidQty);
            double deltaAsk = ba < _prevBestAsk ? baQty : (ba == _prevBestAsk ? baQty - _prevBestAskQty : -_prevBestAskQty);
            ofi1 = (float)((deltaBid - deltaAsk) / _cfg.QtyScale);

            if (_prevMidPrice > 0)
            {
                double ret = (mid - _prevMidPrice) / _prevMidPrice;
                double retSq = ret * ret;
                _vol30s.Enqueue(new MidReturnItem(tsVisibleNs, retSq));
                _sumRetSq30s += retSq;
                _vol300s.Enqueue(new MidReturnItem(tsVisibleNs, retSq));
                _sumRetSq300s += retSq;
            }
        }

        _prevBestBid = bb;
        _prevBestBidQty = bbQty;
        _prevBestAsk = ba;
        _prevBestAskQty = baQty;
        _prevMidPrice = mid;
        _hasPrevBbo = true;
        _lastSampleTsNs = tsVisibleNs;

        float? ti5 = _sawKnownAggressor ? (float)((double)_sumTrade5s / _cfg.QtyScale) : null;
        float? ti15 = _sawKnownAggressor ? (float)((double)_sumTrade15s / _cfg.QtyScale) : null;
        float? ti60 = _sawKnownAggressor ? (float)((double)_sumTrade60s / _cfg.QtyScale) : null;
        float? cvd300 = _sawKnownAggressor ? (float)((double)_sumTrade300s / _cfg.QtyScale) : null;

        double vol30 = Math.Sqrt(Math.Max(0.0, _sumRetSq30s));
        // Normalize 300s baseline to 30s scale (/ sqrt(10)) so ratio < 1.0 = volatility compression
        double vol300Norm = Math.Sqrt(Math.Max(0.0, _sumRetSq300s) / 10.0);
        float volComp = vol300Norm > 1e-9 ? (float)(vol30 / vol300Norm) : 1.0f;

        return new FeatureRow(
            tsVisibleNs,
            _cfg.Symbol,
            (byte)_cfg.BookCapability,
            bb,
            ba,
            mid,
            micro,
            spreadBps,
            obi1,
            obi5,
            obi10,
            ofi1,
            ti5,
            ti15,
            ti60,
            cvd300,
            (float)vol30,
            volComp,
            _fundingRateBps,
            _oiDeltaPct);
    }

    public static float ExtractNamedFeature(in FeatureRow row, string name) => name switch
    {
        "spread_bps" => row.SpreadBps,
        "obi_l1" => row.ObiL1,
        "obi_l5" => row.ObiL5 ?? 0f,
        "obi_l10" => row.ObiL10 ?? 0f,
        "ofi_l1" => row.OfiL1,
        "trade_imb_5s" => row.TradeImb5s ?? 0f,
        "trade_imb_15s" => row.TradeImb15s ?? 0f,
        "trade_imb_60s" => row.TradeImb60s ?? 0f,
        "cvd_300s" => row.Cvd300s ?? 0f,
        "realized_vol_30s" => row.RealizedVol30s,
        "vol_compression" => row.VolCompression,
        "funding_rate_bps" => row.FundingRateBps,
        "oi_delta_pct" => row.OiDeltaPct,
        "micro_minus_mid_bps" => row.MidPriceF64 > 0
            ? (float)((row.MicroPriceF64 - row.MidPriceF64) / row.MidPriceF64 * 10_000.0)
            : 0f,
        _ => throw new ArgumentException($"Unknown feature name '{name}'")
    };
}
