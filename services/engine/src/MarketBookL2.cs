namespace QuantEngine;

public enum Side : byte
{
    Bid = 0,
    Ask = 1
}

public enum BookHealth : byte
{
    Healthy = 0,
    Degraded = 1
}

public struct MarketLevel
{
    public long MarketQty;
    public long ShadowConsumed;
    public long ShadowExpiresNs;
    public long LastDeltaTsNs;

    public long EffectiveQty(long nowNs)
    {
        long consumed = nowNs >= ShadowExpiresNs ? 0 : ShadowConsumed;
        long eff = MarketQty - consumed;
        return eff > 0 ? eff : 0;
    }
}

internal sealed class DescendingLongComparer : IComparer<long>
{
    public static readonly DescendingLongComparer Instance = new();
    public int Compare(long x, long y) => y.CompareTo(x);
}

/// <summary>
/// L2 Market Book with descending bids comparer (never uses LINQ .Last() on SortedDictionary),
/// cached BestBid/BestAsk, Shadow Depletion with TTL, and sequence gap / crossed book detection.
/// </summary>
public sealed class MarketBookL2
{
    private readonly SortedDictionary<long, MarketLevel> _bids = new(DescendingLongComparer.Instance);
    private readonly SortedDictionary<long, MarketLevel> _asks = new();
    private readonly long _shadowTtlNs;

    public BookHealth Health { get; private set; } = BookHealth.Degraded;
    public ulong LastSequenceId { get; private set; }
    private bool _hasSequence;
    private bool _inSnapshot;

    public long BestBidPrice { get; private set; }
    public long BestBidQty { get; private set; }
    public long BestAskPrice { get; private set; }
    public long BestAskQty { get; private set; }
    public bool HasBbo => BestBidPrice > 0 && BestAskPrice > 0;

    public MarketBookL2(long shadowTtlNs)
    {
        _shadowTtlNs = shadowTtlNs;
    }

    public bool ApplyL2Event(byte eventType, Side side, long priceRaw, long qtyRaw, ulong sequenceId, long tsExchangeNs)
    {
        // 0 = SNAPSHOT_START, 1 = SNAPSHOT_LEVEL, 2 = SNAPSHOT_END, 3 = DELTA_UPDATE
        bool top10Changed = false;

        switch (eventType)
        {
            case 0: // SNAPSHOT_START
                _bids.Clear();
                _asks.Clear();
                _inSnapshot = true;
                _hasSequence = true;
                LastSequenceId = sequenceId;
                Health = BookHealth.Degraded;
                BestBidPrice = 0;
                BestBidQty = 0;
                BestAskPrice = 0;
                BestAskQty = 0;
                if (priceRaw > 0 && qtyRaw > 0)
                {
                    SetLevelSnapshot(side, priceRaw, qtyRaw, tsExchangeNs);
                }
                return false;

            case 1: // SNAPSHOT_LEVEL
                if (!_inSnapshot) return false;
                if (priceRaw > 0 && qtyRaw > 0)
                {
                    SetLevelSnapshot(side, priceRaw, qtyRaw, tsExchangeNs);
                }
                LastSequenceId = sequenceId;
                return false;

            case 2: // SNAPSHOT_END
                if (!_inSnapshot) return false;
                if (priceRaw > 0 && qtyRaw > 0)
                {
                    SetLevelSnapshot(side, priceRaw, qtyRaw, tsExchangeNs);
                }
                _inSnapshot = false;
                LastSequenceId = sequenceId;
                RefreshBbo(tsExchangeNs);
                Health = (HasBbo && BestBidPrice < BestAskPrice) ? BookHealth.Healthy : BookHealth.Degraded;
                return Health == BookHealth.Healthy;

            case 3: // DELTA_UPDATE
                if (_inSnapshot) return false;
                if (_hasSequence && sequenceId != LastSequenceId && sequenceId != LastSequenceId + 1)
                {
                    Health = BookHealth.Degraded;
                    LastSequenceId = sequenceId;
                    return false;
                }
                LastSequenceId = sequenceId;
                _hasSequence = true;

                long prevBestBid = BestBidPrice;
                long prevBestAsk = BestAskPrice;

                var sideMap = side == Side.Bid ? _bids : _asks;
                if (qtyRaw <= 0)
                {
                    sideMap.Remove(priceRaw);
                }
                else
                {
                    if (sideMap.TryGetValue(priceRaw, out var existing))
                    {
                        existing.MarketQty = qtyRaw;
                        existing.LastDeltaTsNs = tsExchangeNs;
                        // Do NOT reset shadow_consumed on arbitrary DELTA_UPDATE;
                        // only reset on expiry (handled in EffectiveQty) or if level removed or BBO moved away.
                        if (tsExchangeNs >= existing.ShadowExpiresNs)
                        {
                            existing.ShadowConsumed = 0;
                        }
                        sideMap[priceRaw] = existing;
                    }
                    else
                    {
                        sideMap[priceRaw] = new MarketLevel
                        {
                            MarketQty = qtyRaw,
                            ShadowConsumed = 0,
                            ShadowExpiresNs = 0,
                            LastDeltaTsNs = tsExchangeNs
                        };
                    }
                }

                RefreshBbo(tsExchangeNs);

                // Reset shadow on old BBO if BBO moved away
                if (prevBestBid > 0 && prevBestBid != BestBidPrice && _bids.TryGetValue(prevBestBid, out var oldBidLvl))
                {
                    oldBidLvl.ShadowConsumed = 0;
                    _bids[prevBestBid] = oldBidLvl;
                }
                if (prevBestAsk > 0 && prevBestAsk != BestAskPrice && _asks.TryGetValue(prevBestAsk, out var oldAskLvl))
                {
                    oldAskLvl.ShadowConsumed = 0;
                    _asks[prevBestAsk] = oldAskLvl;
                }

                if (HasBbo && BestBidPrice >= BestAskPrice)
                {
                    Health = BookHealth.Degraded;
                    return false;
                }

                if (Health == BookHealth.Healthy)
                {
                    top10Changed = IsWithinTopN(side, priceRaw, 10) || prevBestBid != BestBidPrice || prevBestAsk != BestAskPrice;
                }
                return top10Changed;

            default:
                return false;
        }
    }

    private void SetLevelSnapshot(Side side, long priceRaw, long qtyRaw, long tsExchangeNs)
    {
        var sideMap = side == Side.Bid ? _bids : _asks;
        sideMap[priceRaw] = new MarketLevel
        {
            MarketQty = qtyRaw,
            ShadowConsumed = 0,
            ShadowExpiresNs = 0,
            LastDeltaTsNs = tsExchangeNs
        };
    }

    public void RefreshBbo(long nowNs)
    {
        BestBidPrice = 0;
        BestBidQty = 0;
        foreach (var kv in _bids)
        {
            long eff = kv.Value.EffectiveQty(nowNs);
            if (eff > 0)
            {
                BestBidPrice = kv.Key;
                BestBidQty = eff;
                break;
            }
        }

        BestAskPrice = 0;
        BestAskQty = 0;
        foreach (var kv in _asks)
        {
            long eff = kv.Value.EffectiveQty(nowNs);
            if (eff > 0)
            {
                BestAskPrice = kv.Key;
                BestAskQty = eff;
                break;
            }
        }
    }

    public long GetEffectiveQty(Side side, long priceRaw, long nowNs)
    {
        var map = side == Side.Bid ? _bids : _asks;
        return map.TryGetValue(priceRaw, out var lvl) ? lvl.EffectiveQty(nowNs) : 0;
    }

    public long GetMarketQty(Side side, long priceRaw)
    {
        var map = side == Side.Bid ? _bids : _asks;
        return map.TryGetValue(priceRaw, out var lvl) ? lvl.MarketQty : 0;
    }

    public long GetLastDeltaTsNs(Side side, long priceRaw)
    {
        var map = side == Side.Bid ? _bids : _asks;
        return map.TryGetValue(priceRaw, out var lvl) ? lvl.LastDeltaTsNs : long.MinValue;
    }

    /// <summary>
    /// Sweeps opposing market liquidity for a Taker order (Market or crossing Limit),
    /// recording shadow consumption with TTL. Returns list of (fillPriceRaw, fillQtyRaw).
    /// </summary>
    public List<(long PriceRaw, long QtyRaw)> ConsumeTakerLiquidity(
        Side orderSide,
        long qtyRaw,
        long? limitPriceRaw,
        long nowNs)
    {
        var fills = new List<(long PriceRaw, long QtyRaw)>(4);
        long remaining = qtyRaw;
        var opposing = orderSide == Side.Bid ? _asks : _bids;
        var toUpdate = new List<(long Price, MarketLevel Level)>(4);

        foreach (var kv in opposing)
        {
            if (remaining <= 0) break;
            long levelPrice = kv.Key;

            if (limitPriceRaw.HasValue)
            {
                if (orderSide == Side.Bid && levelPrice > limitPriceRaw.Value) break;
                if (orderSide == Side.Ask && levelPrice < limitPriceRaw.Value) break;
            }

            var lvl = kv.Value;
            long eff = lvl.EffectiveQty(nowNs);
            if (eff <= 0) continue;

            long take = Math.Min(remaining, eff);
            fills.Add((levelPrice, take));
            remaining -= take;

            long baseConsumed = nowNs >= lvl.ShadowExpiresNs ? 0 : lvl.ShadowConsumed;
            lvl.ShadowConsumed = baseConsumed + take;
            lvl.ShadowExpiresNs = nowNs + _shadowTtlNs;
            toUpdate.Add((levelPrice, lvl));
        }

        foreach (var (p, lvl) in toUpdate)
        {
            opposing[p] = lvl;
        }

        RefreshBbo(nowNs);
        return fills;
    }

    public (long BidVol, long AskVol) GetTopNVolumes(int depth, long nowNs)
    {
        long bidVol = 0;
        int count = 0;
        foreach (var kv in _bids)
        {
            long eff = kv.Value.EffectiveQty(nowNs);
            if (eff <= 0) continue;
            bidVol += eff;
            if (++count >= depth) break;
        }

        long askVol = 0;
        count = 0;
        foreach (var kv in _asks)
        {
            long eff = kv.Value.EffectiveQty(nowNs);
            if (eff <= 0) continue;
            askVol += eff;
            if (++count >= depth) break;
        }

        return (bidVol, askVol);
    }

    private bool IsWithinTopN(Side side, long priceRaw, int n)
    {
        var map = side == Side.Bid ? _bids : _asks;
        int count = 0;
        foreach (var kv in map)
        {
            if (kv.Key == priceRaw) return true;
            if (++count >= n) return false;
        }
        return false;
    }
}
