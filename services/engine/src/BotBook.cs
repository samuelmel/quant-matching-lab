namespace QuantEngine;

public enum ExitReason : byte
{
    Entry = 0,
    TakeProfit = 1,
    StopLoss = 2,
    VerticalTimeout = 3,
    EodFlatten = 4,
    KillSwitch = 5
}

public struct BotOrderNode
{
    public bool Active;
    public ulong OrderId;
    public Side Side;
    public long PriceRaw;
    public long RemainingQtyRaw;
    public long QtyAheadRaw;
    public long TsDecisionNs;
    public long TsReleaseNs;
    public ExitReason Reason;
    public int Prev; // -1 = none
    public int Next; // -1 = none
}

public struct BotPriceLevel
{
    public int Head; // -1 = empty
    public int Tail; // -1 = empty
    public long TotalBotQty;
}

public readonly record struct MakerFillEvent(
    ulong OrderId,
    Side Side,
    long PriceRaw,
    long FillQtyRaw,
    long TsDecisionNs,
    long TsReleaseNs,
    long TsExecutionNs,
    ExitReason Reason,
    bool FullyFilled);

/// <summary>
/// Passive Bot Order Book backed by a pre-allocated struct array Slab/Arena (BotOrderNode[])
/// with intrusive doubly-linked list per price level and Dictionary<ulong, int> for true O(1) cancel.
/// </summary>
public sealed class BotBook
{
    private BotOrderNode[] _slab;
    private readonly Stack<int> _freeList;
    private int _nextUnused;

    private readonly SortedDictionary<long, BotPriceLevel> _bidLevels = new(DescendingLongComparer.Instance);
    private readonly SortedDictionary<long, BotPriceLevel> _askLevels = new();
    private readonly Dictionary<ulong, int> _orderIndex = new();
    private readonly QueueCancelPolicy _cancelPolicy;

    public int OpenOrderCount => _orderIndex.Count;

    public BotBook(QueueCancelPolicy cancelPolicy = QueueCancelPolicy.Conservative, int initialCapacity = 64)
    {
        _cancelPolicy = cancelPolicy;
        _slab = new BotOrderNode[initialCapacity];
        _freeList = new Stack<int>(initialCapacity);
        _nextUnused = 0;
    }

    private int AllocSlot()
    {
        if (_freeList.Count > 0) return _freeList.Pop();
        if (_nextUnused == _slab.Length)
        {
            Array.Resize(ref _slab, _slab.Length * 2);
        }
        return _nextUnused++;
    }

    private void FreeSlot(int idx)
    {
        _slab[idx] = default;
        _slab[idx].Prev = -1;
        _slab[idx].Next = -1;
        _freeList.Push(idx);
    }

    public bool ContainsOrder(ulong orderId) => _orderIndex.ContainsKey(orderId);

    public bool TryGetOrder(ulong orderId, out BotOrderNode node)
    {
        if (_orderIndex.TryGetValue(orderId, out int idx))
        {
            node = _slab[idx];
            return true;
        }
        node = default;
        return false;
    }

    public void AddPassiveOrder(
        ulong orderId,
        Side side,
        long priceRaw,
        long qtyRaw,
        long qtyAheadRaw,
        long tsDecisionNs,
        long tsReleaseNs,
        ExitReason reason)
    {
        int idx = AllocSlot();
        var map = side == Side.Bid ? _bidLevels : _askLevels;
        if (!map.TryGetValue(priceRaw, out var level))
        {
            level = new BotPriceLevel { Head = -1, Tail = -1, TotalBotQty = 0 };
        }

        int prevTail = level.Tail;
        _slab[idx] = new BotOrderNode
        {
            Active = true,
            OrderId = orderId,
            Side = side,
            PriceRaw = priceRaw,
            RemainingQtyRaw = qtyRaw,
            QtyAheadRaw = Math.Max(0, qtyAheadRaw),
            TsDecisionNs = tsDecisionNs,
            TsReleaseNs = tsReleaseNs,
            Reason = reason,
            Prev = prevTail,
            Next = -1
        };

        if (prevTail != -1)
        {
            _slab[prevTail].Next = idx;
        }
        else
        {
            level.Head = idx;
        }

        level.Tail = idx;
        level.TotalBotQty += qtyRaw;
        map[priceRaw] = level;
        _orderIndex[orderId] = idx;
    }

    /// <summary>
    /// True O(1) cancel in the middle of the FIFO queue using Slab index + intrusive pointers.
    /// </summary>
    public bool CancelOrder(ulong orderId)
    {
        if (!_orderIndex.TryGetValue(orderId, out int idx)) return false;
        RemoveNodeAt(idx);
        return true;
    }

    private void RemoveNodeAt(int idx)
    {
        ref var node = ref _slab[idx];
        var side = node.Side;
        long price = node.PriceRaw;
        long rem = node.RemainingQtyRaw;
        ulong orderId = node.OrderId;
        int prev = node.Prev;
        int next = node.Next;

        var map = side == Side.Bid ? _bidLevels : _askLevels;
        var level = map[price];

        if (prev != -1)
            _slab[prev].Next = next;
        else
            level.Head = next;

        if (next != -1)
            _slab[next].Prev = prev;
        else
            level.Tail = prev;

        level.TotalBotQty -= rem;
        if (level.Head == -1)
            map.Remove(price);
        else
            map[price] = level;

        _orderIndex.Remove(orderId);
        FreeSlot(idx);
    }

    /// <summary>
    /// Adjusts qty_ahead when an L2 DELTA_UPDATE reduces volume at priceRaw.
    /// </summary>
    public void OnMarketDeltaUpdate(Side side, long priceRaw, long oldMarketQty, long newMarketQty)
    {
        var map = side == Side.Bid ? _bidLevels : _askLevels;
        if (!map.TryGetValue(priceRaw, out var level)) return;

        int cur = level.Head;
        while (cur != -1)
        {
            int next = _slab[cur].Next;
            if (_cancelPolicy == QueueCancelPolicy.Conservative)
            {
                if (_slab[cur].QtyAheadRaw > newMarketQty)
                {
                    _slab[cur].QtyAheadRaw = Math.Max(0, newMarketQty);
                }
            }
            else if (oldMarketQty > 0 && newMarketQty < oldMarketQty)
            {
                // Proportional reduction
                long reduced = (long)(((Int128)_slab[cur].QtyAheadRaw * newMarketQty) / oldMarketQty);
                _slab[cur].QtyAheadRaw = Math.Max(0, reduced);
            }
            cur = next;
        }
    }

    /// <summary>
    /// Processes a market trade at `priceRaw` with volume `tradeQtyRaw`.
    /// Only decrements queue / fills bot orders if trade occurred after the level's last delta update.
    /// </summary>
    public List<MakerFillEvent> OnMarketTrade(
        long priceRaw,
        long tradeQtyRaw,
        long tradeTsExchangeNs,
        long lastBidDeltaTsNs,
        long lastAskDeltaTsNs)
    {
        var fills = new List<MakerFillEvent>();

        if (tradeTsExchangeNs > lastBidDeltaTsNs && _bidLevels.ContainsKey(priceRaw))
        {
            ProcessTradeOnSide(_bidLevels, priceRaw, tradeQtyRaw, tradeTsExchangeNs, fills);
        }
        if (tradeTsExchangeNs > lastAskDeltaTsNs && _askLevels.ContainsKey(priceRaw))
        {
            ProcessTradeOnSide(_askLevels, priceRaw, tradeQtyRaw, tradeTsExchangeNs, fills);
        }

        return fills;
    }

    private void ProcessTradeOnSide(
        SortedDictionary<long, BotPriceLevel> map,
        long priceRaw,
        long tradeQtyRaw,
        long tsExecutionNs,
        List<MakerFillEvent> fills)
    {
        if (!map.TryGetValue(priceRaw, out var level)) return;

        long remainingTrade = tradeQtyRaw;
        int cur = level.Head;
        while (cur != -1 && remainingTrade > 0)
        {
            int next = _slab[cur].Next;

            if (_slab[cur].QtyAheadRaw > 0)
            {
                long dec = Math.Min(_slab[cur].QtyAheadRaw, remainingTrade);
                _slab[cur].QtyAheadRaw -= dec;
                remainingTrade -= dec;
            }

            if (remainingTrade > 0 && _slab[cur].QtyAheadRaw == 0)
            {
                long fillQty = Math.Min(_slab[cur].RemainingQtyRaw, remainingTrade);
                _slab[cur].RemainingQtyRaw -= fillQty;
                remainingTrade -= fillQty;

                var updatedLevel = map[priceRaw];
                updatedLevel.TotalBotQty -= fillQty;
                map[priceRaw] = updatedLevel;

                bool full = _slab[cur].RemainingQtyRaw == 0;
                fills.Add(new MakerFillEvent(
                    _slab[cur].OrderId,
                    _slab[cur].Side,
                    _slab[cur].PriceRaw,
                    fillQty,
                    _slab[cur].TsDecisionNs,
                    _slab[cur].TsReleaseNs,
                    tsExecutionNs,
                    _slab[cur].Reason,
                    full));

                if (full)
                {
                    // Adjust TotalBotQty back before RemoveNodeAt subtracts RemainingQtyRaw (which is 0)
                    RemoveNodeAt(cur);
                }
            }

            cur = next;
        }
    }

    /// <summary>
    /// Price-Through: fills 100% of resting bot bids where bestAsk < botBid,
    /// and resting bot asks where bestBid > botAsk.
    /// </summary>
    public List<MakerFillEvent> ProcessPriceThrough(long bestBidPrice, long bestAskPrice, long tsExecutionNs)
    {
        var fills = new List<MakerFillEvent>();

        if (bestAskPrice > 0)
        {
            var crossedBidPrices = new List<long>();
            foreach (var kv in _bidLevels)
            {
                if (kv.Key > bestAskPrice) crossedBidPrices.Add(kv.Key);
                else break; // descending order
            }
            foreach (long p in crossedBidPrices)
                FillEntireLevel(_bidLevels, p, tsExecutionNs, fills);
        }

        if (bestBidPrice > 0)
        {
            var crossedAskPrices = new List<long>();
            foreach (var kv in _askLevels)
            {
                if (kv.Key < bestBidPrice) crossedAskPrices.Add(kv.Key);
                else break; // ascending order
            }
            foreach (long p in crossedAskPrices)
                FillEntireLevel(_askLevels, p, tsExecutionNs, fills);
        }

        return fills;
    }

    private void FillEntireLevel(
        SortedDictionary<long, BotPriceLevel> map,
        long priceRaw,
        long tsExecutionNs,
        List<MakerFillEvent> fills)
    {
        if (!map.TryGetValue(priceRaw, out var level)) return;
        int cur = level.Head;
        while (cur != -1)
        {
            int next = _slab[cur].Next;
            long fillQty = _slab[cur].RemainingQtyRaw;
            fills.Add(new MakerFillEvent(
                _slab[cur].OrderId,
                _slab[cur].Side,
                _slab[cur].PriceRaw,
                fillQty,
                _slab[cur].TsDecisionNs,
                _slab[cur].TsReleaseNs,
                tsExecutionNs,
                _slab[cur].Reason,
                true));
            RemoveNodeAt(cur);
            cur = next;
        }
    }

    /// <summary>
    /// Returns the FIFO order IDs currently resting at a given price level (for unit test verification).
    /// </summary>
    public List<ulong> GetLevelOrderIds(Side side, long priceRaw)
    {
        var res = new List<ulong>();
        var map = side == Side.Bid ? _bidLevels : _askLevels;
        if (!map.TryGetValue(priceRaw, out var level)) return res;
        int cur = level.Head;
        while (cur != -1)
        {
            res.Add(_slab[cur].OrderId);
            cur = _slab[cur].Next;
        }
        return res;
    }

    public List<ulong> GetAllOpenOrderIds() => new(_orderIndex.Keys);
}
