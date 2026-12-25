namespace QuantEngine;

public enum OrderType : byte
{
    Market = 0,
    Limit = 1
}

public enum CommandKind : byte
{
    NewOrder = 0,
    CancelOrder = 1
}

public readonly record struct OrderCommand(
    CommandKind Kind,
    ulong OrderId,
    Side Side,
    OrderType OrderType,
    long PriceRaw,
    long QtyRaw,
    long TsDecisionNs,
    long TsReleaseNs,
    ExitReason Reason);

public enum ReturnEventKind : byte
{
    OrderAck = 0,
    OrderReject = 1,
    CancelAck = 2,
    CancelReject = 3,
    Fill = 4
}

public enum RejectReason : byte
{
    None = 0,
    MarketClosed = 1,
    InAuction = 2,
    BookDegraded = 3,
    MaxPositionExceeded = 4,
    MaxOpenOrdersExceeded = 5,
    MaxBboParticipationExceeded = 6,
    InsufficientMargin = 7,
    ShortNotAllowed = 8,
    KillSwitchActive = 9,
    AlreadyFilled = 10,
    UnknownOrder = 11
}

public readonly record struct ReturnEvent(
    ReturnEventKind Kind,
    ulong OrderId,
    Side Side,
    long FillPriceRaw,
    long FillQtyRaw,
    bool IsMaker,
    bool FullyFilled,
    long TsExchangeNs,
    long TsVisibleNs,
    ExitReason Reason,
    RejectReason RejectReason);

/// <summary>
/// Bidirectional latency queues backed by .NET native PriorityQueue (Min-Heap)
/// with deterministic tie-breaking by monotonic sequence number.
/// </summary>
public sealed class DelayQueues
{
    private readonly PriorityQueue<OrderCommand, (long ReleaseTsNs, ulong Seq)> _orderQueue = new();
    private readonly PriorityQueue<ReturnEvent, (long VisibleTsNs, ulong Seq)> _returnQueue = new();
    private readonly DeterministicRng _rng;
    private readonly long _feedLatencyNs;
    private readonly long _orderLatencyNs;
    private readonly long _jitterNs;
    private ulong _orderSeq;
    private ulong _returnSeq;

    public DelayQueues(ulong prngSeed, long feedLatencyNs, long orderLatencyNs, long jitterNs)
    {
        _rng = new DeterministicRng(prngSeed);
        _feedLatencyNs = feedLatencyNs;
        _orderLatencyNs = orderLatencyNs;
        _jitterNs = jitterNs;
    }

    public int PendingOrdersCount => _orderQueue.Count;
    public int PendingReturnsCount => _returnQueue.Count;

    public long ScheduleOrder(
        CommandKind kind,
        ulong orderId,
        Side side,
        OrderType orderType,
        long priceRaw,
        long qtyRaw,
        long tsDecisionNs,
        ExitReason reason)
    {
        long jitter = _jitterNs > 0 ? _rng.NextInt64Inclusive(_jitterNs) : 0;
        long releaseTs = tsDecisionNs + _orderLatencyNs + jitter;
        var cmd = new OrderCommand(kind, orderId, side, orderType, priceRaw, qtyRaw, tsDecisionNs, releaseTs, reason);
        _orderQueue.Enqueue(cmd, (releaseTs, ++_orderSeq));
        return releaseTs;
    }

    public long ScheduleReturn(
        ReturnEventKind kind,
        ulong orderId,
        Side side,
        long fillPriceRaw,
        long fillQtyRaw,
        bool isMaker,
        bool fullyFilled,
        long tsExchangeNs,
        ExitReason reason,
        RejectReason rejectReason = RejectReason.None)
    {
        long visibleTs = tsExchangeNs + _feedLatencyNs;
        var ev = new ReturnEvent(kind, orderId, side, fillPriceRaw, fillQtyRaw, isMaker, fullyFilled, tsExchangeNs, visibleTs, reason, rejectReason);
        _returnQueue.Enqueue(ev, (visibleTs, ++_returnSeq));
        return visibleTs;
    }

    public bool TryDequeueOrderDue(long upToTsNs, out OrderCommand cmd)
    {
        if (_orderQueue.TryPeek(out var next, out var prio) && prio.ReleaseTsNs <= upToTsNs)
        {
            cmd = _orderQueue.Dequeue();
            return true;
        }
        cmd = default;
        return false;
    }

    public bool TryDequeueReturnDue(long upToTsNs, out ReturnEvent ev)
    {
        if (_returnQueue.TryPeek(out var next, out var prio) && prio.VisibleTsNs <= upToTsNs)
        {
            ev = _returnQueue.Dequeue();
            return true;
        }
        ev = default;
        return false;
    }

    public long? PeekNextOrderTs() => _orderQueue.TryPeek(out _, out var p) ? p.ReleaseTsNs : null;
    public long? PeekNextReturnTs() => _returnQueue.TryPeek(out _, out var p) ? p.VisibleTsNs : null;
}
