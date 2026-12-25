namespace QuantEngine;

/// <summary>
/// Strategy and Position Manager mirroring the Triple Barrier Method (TP, SL, Vertical Timeout),
/// EOD Flatten, Maker Cancel-Replace, and strict in-flight order tracking to prevent duplicates
/// during bidirectional latency windows.
/// </summary>
public sealed class StrategyEngine
{
    private readonly InstrumentConfig _cfg;
    private readonly SimulationConfig _sim;
    private readonly HolidayCalendar _holidays;
    private readonly IInferenceModel _model;

    private ulong _nextOrderId = 1;

    // Local view of position/orders (updated only via ReturnDelayQueue!)
    public long VisiblePositionRaw { get; private set; }
    public long VisibleAvgEntryPriceRaw { get; private set; }
    public long PositionOpenedTsNs { get; private set; }
    public long TakeProfitPriceRaw { get; private set; }
    public long StopLossPriceRaw { get; private set; }
    public long VerticalDeadlineNs { get; private set; }

    // In-flight tracking (orders sent but not yet Acked/Rejected/Filled/Cancelled)
    private readonly HashSet<ulong> _inFlightEntries = new();
    private readonly HashSet<ulong> _inFlightExits = new();
    private readonly HashSet<ulong> _inFlightCancels = new();

    // Active Maker entry order state for Cancel-Replace & TTL
    private ulong? _activeMakerEntryId;
    private Side _activeMakerEntrySide;
    private long _activeMakerEntryPriceRaw;
    private long _activeMakerEntryCreatedNs;
    private long _activeMakerEntryMovedAwaySinceNs;
    private int _activeMakerEntryReplaces;

    // Active TP/Timeout resting exit order
    private ulong? _activeTpOrderId;
    private ulong? _verticalTimeoutMakerId;
    private long _verticalTimeoutMakerSinceNs;
    private double _lastEntryVol30s;
    private long _cooldownUntilNs;
    private int _consecutiveStops;

    public int InFlightCount => _inFlightEntries.Count + _inFlightExits.Count + _inFlightCancels.Count;
    public bool ConsecutiveStopsLocked => _sim.Risk.MaxConsecutiveStops > 0 && _consecutiveStops >= _sim.Risk.MaxConsecutiveStops;

    public StrategyEngine(
        InstrumentConfig cfg,
        SimulationConfig sim,
        HolidayCalendar holidays,
        IInferenceModel model)
    {
        _cfg = cfg;
        _sim = sim;
        _holidays = holidays;
        _model = model;
    }

    public ulong AllocateOrderId() => _nextOrderId++;

    public void OnReturnEvent(in ReturnEvent ev, DelayQueues queues)
    {
        switch (ev.Kind)
        {
            case ReturnEventKind.OrderAck:
                _inFlightEntries.Remove(ev.OrderId);
                _inFlightExits.Remove(ev.OrderId);
                break;

            case ReturnEventKind.OrderReject:
                _inFlightEntries.Remove(ev.OrderId);
                _inFlightExits.Remove(ev.OrderId);
                if (_activeMakerEntryId == ev.OrderId) _activeMakerEntryId = null;
                if (_activeTpOrderId == ev.OrderId) _activeTpOrderId = null;
                if (_verticalTimeoutMakerId == ev.OrderId) { _verticalTimeoutMakerId = null; _verticalTimeoutMakerSinceNs = 0; }
                break;

            case ReturnEventKind.CancelAck:
                _inFlightCancels.Remove(ev.OrderId);
                if (_activeMakerEntryId == ev.OrderId) _activeMakerEntryId = null;
                if (_activeTpOrderId == ev.OrderId) _activeTpOrderId = null;
                if (_verticalTimeoutMakerId == ev.OrderId) { _verticalTimeoutMakerId = null; _verticalTimeoutMakerSinceNs = 0; }
                break;

            case ReturnEventKind.CancelReject:
                _inFlightCancels.Remove(ev.OrderId);
                if (_activeMakerEntryId == ev.OrderId) _activeMakerEntryId = null;
                if (_activeTpOrderId == ev.OrderId) _activeTpOrderId = null;
                if (_verticalTimeoutMakerId == ev.OrderId) { _verticalTimeoutMakerId = null; _verticalTimeoutMakerSinceNs = 0; }
                break;

            case ReturnEventKind.Fill:
                if (ev.FullyFilled)
                {
                    _inFlightEntries.Remove(ev.OrderId);
                    _inFlightExits.Remove(ev.OrderId);
                    if (_activeMakerEntryId == ev.OrderId) _activeMakerEntryId = null;
                    if (_activeTpOrderId == ev.OrderId) _activeTpOrderId = null;
                    if (_verticalTimeoutMakerId == ev.OrderId) { _verticalTimeoutMakerId = null; _verticalTimeoutMakerSinceNs = 0; }
                }

                long prevPos = VisiblePositionRaw;
                long signedFill = ev.Side == Side.Bid ? ev.FillQtyRaw : -ev.FillQtyRaw;
                VisiblePositionRaw += signedFill;

                if (prevPos == 0 && VisiblePositionRaw != 0)
                {
                    // New position opened: set Triple Barriers matching model metadata
                    VisibleAvgEntryPriceRaw = ev.FillPriceRaw;
                    PositionOpenedTsNs = ev.TsVisibleNs;
                    SetupTripleBarriers(ev.FillPriceRaw, VisiblePositionRaw > 0, ev.TsVisibleNs);

                    // If TP is configured as maker_bbo, place resting TP limit immediately
                    if (_sim.Execution.TakeProfitOrderType.Equals("maker_bbo", StringComparison.OrdinalIgnoreCase))
                    {
                        var tpSide = VisiblePositionRaw > 0 ? Side.Ask : Side.Bid;
                        ulong tpId = AllocateOrderId();
                        _activeTpOrderId = tpId;
                        _inFlightExits.Add(tpId);
                        queues.ScheduleOrder(
                            CommandKind.NewOrder,
                            tpId,
                            tpSide,
                            OrderType.Limit,
                            TakeProfitPriceRaw,
                            Math.Abs(VisiblePositionRaw),
                            ev.TsVisibleNs,
                            ExitReason.TakeProfit);
                    }
                }
                else if (VisiblePositionRaw == 0)
                {
                    // Position closed: track cooldown and consecutive stop-losses
                    _cooldownUntilNs = ev.TsVisibleNs + _sim.Execution.CooldownAfterExitNs;
                    if (ev.Reason == ExitReason.StopLoss)
                        _consecutiveStops++;
                    else if (ev.Reason == ExitReason.TakeProfit)
                        _consecutiveStops = 0;

                    VisibleAvgEntryPriceRaw = 0;
                    PositionOpenedTsNs = 0;
                    TakeProfitPriceRaw = 0;
                    StopLossPriceRaw = 0;
                    VerticalDeadlineNs = 0;
                    _verticalTimeoutMakerId = null;
                    _verticalTimeoutMakerSinceNs = 0;
                    if (_activeTpOrderId.HasValue && !_inFlightCancels.Contains(_activeTpOrderId.Value))
                    {
                        ulong tpId = _activeTpOrderId.Value;
                        _inFlightCancels.Add(tpId);
                        queues.ScheduleOrder(CommandKind.CancelOrder, tpId, Side.Bid, OrderType.Limit, 0, 0, ev.TsVisibleNs, ExitReason.TakeProfit);
                    }
                }
                break;
        }
    }

    private void SetupTripleBarriers(long entryPriceRaw, bool isLong, long tsVisibleNs)
    {
        double vol = Math.Max(_lastEntryVol30s, 0.0005); // floor 5 bps vol
        double roundTripCost = EstimateRoundTripCostFraction();
        double tpDist = roundTripCost + _model.Metadata.K1Tp * vol;
        double slDist = _model.Metadata.K2Sl * vol;

        long tpDelta = Math.Max(_cfg.TickSizeRaw, RoundToTick((long)(entryPriceRaw * tpDist)));
        long slDelta = Math.Max(_cfg.TickSizeRaw, RoundToTick((long)(entryPriceRaw * slDist)));

        if (isLong)
        {
            TakeProfitPriceRaw = entryPriceRaw + tpDelta;
            StopLossPriceRaw = Math.Max(_cfg.TickSizeRaw, entryPriceRaw - slDelta);
        }
        else
        {
            TakeProfitPriceRaw = Math.Max(_cfg.TickSizeRaw, entryPriceRaw - tpDelta);
            StopLossPriceRaw = entryPriceRaw + slDelta;
        }

        VerticalDeadlineNs = tsVisibleNs + _model.Metadata.MaxHoldS * 1_000_000_000L;
    }

    private double EstimateRoundTripCostFraction()
    {
        return _cfg.FeeModel switch
        {
            FeeModel.PercentagePpm => (2.0 * _cfg.TakerFeePpm) / 1_000_000.0,
            _ => 0.0002
        };
    }

    private long RoundToTick(long raw)
    {
        if (_cfg.TickSizeRaw <= 1) return raw;
        return (raw / _cfg.TickSizeRaw) * _cfg.TickSizeRaw;
    }

    /// <summary>
    /// Evaluates EOD flatten, Stop Loss, Take Profit, Vertical Timeout (with Maker->Taker fallback),
    /// Maker Cancel-Replace, and new signal entries strictly on visible market state.
    /// </summary>
    public void OnFeatureSample(in FeatureRow row, DelayQueues queues, bool killSwitchTriggered)
    {
        long ts = row.TsVisibleNs;

        // 1. EOD Flatten check
        if (_cfg.ShouldFlattenEod(ts, _holidays))
        {
            CancelActiveEntryIfAny(ts, queues);
            if (VisiblePositionRaw != 0 && _inFlightExits.Count == 0)
            {
                SendFlattenOrder(ts, queues, ExitReason.EodFlatten);
            }
            return;
        }

        // 2. Kill Switch check
        if (killSwitchTriggered)
        {
            CancelActiveEntryIfAny(ts, queues);
            if (VisiblePositionRaw != 0 && _inFlightExits.Count == 0)
            {
                SendFlattenOrder(ts, queues, ExitReason.KillSwitch);
            }
            return;
        }

        // 3. Manage open position (Triple Barrier: SL -> TP -> Vertical Timeout w/ Maker->Taker fallback)
        if (VisiblePositionRaw != 0)
        {
            if (_inFlightExits.Count > 0) return;

            bool isLong = VisiblePositionRaw > 0;
            bool hitSl = isLong ? (row.BestBidRaw <= StopLossPriceRaw) : (row.BestAskRaw >= StopLossPriceRaw);
            bool hitTp = isLong ? (row.BestBidRaw >= TakeProfitPriceRaw) : (row.BestAskRaw <= TakeProfitPriceRaw);
            bool hitTimeout = VerticalDeadlineNs > 0 && ts >= VerticalDeadlineNs;

            if (hitSl)
            {
                CancelActiveTpIfAny(ts, queues);
                SendFlattenOrder(ts, queues, ExitReason.StopLoss);
                return;
            }

            // Check if a passive Maker Vertical Timeout exit has waited too long -> fallback to Taker Market!
            if (_verticalTimeoutMakerId.HasValue)
            {
                if (ts - _verticalTimeoutMakerSinceNs >= _sim.Execution.VerticalMakerFallbackNs)
                {
                    ulong pendingMakerId = _verticalTimeoutMakerId.Value;
                    _verticalTimeoutMakerId = null;
                    _verticalTimeoutMakerSinceNs = 0;
                    if (!_inFlightCancels.Contains(pendingMakerId))
                    {
                        _inFlightCancels.Add(pendingMakerId);
                        queues.ScheduleOrder(CommandKind.CancelOrder, pendingMakerId, Side.Bid, OrderType.Limit, 0, 0, ts, ExitReason.VerticalTimeout);
                    }
                    SendFlattenOrder(ts, queues, ExitReason.VerticalTimeout);
                }
                return;
            }

            if (hitTp && !_activeTpOrderId.HasValue)
            {
                SendFlattenOrder(ts, queues, ExitReason.TakeProfit);
                return;
            }
            if (hitTimeout)
            {
                CancelActiveTpIfAny(ts, queues);
                if (_sim.Execution.VerticalBarrierOrderType.Equals("maker_bbo", StringComparison.OrdinalIgnoreCase))
                {
                    var exitSide = VisiblePositionRaw > 0 ? Side.Ask : Side.Bid;
                    long exitPrice = exitSide == Side.Ask ? row.BestAskRaw : row.BestBidRaw;
                    ulong exitId = AllocateOrderId();
                    _activeTpOrderId = exitId;
                    _verticalTimeoutMakerId = exitId;
                    _verticalTimeoutMakerSinceNs = ts;
                    _inFlightExits.Add(exitId);
                    queues.ScheduleOrder(
                        CommandKind.NewOrder,
                        exitId,
                        exitSide,
                        OrderType.Limit,
                        exitPrice,
                        Math.Abs(VisiblePositionRaw),
                        ts,
                        ExitReason.VerticalTimeout);
                }
                else
                {
                    SendFlattenOrder(ts, queues, ExitReason.VerticalTimeout);
                }
                return;
            }
            return;
        }

        // 4. Manage resting Maker entry (TTL & Cancel-Replace)
        if (_activeMakerEntryId.HasValue)
        {
            ulong eid = _activeMakerEntryId.Value;
            if (_inFlightCancels.Contains(eid)) return;

            // Entry TTL expired
            if (ts - _activeMakerEntryCreatedNs >= _sim.Execution.MakerEntryTtlNs)
            {
                _inFlightCancels.Add(eid);
                queues.ScheduleOrder(CommandKind.CancelOrder, eid, _activeMakerEntrySide, OrderType.Limit, 0, 0, ts, ExitReason.Entry);
                return;
            }

            // Check if BBO moved away from our resting maker price
            long currentBbo = _activeMakerEntrySide == Side.Bid ? row.BestBidRaw : row.BestAskRaw;
            bool movedAway = _activeMakerEntrySide == Side.Bid
                ? currentBbo > _activeMakerEntryPriceRaw
                : currentBbo < _activeMakerEntryPriceRaw;

            if (movedAway)
            {
                if (_activeMakerEntryMovedAwaySinceNs == 0)
                    _activeMakerEntryMovedAwaySinceNs = ts;

                if (ts - _activeMakerEntryMovedAwaySinceNs >= _sim.Execution.MakerCancelReplaceNs)
                {
                    _inFlightCancels.Add(eid);
                    queues.ScheduleOrder(CommandKind.CancelOrder, eid, _activeMakerEntrySide, OrderType.Limit, 0, 0, ts, ExitReason.Entry);

                    if (_activeMakerEntryReplaces < _sim.Execution.MakerMaxReplaces)
                    {
                        _activeMakerEntryReplaces++;
                        ulong newId = AllocateOrderId();
                        _activeMakerEntryId = newId;
                        _activeMakerEntryPriceRaw = currentBbo;
                        _activeMakerEntryMovedAwaySinceNs = 0;
                        _inFlightEntries.Add(newId);
                        queues.ScheduleOrder(
                            CommandKind.NewOrder,
                            newId,
                            _activeMakerEntrySide,
                            OrderType.Limit,
                            currentBbo,
                            _cfg.OrderQtyRaw,
                            ts,
                            ExitReason.Entry);
                    }
                }
            }
            else
            {
                _activeMakerEntryMovedAwaySinceNs = 0;
            }
            return;
        }

        // 5. Block new entries if in-flight, in cooldown, or locked by consecutive stops
        if (_inFlightEntries.Count > 0 || _inFlightExits.Count > 0 || _inFlightCancels.Count > 0)
            return;
        if (ConsecutiveStopsLocked || ts < _cooldownUntilNs)
            return;

        // 6. Run ONNX inference and decide entry
        var pred = _model.Predict(in row);
        _lastEntryVol30s = row.RealizedVol30s;

        Side? signalSide = null;
        double signalProb = 0;
        if (pred.ProbLong >= pred.ProbShort && pred.ProbLong >= _sim.Execution.ProbThresholdMaker)
        {
            signalSide = Side.Bid;
            signalProb = pred.ProbLong;
        }
        else if (_cfg.AllowShort && pred.ProbShort > pred.ProbLong && pred.ProbShort >= _sim.Execution.ProbThresholdMaker)
        {
            signalSide = Side.Ask;
            signalProb = pred.ProbShort;
        }

        if (!signalSide.HasValue) return;

        bool useTaker = _sim.Execution.EntryMode.Equals("taker_market", StringComparison.OrdinalIgnoreCase)
            || signalProb >= _sim.Execution.ProbThresholdTaker;

        ulong orderId = AllocateOrderId();
        _inFlightEntries.Add(orderId);

        if (useTaker)
        {
            queues.ScheduleOrder(
                CommandKind.NewOrder,
                orderId,
                signalSide.Value,
                OrderType.Market,
                0,
                _cfg.OrderQtyRaw,
                ts,
                ExitReason.Entry);
        }
        else
        {
            long limitPrice = signalSide.Value == Side.Bid ? row.BestBidRaw : row.BestAskRaw;
            _activeMakerEntryId = orderId;
            _activeMakerEntrySide = signalSide.Value;
            _activeMakerEntryPriceRaw = limitPrice;
            _activeMakerEntryCreatedNs = ts;
            _activeMakerEntryMovedAwaySinceNs = 0;
            _activeMakerEntryReplaces = 0;

            queues.ScheduleOrder(
                CommandKind.NewOrder,
                orderId,
                signalSide.Value,
                OrderType.Limit,
                limitPrice,
                _cfg.OrderQtyRaw,
                ts,
                ExitReason.Entry);
        }
    }

    private void CancelActiveEntryIfAny(long ts, DelayQueues queues)
    {
        if (_activeMakerEntryId.HasValue && !_inFlightCancels.Contains(_activeMakerEntryId.Value))
        {
            ulong eid = _activeMakerEntryId.Value;
            _inFlightCancels.Add(eid);
            queues.ScheduleOrder(CommandKind.CancelOrder, eid, _activeMakerEntrySide, OrderType.Limit, 0, 0, ts, ExitReason.Entry);
        }
    }

    private void CancelActiveTpIfAny(long ts, DelayQueues queues)
    {
        if (_activeTpOrderId.HasValue && !_inFlightCancels.Contains(_activeTpOrderId.Value))
        {
            ulong tpId = _activeTpOrderId.Value;
            _inFlightCancels.Add(tpId);
            queues.ScheduleOrder(CommandKind.CancelOrder, tpId, Side.Bid, OrderType.Limit, 0, 0, ts, ExitReason.TakeProfit);
        }
    }

    private void SendFlattenOrder(long ts, DelayQueues queues, ExitReason reason)
    {
        var exitSide = VisiblePositionRaw > 0 ? Side.Ask : Side.Bid;
        long exitQty = Math.Abs(VisiblePositionRaw);
        ulong exitId = AllocateOrderId();
        _inFlightExits.Add(exitId);
        queues.ScheduleOrder(CommandKind.NewOrder, exitId, exitSide, OrderType.Market, 0, exitQty, ts, reason);
    }
}
