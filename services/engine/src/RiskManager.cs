namespace QuantEngine;

/// <summary>
/// Pre-trade Risk Manager operating on exchange clock:
/// validates book health, session/auction state, short selling, max position,
/// open order count, BBO participation limit, margin, and daily drawdown kill switch.
/// </summary>
public sealed class RiskManager
{
    private readonly InstrumentConfig _cfg;
    private readonly SimulationConfig _sim;
    private readonly HolidayCalendar _holidays;

    public bool KillSwitchTriggered { get; private set; }

    public RiskManager(InstrumentConfig cfg, SimulationConfig sim, HolidayCalendar holidays)
    {
        _cfg = cfg;
        _sim = sim;
        _holidays = holidays;
    }

    public bool CheckKillSwitch(AccountingEngine accounting, long markPriceRaw)
    {
        if (KillSwitchTriggered) return true;
        Int128 totalEquity = accounting.CalcTotalEquityQuoteRaw(markPriceRaw);
        if (accounting.PeakEquityQuoteRaw > 0 && totalEquity < accounting.PeakEquityQuoteRaw)
        {
            Int128 ddBps = FixedPoint.DivCeil((accounting.PeakEquityQuoteRaw - totalEquity) * 10_000, accounting.PeakEquityQuoteRaw);
            if (ddBps >= _sim.Risk.MaxDailyDrawdownBps)
            {
                KillSwitchTriggered = true;
                return true;
            }
        }
        return false;
    }

    public RejectReason ValidateNewOrder(
        OrderCommand cmd,
        MarketBookL2 book,
        BotBook botBook,
        AccountingEngine accounting,
        long nowNs)
    {
        bool isReducing = IsReducingPosition(cmd.Side, cmd.QtyRaw, accounting.NetPositionRaw);
        bool isEmergencyExit = cmd.Reason is ExitReason.KillSwitch or ExitReason.EodFlatten or ExitReason.StopLoss;

        // 1. Market session / auction check (always enforced, even for entries)
        var sessionState = _cfg.GetSessionState(nowNs, _holidays);
        if (sessionState == MarketSessionState.Closed) return RejectReason.MarketClosed;
        if (sessionState == MarketSessionState.InAuction) return RejectReason.InAuction;

        // 2. Book health check
        if (book.Health != BookHealth.Healthy || !book.HasBbo)
            return RejectReason.BookDegraded;

        // 3. Kill switch blocks new entries, but allows emergency flattening
        long markPrice = (book.BestBidPrice + book.BestAskPrice) / 2;
        if (CheckKillSwitch(accounting, markPrice) && !isReducing)
            return RejectReason.KillSwitchActive;

        // 4. Short selling check
        long signedDelta = cmd.Side == Side.Bid ? cmd.QtyRaw : -cmd.QtyRaw;
        long projectedPos = accounting.NetPositionRaw + signedDelta;
        if (!_cfg.AllowShort && projectedPos < 0)
            return RejectReason.ShortNotAllowed;

        // 5. Max position check (only when increasing exposure)
        if (!isReducing && Math.Abs(projectedPos) > _cfg.MaxPositionRaw)
            return RejectReason.MaxPositionExceeded;

        // 6. Max open orders (bypass for emergency market exits)
        if (!isEmergencyExit && botBook.OpenOrderCount >= _sim.Risk.MaxOpenOrders)
            return RejectReason.MaxOpenOrdersExceeded;

        // 7. Max BBO participation check for entries
        if (!isReducing && _sim.Risk.MaxBboParticipationPpm > 0)
        {
            long refBboQty = cmd.Side == Side.Bid ? book.BestAskQty : book.BestBidQty;
            if (refBboQty > 0)
            {
                Int128 maxAllowedQty = ((Int128)refBboQty * _sim.Risk.MaxBboParticipationPpm) / 1_000_000;
                if (maxAllowedQty > 0 && cmd.QtyRaw > maxAllowedQty)
                    return RejectReason.MaxBboParticipationExceeded;
            }
        }

        // 8. Margin check for increasing exposure
        if (!isReducing)
        {
            long refPrice = cmd.PriceRaw > 0 ? cmd.PriceRaw : markPrice;
            Int128 reqMargin = FixedPoint.CalcRequiredMarginQuoteRaw(_cfg, refPrice, Math.Abs(projectedPos));
            Int128 equity = accounting.CalcTotalEquityQuoteRaw(markPrice);
            if (reqMargin > equity)
                return RejectReason.InsufficientMargin;
        }

        return RejectReason.None;
    }

    private static bool IsReducingPosition(Side side, long qtyRaw, long currentPos)
    {
        if (currentPos > 0 && side == Side.Ask && qtyRaw <= currentPos) return true;
        if (currentPos < 0 && side == Side.Bid && qtyRaw <= Math.Abs(currentPos)) return true;
        return false;
    }
}
