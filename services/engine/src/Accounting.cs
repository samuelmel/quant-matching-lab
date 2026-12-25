namespace QuantEngine;

public readonly record struct FillRecord(
    string RunId,
    long TsDecisionNs,
    long TsReleaseNs,
    long TsExecutionNs,
    long TsAckVisibleNs,
    ulong OrderId,
    string Symbol,
    byte Side,
    byte OrderType,
    string ExitReason,
    byte LiquidityFlag, // 0 = MAKER, 1 = TAKER
    long FillPriceRaw,
    long FillQtyRaw,
    long FeeQuoteRaw,
    long RealizedPnlQuoteRaw,
    float SlippageBps);

public readonly record struct EquitySnapshotRecord(
    string RunId,
    long TsNs,
    string Symbol,
    long NetPositionRaw,
    long AvgEntryPriceRaw,
    long MarkPriceRaw,
    long RealizedPnlQuoteRaw,
    long UnrealizedPnlQuoteRaw,
    long TotalEquityQuoteRaw,
    int DrawdownBps);

/// <summary>
/// Exchange-clock accounting engine using native Int128 for all intermediate equity,
/// fee, realized PnL, unrealized PnL, and mark-to-market drawdown calculations.
/// </summary>
public sealed class AccountingEngine
{
    private readonly InstrumentConfig _cfg;
    private readonly string _runId;

    public Int128 InitialEquityQuoteRaw { get; }
    public Int128 DailyStartingEquityQuoteRaw { get; private set; }
    public Int128 RealizedPnlQuoteRaw { get; private set; }
    public Int128 TotalFeesQuoteRaw { get; private set; }
    public Int128 TotalFundingQuoteRaw { get; private set; }
    public Int128 PeakEquityQuoteRaw { get; private set; }
    public long NetPositionRaw { get; private set; }
    public long AvgEntryPriceRaw { get; private set; }
    public int CurrentDrawdownBps { get; private set; }
    public int MaxDrawdownBps { get; private set; }

    public List<FillRecord> Fills { get; } = new();
    public List<EquitySnapshotRecord> EquitySnapshots { get; } = new();

    public AccountingEngine(InstrumentConfig cfg, SimulationConfig sim, string runId)
    {
        _cfg = cfg;
        _runId = runId;
        InitialEquityQuoteRaw = cfg.InitialEquityQuoteRaw(sim);
        DailyStartingEquityQuoteRaw = InitialEquityQuoteRaw;
        PeakEquityQuoteRaw = InitialEquityQuoteRaw;
    }

    /// <summary>
    /// Resets only the daily drawdown baseline at local trading day rollover.
    /// Open positions, average entry price, realized PnL, and cumulative PeakEquity remain intact.
    /// </summary>
    public void ResetDailyRiskBaseline(long markPriceRaw)
    {
        DailyStartingEquityQuoteRaw = CalcTotalEquityQuoteRaw(markPriceRaw);
    }

    /// <summary>
    /// Applies an 8h perpetual Funding Rate settlement to any open position:
    ///   - Positive funding_rate_bps: Long pays (-), Short receives (+)
    ///   - Negative funding_rate_bps: Long receives (+), Short pays (-)
    /// Uses Int128 arithmetic with conservative rounding against the bot.
    /// </summary>
    public Int128 ApplyFundingSettlement(long markPriceRaw, float fundingRateBps)
    {
        if (NetPositionRaw == 0 || _cfg.AssetClass != AssetClass.CryptoPerp || markPriceRaw <= 0)
            return 0;

        Int128 notional = FixedPoint.CalcNotionalQuoteRaw(_cfg, markPriceRaw, Math.Abs(NetPositionRaw));
        // Convert bps to ppm (1 bp = 100 ppm) as integer
        long ratePpm = (long)Math.Round(fundingRateBps * 100.0);
        if (ratePpm == 0) return 0;

        // Long (NetPositionRaw > 0) pays positive funding; Short (NetPositionRaw < 0) receives positive funding
        bool botPays = (NetPositionRaw > 0 && ratePpm > 0) || (NetPositionRaw < 0 && ratePpm < 0);
        Int128 absRatePpm = Math.Abs(ratePpm);
        Int128 amount = botPays
            ? -FixedPoint.DivCeil(notional * absRatePpm, 1_000_000)
            : FixedPoint.DivFloor(notional * absRatePpm, 1_000_000);

        TotalFundingQuoteRaw += amount;
        RealizedPnlQuoteRaw += amount;
        return amount;
    }

    public FillRecord ApplyFill(
        ulong orderId,
        Side side,
        OrderType orderType,
        bool isMaker,
        long fillPriceRaw,
        long fillQtyRaw,
        long refPriceRaw,
        long tsDecisionNs,
        long tsReleaseNs,
        long tsExecutionNs,
        long tsAckVisibleNs,
        ExitReason reason)
    {
        Int128 fee = FixedPoint.CalcFeeQuoteRaw(_cfg, fillPriceRaw, fillQtyRaw, isMaker);
        TotalFeesQuoteRaw += fee;

        long signedFillQty = side == Side.Bid ? fillQtyRaw : -fillQtyRaw;
        Int128 grossRealized = 0;

        if (NetPositionRaw == 0 || Math.Sign(NetPositionRaw) == Math.Sign(signedFillQty))
        {
            // Increasing position
            long absOld = Math.Abs(NetPositionRaw);
            long absAdd = Math.Abs(signedFillQty);
            long absNew = absOld + absAdd;
            Int128 weighted = ((Int128)AvgEntryPriceRaw * absOld) + ((Int128)fillPriceRaw * absAdd);
            AvgEntryPriceRaw = absNew > 0 ? (long)(weighted / absNew) : 0;
            NetPositionRaw += signedFillQty;
        }
        else
        {
            // Reducing, closing, or flipping position
            long absOld = Math.Abs(NetPositionRaw);
            long absFill = Math.Abs(signedFillQty);
            long closedAbs = Math.Min(absOld, absFill);
            long closedSigned = NetPositionRaw > 0 ? closedAbs : -closedAbs;

            grossRealized = FixedPoint.CalcPnlQuoteRaw(_cfg, AvgEntryPriceRaw, fillPriceRaw, closedSigned);
            NetPositionRaw += signedFillQty;

            if (NetPositionRaw == 0)
            {
                AvgEntryPriceRaw = 0;
            }
            else if (absFill > absOld)
            {
                // Flipped side: remaining opens at fillPriceRaw
                AvgEntryPriceRaw = fillPriceRaw;
            }
        }

        Int128 netRealizedDelta = grossRealized - fee;
        RealizedPnlQuoteRaw += netRealizedDelta;

        float slippage = isMaker ? 0f : FixedPoint.CalcSlippageBps(side == Side.Bid, refPriceRaw, fillPriceRaw);

        var rec = new FillRecord(
            _runId,
            tsDecisionNs,
            tsReleaseNs,
            tsExecutionNs,
            tsAckVisibleNs,
            orderId,
            _cfg.Symbol,
            (byte)side,
            (byte)orderType,
            FormatExitReason(reason),
            isMaker ? (byte)0 : (byte)1,
            fillPriceRaw,
            fillQtyRaw,
            (long)fee,
            (long)netRealizedDelta,
            slippage);

        Fills.Add(rec);
        RecordMarkToMarket(tsExecutionNs, fillPriceRaw);
        return rec;
    }

    public Int128 CalcUnrealizedPnlQuoteRaw(long markPriceRaw)
    {
        if (NetPositionRaw == 0 || markPriceRaw <= 0) return 0;
        return FixedPoint.CalcPnlQuoteRaw(_cfg, AvgEntryPriceRaw, markPriceRaw, NetPositionRaw);
    }

    public Int128 CalcTotalEquityQuoteRaw(long markPriceRaw)
    {
        return InitialEquityQuoteRaw + RealizedPnlQuoteRaw + CalcUnrealizedPnlQuoteRaw(markPriceRaw);
    }

    public EquitySnapshotRecord RecordMarkToMarket(long tsNs, long markPriceRaw)
    {
        Int128 unrealized = CalcUnrealizedPnlQuoteRaw(markPriceRaw);
        Int128 totalEquity = InitialEquityQuoteRaw + RealizedPnlQuoteRaw + unrealized;

        if (totalEquity > PeakEquityQuoteRaw)
        {
            PeakEquityQuoteRaw = totalEquity;
        }

        int ddBps = 0;
        if (PeakEquityQuoteRaw > 0 && totalEquity < PeakEquityQuoteRaw)
        {
            Int128 loss = PeakEquityQuoteRaw - totalEquity;
            ddBps = (int)FixedPoint.DivCeil(loss * 10_000, PeakEquityQuoteRaw);
        }

        CurrentDrawdownBps = ddBps;
        if (ddBps > MaxDrawdownBps) MaxDrawdownBps = ddBps;

        var snap = new EquitySnapshotRecord(
            _runId,
            tsNs,
            _cfg.Symbol,
            NetPositionRaw,
            AvgEntryPriceRaw,
            markPriceRaw,
            (long)RealizedPnlQuoteRaw,
            (long)unrealized,
            (long)totalEquity,
            ddBps);

        EquitySnapshots.Add(snap);
        return snap;
    }

    public static string FormatExitReason(ExitReason reason) => reason switch
    {
        ExitReason.Entry => "ENTRY",
        ExitReason.TakeProfit => "TP",
        ExitReason.StopLoss => "SL",
        ExitReason.VerticalTimeout => "VERTICAL_TIMEOUT",
        ExitReason.EodFlatten => "EOD_FLATTEN",
        ExitReason.KillSwitch => "KILL_SWITCH",
        _ => "UNKNOWN"
    };
}
