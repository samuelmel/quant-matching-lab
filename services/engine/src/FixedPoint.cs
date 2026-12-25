namespace QuantEngine;

/// <summary>
/// Safe Int128 fixed-point financial arithmetic.
/// All intermediate notional, fee, margin, and PnL calculations use native Int128
/// with conservative rounding (always against the bot).
/// </summary>
public static class FixedPoint
{
    /// <summary>
    /// Integer division rounding UP (ceiling) for non-negative numerator and positive denominator.
    /// Used for fees and margin (conservative against the bot).
    /// </summary>
    public static Int128 DivCeil(Int128 num, Int128 den)
    {
        if (den <= 0) throw new ArgumentOutOfRangeException(nameof(den));
        if (num >= 0) return (num + den - 1) / den;
        return num / den;
    }

    /// <summary>
    /// Integer division rounding DOWN (floor towards -infinity) for signed numerator and positive denominator.
    /// Used for PnL (profits truncate down, losses round more negative).
    /// </summary>
    public static Int128 DivFloor(Int128 num, Int128 den)
    {
        if (den <= 0) throw new ArgumentOutOfRangeException(nameof(den));
        Int128 q = num / den;
        Int128 r = num % den;
        return r < 0 ? q - 1 : q;
    }

    public static Int128 CalcNotionalQuoteRaw(InstrumentConfig cfg, long priceRaw, long qtyRaw)
    {
        Int128 p = priceRaw;
        Int128 q = Int128.Abs(qtyRaw);
        Int128 ps = cfg.PriceScale;
        Int128 qs = cfg.QtyScale;
        Int128 quoteS = cfg.QuoteScale;

        return cfg.AssetClass switch
        {
            AssetClass.CryptoPerp or AssetClass.Spot =>
                quoteS == ps
                    ? DivCeil(p * q, qs)
                    : DivCeil(p * q * quoteS, ps * qs),
            AssetClass.Futures =>
                DivCeil(p * q * cfg.PointValueQuoteRaw, ps * qs),
            AssetClass.Forex =>
                DivCeil(p * q * (cfg.ContractSizeUnits / 100) * quoteS, ps * qs),
            _ => throw new NotSupportedException($"Unsupported AssetClass {cfg.AssetClass}")
        };
    }

    public static Int128 CalcFeeQuoteRaw(InstrumentConfig cfg, long priceRaw, long qtyRaw, bool isMaker)
    {
        Int128 q = Int128.Abs(qtyRaw);
        return cfg.FeeModel switch
        {
            FeeModel.PercentagePpm =>
                DivCeil(
                    CalcNotionalQuoteRaw(cfg, priceRaw, qtyRaw) * (isMaker ? cfg.MakerFeePpm : cfg.TakerFeePpm),
                    1_000_000),
            FeeModel.FixedPerContract =>
                DivCeil(q * (isMaker ? cfg.MakerFeeQuoteRaw : cfg.TakerFeeQuoteRaw), cfg.QtyScale),
            FeeModel.FixedPerStandardLot =>
                DivCeil(q * cfg.CommissionPerStandardLotQuoteRaw, (Int128)100 * cfg.QtyScale),
            _ => throw new NotSupportedException($"Unsupported FeeModel {cfg.FeeModel}")
        };
    }

    /// <summary>
    /// Gross PnL in quote_scale (Int128) with conservative floor rounding.
    /// signedQtyRaw > 0 for long, < 0 for short.
    /// </summary>
    public static Int128 CalcPnlQuoteRaw(InstrumentConfig cfg, long entryPriceRaw, long exitPriceRaw, long signedQtyRaw)
    {
        Int128 dp = (Int128)exitPriceRaw - entryPriceRaw;
        Int128 q = signedQtyRaw;
        Int128 ps = cfg.PriceScale;
        Int128 qs = cfg.QtyScale;
        Int128 quoteS = cfg.QuoteScale;

        return cfg.AssetClass switch
        {
            AssetClass.CryptoPerp or AssetClass.Spot =>
                quoteS == ps
                    ? DivFloor(dp * q, qs)
                    : DivFloor(dp * q * quoteS, ps * qs),
            AssetClass.Futures =>
                DivFloor(dp * q * cfg.PointValueQuoteRaw, ps * qs),
            AssetClass.Forex =>
                DivFloor(dp * q * (cfg.ContractSizeUnits / 100) * quoteS, ps * qs),
            _ => throw new NotSupportedException($"Unsupported AssetClass {cfg.AssetClass}")
        };
    }

    public static Int128 CalcRequiredMarginQuoteRaw(InstrumentConfig cfg, long priceRaw, long absQtyRaw)
    {
        Int128 q = Int128.Abs(absQtyRaw);
        return cfg.AssetClass switch
        {
            AssetClass.Futures => DivCeil(q * cfg.MarginPerContractQuoteRaw, cfg.QtyScale),
            AssetClass.Spot => CalcNotionalQuoteRaw(cfg, priceRaw, absQtyRaw),
            AssetClass.CryptoPerp or AssetClass.Forex => DivCeil(CalcNotionalQuoteRaw(cfg, priceRaw, absQtyRaw), 10),
            _ => 0
        };
    }

    public static float CalcSlippageBps(bool isBuy, long refPriceRaw, long fillPriceRaw)
    {
        if (refPriceRaw <= 0) return 0f;
        long diff = isBuy ? (fillPriceRaw - refPriceRaw) : (refPriceRaw - fillPriceRaw);
        return (float)((double)diff / refPriceRaw * 10_000.0);
    }
}
