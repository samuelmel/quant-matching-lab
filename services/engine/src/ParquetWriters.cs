using Parquet;
using Parquet.Data;
using Parquet.Schema;

namespace QuantEngine;

/// <summary>
/// Deterministic Apache Parquet (ZSTD) writers for features, fills, and equity_curve.
/// Writes zero wall-clock timestamps or random UUIDs so identical runs yield bit-identical SHA-256 hashes.
/// </summary>
public static class ParquetWriters
{
    public static async Task WriteFeaturesAsync(string outputPath, IReadOnlyList<FeatureRow> rows)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);

        var schema = new ParquetSchema(
            new DataField<long>("ts_visible_ns"),
            new DataField<string>("symbol"),
            new DataField<byte>("book_capability"),
            new DataField<long>("best_bid_raw"),
            new DataField<long>("best_ask_raw"),
            new DataField<double>("mid_price_f64"),
            new DataField<double>("micro_price_f64"),
            new DataField<float>("spread_bps"),
            new DataField<float>("obi_l1"),
            new DataField<float?>("obi_l5"),
            new DataField<float?>("obi_l10"),
            new DataField<float>("ofi_l1"),
            new DataField<float?>("trade_imb_5s"),
            new DataField<float?>("trade_imb_15s"),
            new DataField<float?>("trade_imb_60s"),
            new DataField<float?>("cvd_300s"),
            new DataField<float>("realized_vol_30s"),
            new DataField<float>("vol_compression"),
            new DataField<float>("funding_rate_bps"),
            new DataField<float>("oi_delta_pct")
        );

        int n = rows.Count;
        var ts = new long[n];
        var sym = new string[n];
        var cap = new byte[n];
        var bb = new long[n];
        var ba = new long[n];
        var mid = new double[n];
        var micro = new double[n];
        var spread = new float[n];
        var obi1 = new float[n];
        var obi5 = new float?[n];
        var obi10 = new float?[n];
        var ofi1 = new float[n];
        var ti5 = new float?[n];
        var ti15 = new float?[n];
        var ti60 = new float?[n];
        var cvd300 = new float?[n];
        var vol = new float[n];
        var volComp = new float[n];
        var funding = new float[n];
        var oiDelta = new float[n];

        for (int i = 0; i < n; i++)
        {
            var r = rows[i];
            ts[i] = r.TsVisibleNs;
            sym[i] = r.Symbol;
            cap[i] = r.BookCapability;
            bb[i] = r.BestBidRaw;
            ba[i] = r.BestAskRaw;
            mid[i] = r.MidPriceF64;
            micro[i] = r.MicroPriceF64;
            spread[i] = r.SpreadBps;
            obi1[i] = r.ObiL1;
            obi5[i] = r.ObiL5;
            obi10[i] = r.ObiL10;
            ofi1[i] = r.OfiL1;
            ti5[i] = r.TradeImb5s;
            ti15[i] = r.TradeImb15s;
            ti60[i] = r.TradeImb60s;
            cvd300[i] = r.Cvd300s;
            vol[i] = r.RealizedVol30s;
            volComp[i] = r.VolCompression;
            funding[i] = r.FundingRateBps;
            oiDelta[i] = r.OiDeltaPct;
        }

        using Stream fs = File.Create(outputPath);
        using var writer = await ParquetWriter.CreateAsync(schema, fs);
        writer.CompressionMethod = CompressionMethod.Zstd;

        using var rg = writer.CreateRowGroup();
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[0], ts));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[1], sym));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[2], cap));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[3], bb));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[4], ba));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[5], mid));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[6], micro));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[7], spread));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[8], obi1));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[9], obi5));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[10], obi10));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[11], ofi1));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[12], ti5));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[13], ti15));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[14], ti60));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[15], cvd300));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[16], vol));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[17], volComp));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[18], funding));
        await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[19], oiDelta));
    }

    public static async Task WriteFillsAsync(string outputPath, IReadOnlyList<FillRecord> rows)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);

        var schema = new ParquetSchema(
            new DataField<string>("run_id"),
            new DataField<long>("ts_decision_ns"),
            new DataField<long>("ts_release_ns"),
            new DataField<long>("ts_execution_ns"),
            new DataField<long>("ts_ack_visible_ns"),
            new DataField<ulong>("order_id"),
            new DataField<string>("symbol"),
            new DataField<byte>("side"),
            new DataField<byte>("order_type"),
            new DataField<string>("exit_reason"),
            new DataField<byte>("liquidity_flag"),
            new DataField<long>("fill_price_raw"),
            new DataField<long>("fill_qty_raw"),
            new DataField<long>("fee_quote_raw"),
            new DataField<long>("realized_pnl_quote_raw"),
            new DataField<float>("slippage_bps")
        );

        int n = rows.Count;
        var runId = new string[n];
        var tsDec = new long[n];
        var tsRel = new long[n];
        var tsExe = new long[n];
        var tsAck = new long[n];
        var ordId = new ulong[n];
        var sym = new string[n];
        var side = new byte[n];
        var otype = new byte[n];
        var reason = new string[n];
        var liq = new byte[n];
        var price = new long[n];
        var qty = new long[n];
        var fee = new long[n];
        var pnl = new long[n];
        var slip = new float[n];

        for (int i = 0; i < n; i++)
        {
            var r = rows[i];
            runId[i] = r.RunId;
            tsDec[i] = r.TsDecisionNs;
            tsRel[i] = r.TsReleaseNs;
            tsExe[i] = r.TsExecutionNs;
            tsAck[i] = r.TsAckVisibleNs;
            ordId[i] = r.OrderId;
            sym[i] = r.Symbol;
            side[i] = r.Side;
            otype[i] = r.OrderType;
            reason[i] = r.ExitReason;
            liq[i] = r.LiquidityFlag;
            price[i] = r.FillPriceRaw;
            qty[i] = r.FillQtyRaw;
            fee[i] = r.FeeQuoteRaw;
            pnl[i] = r.RealizedPnlQuoteRaw;
            slip[i] = r.SlippageBps;
        }

        string tmpPath = outputPath + ".tmp";
        using (Stream fs = File.Create(tmpPath))
        using (var writer = await ParquetWriter.CreateAsync(schema, fs))
        {
            writer.CompressionMethod = CompressionMethod.Zstd;

            using var rg = writer.CreateRowGroup();
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[0], runId));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[1], tsDec));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[2], tsRel));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[3], tsExe));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[4], tsAck));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[5], ordId));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[6], sym));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[7], side));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[8], otype));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[9], reason));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[10], liq));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[11], price));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[12], qty));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[13], fee));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[14], pnl));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[15], slip));
        }
        File.Move(tmpPath, outputPath, overwrite: true);
    }

    public static async Task WriteEquityCurveAsync(string outputPath, IReadOnlyList<EquitySnapshotRecord> rows)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);

        var schema = new ParquetSchema(
            new DataField<string>("run_id"),
            new DataField<long>("ts_ns"),
            new DataField<string>("symbol"),
            new DataField<long>("net_position_raw"),
            new DataField<long>("avg_entry_price_raw"),
            new DataField<long>("mark_price_raw"),
            new DataField<long>("realized_pnl_quote_raw"),
            new DataField<long>("unrealized_pnl_quote_raw"),
            new DataField<long>("total_equity_quote_raw"),
            new DataField<int>("drawdown_bps")
        );

        int n = rows.Count;
        var runId = new string[n];
        var ts = new long[n];
        var sym = new string[n];
        var pos = new long[n];
        var avg = new long[n];
        var mark = new long[n];
        var real = new long[n];
        var unreal = new long[n];
        var eq = new long[n];
        var dd = new int[n];

        for (int i = 0; i < n; i++)
        {
            var r = rows[i];
            runId[i] = r.RunId;
            ts[i] = r.TsNs;
            sym[i] = r.Symbol;
            pos[i] = r.NetPositionRaw;
            avg[i] = r.AvgEntryPriceRaw;
            mark[i] = r.MarkPriceRaw;
            real[i] = r.RealizedPnlQuoteRaw;
            unreal[i] = r.UnrealizedPnlQuoteRaw;
            eq[i] = r.TotalEquityQuoteRaw;
            dd[i] = r.DrawdownBps;
        }

        string tmpPath = outputPath + ".tmp";
        using (Stream fs = File.Create(tmpPath))
        using (var writer = await ParquetWriter.CreateAsync(schema, fs))
        {
            writer.CompressionMethod = CompressionMethod.Zstd;

            using var rg = writer.CreateRowGroup();
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[0], runId));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[1], ts));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[2], sym));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[3], pos));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[4], avg));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[5], mark));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[6], real));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[7], unreal));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[8], eq));
            await rg.WriteColumnAsync(new DataColumn((DataField)schema.Fields[9], dd));
        }
        File.Move(tmpPath, outputPath, overwrite: true);
    }
}
