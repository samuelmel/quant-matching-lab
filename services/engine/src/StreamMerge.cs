using Parquet;
using Parquet.Data;

namespace QuantEngine;

public enum MarketEventKind : byte
{
    Snapshot = 0,     // priority 0
    Trade = 1,        // priority 1
    DeltaUpdate = 2,  // priority 2
    Derivatives = 3   // priority 3 (funding rate + open interest delta)
}

public readonly record struct MarketEvent(
    long TsExchangeNs,
    long TsLocalNs,
    MarketEventKind Priority,
    ulong SequenceId,
    byte L2EventType,     // 0=SNAP_START, 1=SNAP_LVL, 2=SNAP_END, 3=DELTA
    Side Side,            // for L2: BID/ASK; for Trade: aggressor_side
    byte AggressorSideRaw,
    long PriceRaw,
    long QtyRaw,
    float FundingRateBps = 0f,
    float OiDeltaPct = 0f);

/// <summary>
/// Reads raw l2_book, trades, and optional derivatives Parquet files and yields
/// a deterministically merged event stream ordered strictly by:
/// (TsExchangeNs, EventPriority, SequenceId).
/// </summary>
public static class StreamMerger
{
    public static async Task<List<MarketEvent>> LoadAndMergeAsync(
        string l2DirOrFile,
        string tradesDirOrFile,
        string? derivativesDirOrFile = null)
    {
        var l2Events = await ReadL2EventsAsync(l2DirOrFile);
        var tradeEvents = await ReadTradeEventsAsync(tradesDirOrFile);
        var derivEvents = !string.IsNullOrEmpty(derivativesDirOrFile)
            ? await ReadDerivativesEventsAsync(derivativesDirOrFile)
            : new List<MarketEvent>();

        var merged = new List<MarketEvent>(l2Events.Count + tradeEvents.Count + derivEvents.Count);
        merged.AddRange(l2Events);
        merged.AddRange(tradeEvents);
        merged.AddRange(derivEvents);
        merged.Sort(CompareMarketEvents);
        return merged;
    }

    public static int CompareMarketEvents(MarketEvent a, MarketEvent b)
    {
        int c = a.TsExchangeNs.CompareTo(b.TsExchangeNs);
        if (c != 0) return c;
        c = ((byte)a.Priority).CompareTo((byte)b.Priority);
        if (c != 0) return c;
        return a.SequenceId.CompareTo(b.SequenceId);
    }

    private static List<string> ResolveParquetFiles(string path)
    {
        if (File.Exists(path)) return new List<string> { path };
        if (Directory.Exists(path))
        {
            var files = Directory.GetFiles(path, "*.parquet", SearchOption.AllDirectories);
            Array.Sort(files, StringComparer.Ordinal);
            return new List<string>(files);
        }
        return new List<string>();
    }

    public static async Task<List<MarketEvent>> ReadL2EventsAsync(string path)
    {
        var events = new List<MarketEvent>();
        foreach (var file in ResolveParquetFiles(path))
        {
            using Stream fs = File.OpenRead(file);
            using var reader = await ParquetReader.CreateAsync(fs);
            var schema = reader.Schema;

            var fTsEx = schema.FindDataField("ts_exchange_ns");
            var fTsLoc = schema.FindDataField("ts_local_ns");
            var fEvType = schema.FindDataField("event_type");
            var fSide = schema.FindDataField("side");
            var fPrice = schema.FindDataField("price_raw");
            var fQty = schema.FindDataField("qty_raw");
            var fSeq = schema.FindDataField("sequence_id");

            for (int rg = 0; rg < reader.RowGroupCount; rg++)
            {
                using var rgr = reader.OpenRowGroupReader(rg);
                var tsEx = AsLongArray((await rgr.ReadColumnAsync(fTsEx)).Data);
                var tsLoc = AsLongArray((await rgr.ReadColumnAsync(fTsLoc)).Data);
                var evType = AsByteArray((await rgr.ReadColumnAsync(fEvType)).Data);
                var side = AsByteArray((await rgr.ReadColumnAsync(fSide)).Data);
                var price = AsLongArray((await rgr.ReadColumnAsync(fPrice)).Data);
                var qty = AsLongArray((await rgr.ReadColumnAsync(fQty)).Data);
                var seq = AsULongArray((await rgr.ReadColumnAsync(fSeq)).Data);

                for (int r = 0; r < tsEx.Length; r++)
                {
                    var prio = evType[r] == 3 ? MarketEventKind.DeltaUpdate : MarketEventKind.Snapshot;
                    events.Add(new MarketEvent(
                        tsEx[r],
                        tsLoc[r],
                        prio,
                        seq[r],
                        evType[r],
                        side[r] == 0 ? Side.Bid : Side.Ask,
                        2,
                        price[r],
                        qty[r]));
                }
            }
        }
        return events;
    }

    public static async Task<List<MarketEvent>> ReadTradeEventsAsync(string path)
    {
        var events = new List<MarketEvent>();
        foreach (var file in ResolveParquetFiles(path))
        {
            using Stream fs = File.OpenRead(file);
            using var reader = await ParquetReader.CreateAsync(fs);
            var schema = reader.Schema;

            var fTsEx = schema.FindDataField("ts_exchange_ns");
            var fTsLoc = schema.FindDataField("ts_local_ns");
            var fTradeId = schema.FindDataField("trade_id");
            var fPrice = schema.FindDataField("price_raw");
            var fQty = schema.FindDataField("qty_raw");
            var fAgg = schema.FindDataField("aggressor_side");

            for (int rg = 0; rg < reader.RowGroupCount; rg++)
            {
                using var rgr = reader.OpenRowGroupReader(rg);
                var tsEx = AsLongArray((await rgr.ReadColumnAsync(fTsEx)).Data);
                var tsLoc = AsLongArray((await rgr.ReadColumnAsync(fTsLoc)).Data);
                var tradeId = AsULongArray((await rgr.ReadColumnAsync(fTradeId)).Data);
                var price = AsLongArray((await rgr.ReadColumnAsync(fPrice)).Data);
                var qty = AsLongArray((await rgr.ReadColumnAsync(fQty)).Data);
                var agg = AsByteArray((await rgr.ReadColumnAsync(fAgg)).Data);

                for (int r = 0; r < tsEx.Length; r++)
                {
                    events.Add(new MarketEvent(
                        tsEx[r],
                        tsLoc[r],
                        MarketEventKind.Trade,
                        tradeId[r],
                        255,
                        agg[r] == 0 ? Side.Bid : Side.Ask,
                        agg[r],
                        price[r],
                        qty[r]));
                }
            }
        }
        return events;
    }

    public static async Task<List<MarketEvent>> ReadDerivativesEventsAsync(string path)
    {
        var events = new List<MarketEvent>();
        ulong seq = 0;
        foreach (var file in ResolveParquetFiles(path))
        {
            using Stream fs = File.OpenRead(file);
            using var reader = await ParquetReader.CreateAsync(fs);
            var schema = reader.Schema;

            var fTsEx = schema.FindDataField("ts_exchange_ns");
            var fFunding = schema.FindDataField("funding_rate_bps");
            var fOiDelta = schema.FindDataField("oi_delta_pct");

            for (int rg = 0; rg < reader.RowGroupCount; rg++)
            {
                using var rgr = reader.OpenRowGroupReader(rg);
                var tsEx = AsLongArray((await rgr.ReadColumnAsync(fTsEx)).Data);
                var funding = AsFloatArray((await rgr.ReadColumnAsync(fFunding)).Data);
                var oiDelta = AsFloatArray((await rgr.ReadColumnAsync(fOiDelta)).Data);

                for (int r = 0; r < tsEx.Length; r++)
                {
                    events.Add(new MarketEvent(
                        tsEx[r],
                        tsEx[r],
                        MarketEventKind.Derivatives,
                        ++seq,
                        254,
                        Side.Bid,
                        2,
                        0,
                        0,
                        funding[r],
                        oiDelta[r]));
                }
            }
        }
        return events;
    }

    private static long[] AsLongArray(Array data) => data switch
    {
        long[] arr => arr,
        long?[] narr => Array.ConvertAll(narr, v => v ?? 0L),
        _ => throw new InvalidCastException($"Unexpected array type for Int64 column: {data.GetType()}")
    };

    private static ulong[] AsULongArray(Array data) => data switch
    {
        ulong[] arr => arr,
        ulong?[] narr => Array.ConvertAll(narr, v => v ?? 0UL),
        long[] larr => Array.ConvertAll(larr, v => (ulong)v),
        long?[] nlarr => Array.ConvertAll(nlarr, v => (ulong)(v ?? 0L)),
        _ => throw new InvalidCastException($"Unexpected array type for UInt64 column: {data.GetType()}")
    };

    private static byte[] AsByteArray(Array data) => data switch
    {
        byte[] arr => arr,
        byte?[] narr => Array.ConvertAll(narr, v => v ?? (byte)0),
        _ => throw new InvalidCastException($"Unexpected array type for UInt8 column: {data.GetType()}")
    };

    private static float[] AsFloatArray(Array data) => data switch
    {
        float[] arr => arr,
        float?[] narr => Array.ConvertAll(narr, v => v ?? 0f),
        double[] darr => Array.ConvertAll(darr, v => (float)v),
        double?[] ndarr => Array.ConvertAll(ndarr, v => (float)(v ?? 0.0)),
        _ => throw new InvalidCastException($"Unexpected array type for Float32 column: {data.GetType()}")
    };
}
