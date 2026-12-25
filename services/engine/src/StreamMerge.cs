using Parquet;
using Parquet.Data;

namespace QuantEngine;

public enum MarketEventKind : byte
{
    Snapshot = 0,     // priority 0
    Trade = 1,        // priority 1
    DeltaUpdate = 2   // priority 2
}

public readonly record struct MarketEvent(
    long TsExchangeNs,
    long TsLocalNs,
    MarketEventKind Priority,
    ulong SequenceId,
    byte L2EventType,     // 0=SNAP_START, 1=SNAP_LVL, 2=SNAP_END, 3=DELTA
    Side Side,            // for L2: BID/ASK; for Trade: aggressor_side (0=BUY,1=SELL,2=UNKNOWN)
    byte AggressorSideRaw,
    long PriceRaw,
    long QtyRaw);

/// <summary>
/// Reads raw l2_book and trades Parquet files in streaming row-groups and yields
/// a deterministically merged event stream ordered strictly by:
/// (TsExchangeNs, EventPriority, SequenceId).
/// </summary>
public static class StreamMerger
{
    public static async Task<List<MarketEvent>> LoadAndMergeAsync(
        string l2DirOrFile,
        string tradesDirOrFile)
    {
        var l2Events = await ReadL2EventsAsync(l2DirOrFile);
        var tradeEvents = await ReadTradeEventsAsync(tradesDirOrFile);

        var merged = new List<MarketEvent>(l2Events.Count + tradeEvents.Count);
        int i = 0, j = 0;

        // Ensure individual streams are stably ordered before k-way merge
        l2Events.Sort(CompareMarketEvents);
        tradeEvents.Sort(CompareMarketEvents);

        while (i < l2Events.Count && j < tradeEvents.Count)
        {
            if (CompareMarketEvents(l2Events[i], tradeEvents[j]) <= 0)
                merged.Add(l2Events[i++]);
            else
                merged.Add(tradeEvents[j++]);
        }

        while (i < l2Events.Count) merged.Add(l2Events[i++]);
        while (j < tradeEvents.Count) merged.Add(tradeEvents[j++]);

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
}
