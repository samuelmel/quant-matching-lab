using System.Globalization;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace QuantEngine;

public enum AssetClass
{
    CryptoPerp,
    Spot,
    Futures,
    Forex
}

public enum BookCapability : byte
{
    L1Only = 1,
    L2Full = 2
}

public enum FeeModel
{
    PercentagePpm,
    FixedPerContract,
    FixedPerStandardLot
}

public enum MarketSessionState
{
    Open,
    InAuction,
    Closed
}

public enum QueueCancelPolicy
{
    Conservative,
    Proportional
}

public readonly record struct TimeWindow(TimeOnly Start, TimeOnly End);

public sealed class InstrumentsYamlRoot
{
    public Dictionary<string, InstrumentYamlDto> Instruments { get; set; } = new();
}

public sealed class InstrumentYamlDto
{
    public string AssetClass { get; set; } = "";
    public bool AllowShort { get; set; }
    public string BookCapability { get; set; } = "";
    public long PriceScale { get; set; }
    public long QtyScale { get; set; }
    public long QuoteScale { get; set; }
    public long TickSizeRaw { get; set; }
    public long LotStepRaw { get; set; }
    public long OrderQtyRaw { get; set; }
    public long MaxPositionRaw { get; set; }
    public string FeeModel { get; set; } = "";
    public long? MakerFeePpm { get; set; }
    public long? TakerFeePpm { get; set; }
    public long? PointValueQuoteRaw { get; set; }
    public long? MarginPerContractQuoteRaw { get; set; }
    public long? MakerFeeQuoteRaw { get; set; }
    public long? TakerFeeQuoteRaw { get; set; }
    public long? ContractSizeUnits { get; set; }
    public long? CommissionPerStandardLotQuoteRaw { get; set; }
    public string Timezone { get; set; } = "UTC";
    public string? Calendar { get; set; }
    public string? Sessions { get; set; }
    public List<string>? SessionsLocal { get; set; }
    public List<string>? AuctionWindowsLocal { get; set; }
    public long FlattenBeforeCloseMin { get; set; }
    public long FeedLatencyMs { get; set; }
    public long OrderLatencyMs { get; set; }
    public long JitterMs { get; set; }
}

public sealed class HolidaysYamlRoot
{
    public Dictionary<string, List<string>> Calendars { get; set; } = new();
}

public sealed class HolidayCalendar
{
    private readonly Dictionary<string, HashSet<DateOnly>> _dates = new(StringComparer.OrdinalIgnoreCase);

    public static HolidayCalendar Load(string path)
    {
        var cal = new HolidayCalendar();
        if (!File.Exists(path)) return cal;

        var deserializer = new DeserializerBuilder()
            .WithNamingConvention(UnderscoredNamingConvention.Instance)
            .IgnoreUnmatchedProperties()
            .Build();
        var root = deserializer.Deserialize<HolidaysYamlRoot>(File.ReadAllText(path));
        if (root?.Calendars == null) return cal;

        foreach (var (name, list) in root.Calendars)
        {
            var set = new HashSet<DateOnly>();
            foreach (var d in list)
            {
                set.Add(DateOnly.ParseExact(d.Trim(), "yyyy-MM-dd", CultureInfo.InvariantCulture));
            }
            cal._dates[name] = set;
        }
        return cal;
    }

    public bool IsHoliday(string? calendar, DateOnly date)
    {
        if (string.IsNullOrEmpty(calendar)) return false;
        return _dates.TryGetValue(calendar, out var set) && set.Contains(date);
    }
}

public sealed class SimulationYamlRoot
{
    public SimulationConfig Simulation { get; set; } = new();
}

public sealed class SimulationConfig
{
    public ulong PrngSeed { get; set; } = 42;
    public long InitialEquityUnits { get; set; } = 10000;
    public long EquitySnapshotIntervalMs { get; set; } = 1000;
    public string QueueCancelPolicy { get; set; } = "conservative";
    public long ShadowTtlMs { get; set; } = 750;
    public SamplingConfig Sampling { get; set; } = new();
    public DollarBarsConfig DollarBars { get; set; } = new();
    public ExecutionConfig Execution { get; set; } = new();
    public RiskConfig Risk { get; set; } = new();

    public QueueCancelPolicy ParsedQueueCancelPolicy =>
        QueueCancelPolicy.Equals("proportional", StringComparison.OrdinalIgnoreCase)
            ? QuantEngine.QueueCancelPolicy.Proportional
            : QuantEngine.QueueCancelPolicy.Conservative;

    public long ShadowTtlNs => ShadowTtlMs * 1_000_000L;
    public long EquitySnapshotIntervalNs => EquitySnapshotIntervalMs * 1_000_000L;
}

public sealed class DollarBarsConfig
{
    public int TargetBarsPerDay { get; set; } = 64;
    public int ThresholdLookbackDays { get; set; } = 7;
    public long MaxBarDurationS { get; set; } = 3600;
    public long MakerEntryTtlS { get; set; } = 120;
    public long VerticalMakerFallbackS { get; set; } = 15;
    public int TakerSlippageBps { get; set; } = 2;
    public double PrimaryVolCompMax { get; set; } = 0.80;
    public double PrimaryCvdZscoreMin { get; set; } = 1.20;
    public double MetaProbThreshold { get; set; } = 0.55;
    public int VerticalBarrierBars { get; set; } = 4;

    public long MaxBarDurationNs => MaxBarDurationS * 1_000_000_000L;
    public long MakerEntryTtlNs => MakerEntryTtlS * 1_000_000_000L;
    public long VerticalMakerFallbackNs => VerticalMakerFallbackS * 1_000_000_000L;
}

public sealed class SamplingConfig
{
    public string SamplePolicy { get; set; } = "on_bbo_or_top10_change";
    public long MinSampleIntervalMs { get; set; } = 250;
    public long MinSampleIntervalNs => MinSampleIntervalMs * 1_000_000L;
}

public sealed class ExecutionConfig
{
    public string EntryMode { get; set; } = "maker_bbo";
    public double ProbThresholdMaker { get; set; } = 0.62;
    public double ProbThresholdTaker { get; set; } = 0.78;
    public long MakerCancelReplaceMs { get; set; } = 1500;
    public int MakerMaxReplaces { get; set; } = 2;
    public long MakerEntryTtlMs { get; set; } = 5000;
    public string StopLossOrderType { get; set; } = "taker_market";
    public string TakeProfitOrderType { get; set; } = "maker_bbo";
    public string VerticalBarrierOrderType { get; set; } = "maker_bbo";
    public long VerticalMakerFallbackMs { get; set; } = 10_000;
    public long CooldownAfterExitMs { get; set; } = 60_000;

    public long MakerCancelReplaceNs => MakerCancelReplaceMs * 1_000_000L;
    public long MakerEntryTtlNs => MakerEntryTtlMs * 1_000_000L;
    public long VerticalMakerFallbackNs => VerticalMakerFallbackMs * 1_000_000L;
    public long CooldownAfterExitNs => CooldownAfterExitMs * 1_000_000L;
}

public sealed class RiskConfig
{
    public int MaxOpenOrders { get; set; } = 4;
    public long MaxBboParticipationPpm { get; set; } = 100_000;
    public long MaxDailyDrawdownBps { get; set; } = 300;
    public int MaxConsecutiveStops { get; set; } = 3;
}

public sealed class InstrumentConfig
{
    public string Symbol { get; init; } = "";
    public AssetClass AssetClass { get; init; }
    public bool AllowShort { get; init; }
    public BookCapability BookCapability { get; init; }
    public long PriceScale { get; init; }
    public long QtyScale { get; init; }
    public long QuoteScale { get; init; }
    public long TickSizeRaw { get; init; }
    public long LotStepRaw { get; init; }
    public long OrderQtyRaw { get; init; }
    public long MaxPositionRaw { get; init; }
    public FeeModel FeeModel { get; init; }
    public long MakerFeePpm { get; init; }
    public long TakerFeePpm { get; init; }
    public long PointValueQuoteRaw { get; init; }
    public long MarginPerContractQuoteRaw { get; init; }
    public long MakerFeeQuoteRaw { get; init; }
    public long TakerFeeQuoteRaw { get; init; }
    public long ContractSizeUnits { get; init; }
    public long CommissionPerStandardLotQuoteRaw { get; init; }
    public TimeZoneInfo TimeZone { get; init; } = TimeZoneInfo.Utc;
    public string? Calendar { get; init; }
    public bool Is24x7 { get; init; }
    public bool IsForex24x5 { get; init; }
    public DayOfWeek ForexOpenDay { get; init; }
    public TimeOnly ForexOpenTime { get; init; }
    public DayOfWeek ForexCloseDay { get; init; }
    public TimeOnly ForexCloseTime { get; init; }
    public List<TimeWindow> DailyWindows { get; init; } = new();
    public List<TimeWindow> AuctionWindows { get; init; } = new();
    public long FlattenBeforeCloseMin { get; init; }
    public long FeedLatencyNs { get; init; }
    public long OrderLatencyNs { get; init; }
    public long JitterNs { get; init; }

    public Int128 InitialEquityQuoteRaw(SimulationConfig sim) =>
        (Int128)sim.InitialEquityUnits * (Int128)QuoteScale;

    public static InstrumentConfig FromDto(string symbol, InstrumentYamlDto dto)
    {
        if (dto.PriceScale <= 0 || dto.QtyScale <= 0 || dto.QuoteScale <= 0)
            throw new ArgumentException($"Scales must be positive for {symbol}");

        var assetClass = dto.AssetClass.ToLowerInvariant() switch
        {
            "crypto_perp" => AssetClass.CryptoPerp,
            "spot" => AssetClass.Spot,
            "futures" => AssetClass.Futures,
            "forex" => AssetClass.Forex,
            _ => throw new ArgumentException($"Unknown asset_class '{dto.AssetClass}' for {symbol}")
        };

        var bookCap = dto.BookCapability.ToUpperInvariant() switch
        {
            "L1_ONLY" => BookCapability.L1Only,
            "L2_FULL" => BookCapability.L2Full,
            _ => throw new ArgumentException($"Unknown book_capability '{dto.BookCapability}' for {symbol}")
        };

        var feeModel = dto.FeeModel.ToLowerInvariant() switch
        {
            "percentage_ppm" => FeeModel.PercentagePpm,
            "fixed_per_contract" => FeeModel.FixedPerContract,
            "fixed_per_standard_lot" => FeeModel.FixedPerStandardLot,
            _ => throw new ArgumentException($"Unknown fee_model '{dto.FeeModel}' for {symbol}")
        };

        var tz = TimeZoneInfo.FindSystemTimeZoneById(dto.Timezone);
        bool is24x7 = string.Equals(dto.Sessions?.Trim(), "24/7", StringComparison.OrdinalIgnoreCase);
        bool isForex24x5 = false;
        DayOfWeek fxOpenDay = DayOfWeek.Sunday, fxCloseDay = DayOfWeek.Friday;
        TimeOnly fxOpenTime = default, fxCloseTime = default;
        var dailyWindows = new List<TimeWindow>();

        if (!is24x7 && dto.SessionsLocal != null && dto.SessionsLocal.Count > 0)
        {
            if (dto.SessionsLocal.Count == 1 && dto.SessionsLocal[0].Contains("Sun", StringComparison.OrdinalIgnoreCase))
            {
                var parts = dto.SessionsLocal[0].Split('-', StringSplitOptions.TrimEntries);
                var left = parts[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                var right = parts[1].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                isForex24x5 = true;
                fxOpenDay = ParseDayOfWeek(left[0]);
                fxOpenTime = TimeOnly.ParseExact(left[1], "HH:mm", CultureInfo.InvariantCulture);
                fxCloseDay = ParseDayOfWeek(right[0]);
                fxCloseTime = TimeOnly.ParseExact(right[1], "HH:mm", CultureInfo.InvariantCulture);
            }
            else
            {
                foreach (var w in dto.SessionsLocal)
                    dailyWindows.Add(ParseWindow(w));
            }
        }

        var auctions = new List<TimeWindow>();
        if (dto.AuctionWindowsLocal != null)
        {
            foreach (var a in dto.AuctionWindowsLocal)
                auctions.Add(ParseWindow(a));
        }

        return new InstrumentConfig
        {
            Symbol = symbol,
            AssetClass = assetClass,
            AllowShort = dto.AllowShort,
            BookCapability = bookCap,
            PriceScale = dto.PriceScale,
            QtyScale = dto.QtyScale,
            QuoteScale = dto.QuoteScale,
            TickSizeRaw = dto.TickSizeRaw,
            LotStepRaw = dto.LotStepRaw,
            OrderQtyRaw = dto.OrderQtyRaw,
            MaxPositionRaw = dto.MaxPositionRaw,
            FeeModel = feeModel,
            MakerFeePpm = dto.MakerFeePpm ?? 0,
            TakerFeePpm = dto.TakerFeePpm ?? 0,
            PointValueQuoteRaw = dto.PointValueQuoteRaw ?? 0,
            MarginPerContractQuoteRaw = dto.MarginPerContractQuoteRaw ?? 0,
            MakerFeeQuoteRaw = dto.MakerFeeQuoteRaw ?? 0,
            TakerFeeQuoteRaw = dto.TakerFeeQuoteRaw ?? 0,
            ContractSizeUnits = dto.ContractSizeUnits ?? 100_000,
            CommissionPerStandardLotQuoteRaw = dto.CommissionPerStandardLotQuoteRaw ?? 0,
            TimeZone = tz,
            Calendar = dto.Calendar,
            Is24x7 = is24x7,
            IsForex24x5 = isForex24x5,
            ForexOpenDay = fxOpenDay,
            ForexOpenTime = fxOpenTime,
            ForexCloseDay = fxCloseDay,
            ForexCloseTime = fxCloseTime,
            DailyWindows = dailyWindows,
            AuctionWindows = auctions,
            FlattenBeforeCloseMin = dto.FlattenBeforeCloseMin,
            FeedLatencyNs = dto.FeedLatencyMs * 1_000_000L,
            OrderLatencyNs = dto.OrderLatencyMs * 1_000_000L,
            JitterNs = dto.JitterMs * 1_000_000L
        };
    }

    public MarketSessionState GetSessionState(long tsNs, HolidayCalendar holidays)
    {
        var utc = UnixNanosToUtc(tsNs);
        var local = TimeZoneInfo.ConvertTimeFromUtc(utc, TimeZone);
        var date = DateOnly.FromDateTime(local);
        var time = TimeOnly.FromDateTime(local);

        if (holidays.IsHoliday(Calendar, date))
            return MarketSessionState.Closed;

        if (Is24x7) return MarketSessionState.Open;

        if (IsForex24x5)
        {
            if (local.DayOfWeek == DayOfWeek.Saturday) return MarketSessionState.Closed;
            if (local.DayOfWeek == ForexOpenDay && time < ForexOpenTime) return MarketSessionState.Closed;
            if (local.DayOfWeek == ForexCloseDay && time >= ForexCloseTime) return MarketSessionState.Closed;
            return MarketSessionState.Open;
        }

        if (local.DayOfWeek == DayOfWeek.Saturday || local.DayOfWeek == DayOfWeek.Sunday)
            return MarketSessionState.Closed;

        foreach (var auc in AuctionWindows)
        {
            if (time >= auc.Start && time < auc.End)
                return MarketSessionState.InAuction;
        }

        foreach (var win in DailyWindows)
        {
            if (time >= win.Start && time < win.End)
                return MarketSessionState.Open;
        }

        return MarketSessionState.Closed;
    }

    public bool ShouldFlattenEod(long tsNs, HolidayCalendar holidays)
    {
        if (FlattenBeforeCloseMin <= 0 || Is24x7) return false;

        var utc = UnixNanosToUtc(tsNs);
        var local = TimeZoneInfo.ConvertTimeFromUtc(utc, TimeZone);
        var date = DateOnly.FromDateTime(local);
        var time = TimeOnly.FromDateTime(local);

        if (holidays.IsHoliday(Calendar, date)) return true;

        if (IsForex24x5)
        {
            if (local.DayOfWeek == ForexCloseDay)
            {
                var flattenAt = ForexCloseTime.AddMinutes(-FlattenBeforeCloseMin);
                return time >= flattenAt;
            }
            return false;
        }

        if (DailyWindows.Count > 0)
        {
            var lastWin = DailyWindows[^1];
            var effectiveClose = lastWin.End;
            foreach (var auc in AuctionWindows)
            {
                if (auc.End == lastWin.End)
                {
                    effectiveClose = auc.Start;
                    break;
                }
            }
            var flattenAt = effectiveClose.AddMinutes(-FlattenBeforeCloseMin);
            return time >= flattenAt && time < lastWin.End;
        }

        return false;
    }

    public static DateTime UnixNanosToUtc(long tsNs)
    {
        // .NET ticks are 100ns units since 0001-01-01
        long unixTicks = tsNs / 100L;
        return DateTime.UnixEpoch.AddTicks(unixTicks);
    }

    public static long LocalToUnixNanos(TimeZoneInfo tz, int year, int month, int day, int hour, int minute, int second)
    {
        var local = new DateTime(year, month, day, hour, minute, second, DateTimeKind.Unspecified);
        var utc = TimeZoneInfo.ConvertTimeToUtc(local, tz);
        return (utc.Ticks - DateTime.UnixEpoch.Ticks) * 100L;
    }

    private static TimeWindow ParseWindow(string w)
    {
        var parts = w.Split('-', StringSplitOptions.TrimEntries);
        return new TimeWindow(
            TimeOnly.ParseExact(parts[0], "HH:mm", CultureInfo.InvariantCulture),
            TimeOnly.ParseExact(parts[1], "HH:mm", CultureInfo.InvariantCulture));
    }

    private static DayOfWeek ParseDayOfWeek(string s) => s.ToLowerInvariant() switch
    {
        "sun" => DayOfWeek.Sunday,
        "mon" => DayOfWeek.Monday,
        "tue" => DayOfWeek.Tuesday,
        "wed" => DayOfWeek.Wednesday,
        "thu" => DayOfWeek.Thursday,
        "fri" => DayOfWeek.Friday,
        "sat" => DayOfWeek.Saturday,
        _ => throw new ArgumentException($"Invalid weekday '{s}'")
    };
}

public static class ConfigLoader
{
    public static Dictionary<string, InstrumentConfig> LoadInstruments(string path)
    {
        var deserializer = new DeserializerBuilder()
            .WithNamingConvention(UnderscoredNamingConvention.Instance)
            .IgnoreUnmatchedProperties()
            .Build();
        var root = deserializer.Deserialize<InstrumentsYamlRoot>(File.ReadAllText(path));
        var map = new Dictionary<string, InstrumentConfig>(StringComparer.Ordinal);
        foreach (var (sym, dto) in root.Instruments)
        {
            map[sym] = InstrumentConfig.FromDto(sym, dto);
        }
        return map;
    }

    public static SimulationConfig LoadSimulation(string path)
    {
        var deserializer = new DeserializerBuilder()
            .WithNamingConvention(UnderscoredNamingConvention.Instance)
            .IgnoreUnmatchedProperties()
            .Build();
        var root = deserializer.Deserialize<SimulationYamlRoot>(File.ReadAllText(path));
        return root.Simulation;
    }
}
