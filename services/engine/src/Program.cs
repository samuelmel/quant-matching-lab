using QuantEngine;

static string? GetArg(string[] args, string name, string? defaultValue = null)
{
    for (int i = 0; i < args.Length - 1; i++)
    {
        if (args[i] == name) return args[i + 1];
    }
    return defaultValue;
}

if (args.Length == 0)
{
    Console.Error.WriteLine("Usage: QuantEngine <export-features|replay|paper-live> --symbol <SYM> [--date <YYYY-MM-DD>] [--run-id <ID>] [--model-prefix <PREFIX>] [--duration-s <SEC>] [--config-dir <DIR>] [--data-dir <DIR>]");
    return 1;
}

string command = args[0].ToLowerInvariant();
string symbol = GetArg(args, "--symbol") ?? throw new ArgumentException("--symbol is required");
string date = GetArg(args, "--date") ?? DateTime.UtcNow.ToString("yyyy-MM-dd");
string runId = GetArg(args, "--run-id", "baseline_001")!;
string modelPrefix = GetArg(args, "--model-prefix", symbol)!;
string configDir = GetArg(args, "--config-dir", "/app/config")!;
string dataDir = GetArg(args, "--data-dir", "/app/data")!;

var instruments = ConfigLoader.LoadInstruments(Path.Combine(configDir, "instruments.yaml"));
if (!instruments.TryGetValue(symbol, out var instCfg))
{
    Console.Error.WriteLine($"Instrument '{symbol}' not found in instruments.yaml");
    return 1;
}

var simCfg = ConfigLoader.LoadSimulation(Path.Combine(configDir, "simulation.yaml"));
var holidays = HolidayCalendar.Load(Path.Combine(configDir, "holidays.yaml"));

string l2Path = Path.Combine(dataDir, "raw", "l2_book", $"symbol={symbol}", $"date={date}");
string tradesPath = Path.Combine(dataDir, "raw", "trades", $"symbol={symbol}", $"date={date}");
string derivPath = Path.Combine(dataDir, "raw", "derivatives", $"symbol={symbol}", $"date={date}");

switch (command)
{
    case "export-features":
    {
        var runner = new ReplayRunner(instCfg, simCfg, holidays);
        Console.WriteLine($"[export-features] Loading raw Parquet for {symbol} ({date})...");
        var events = await StreamMerger.LoadAndMergeAsync(l2Path, tradesPath, derivPath);
        var features = runner.ExportFeatures(events);
        string outPath = Path.Combine(dataDir, "features", $"symbol={symbol}", $"date={date}", "features.parquet");
        await ParquetWriters.WriteFeaturesAsync(outPath, features);
        Console.WriteLine($"[export-features] Processed {events.Count} events -> wrote {features.Count} sampled feature rows to {outPath}");
        return 0;
    }

    case "replay":
    {
        var runner = new ReplayRunner(instCfg, simCfg, holidays);
        Console.WriteLine($"[replay] Loading raw Parquet for {symbol} ({date}), run_id={runId}, model={modelPrefix}...");
        var events = await StreamMerger.LoadAndMergeAsync(l2Path, tradesPath, derivPath);

        string onnxPath = Path.Combine(dataDir, "models", $"{modelPrefix}.onnx");
        string metaPath = Path.Combine(dataDir, "models", $"{modelPrefix}.meta.json");
        using var model = new OnnxInferenceModel(onnxPath, metaPath);

        var (summary, accounting) = runner.RunReplay(events, model, runId);

        string resDir = Path.Combine(dataDir, "results", $"run_id={runId}");
        string fillsPath = Path.Combine(resDir, "fills.parquet");
        string eqPath = Path.Combine(resDir, "equity_curve.parquet");

        await ParquetWriters.WriteFillsAsync(fillsPath, accounting.Fills);
        await ParquetWriters.WriteEquityCurveAsync(eqPath, accounting.EquitySnapshots);

        Console.WriteLine($"[replay] Done! Events={summary.EventsProcessed}, Sampled={summary.FeaturesSampled}, Fills={summary.TotalFills}, FinalEquityRaw={summary.FinalEquityQuoteRaw}, MaxDD={summary.MaxDrawdownBps} bps");
        Console.WriteLine($"[replay] Wrote {fillsPath} and {eqPath}");
        return 0;
    }

    case "paper-live":
    case "live":
    {
        int durationS = int.Parse(GetArg(args, "--duration-s", "60")!);
        string instId = GetArg(args, "--inst-id") ?? ResolveOkxInstId(symbol);

        string onnxPath = Path.Combine(dataDir, "models", $"{modelPrefix}.onnx");
        string metaPath = Path.Combine(dataDir, "models", $"{modelPrefix}.meta.json");
        using var model = new OnnxInferenceModel(onnxPath, metaPath);

        string resDir = Path.Combine(dataDir, "results", $"run_id={runId}");
        var paperRunner = new PaperLiveRunner(instCfg, simCfg, holidays);
        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

        var (summary, accounting) = await paperRunner.RunAsync(instId, model, runId, durationS, resDir, cts.Token);

        string fillsPath = Path.Combine(resDir, "fills.parquet");
        string eqPath = Path.Combine(resDir, "equity_curve.parquet");

        await ParquetWriters.WriteFillsAsync(fillsPath, accounting.Fills);
        await ParquetWriters.WriteEquityCurveAsync(eqPath, accounting.EquitySnapshots);

        Console.WriteLine($"[paper-live] Done! Events={summary.EventsProcessed}, Sampled={summary.FeaturesSampled}, Fills={summary.TotalFills}, FinalEquityRaw={summary.FinalEquityQuoteRaw}, MaxDD={summary.MaxDrawdownBps} bps");
        Console.WriteLine($"[paper-live] Wrote {fillsPath} and {eqPath}");
        return 0;
    }

    case "export-bars":
    {
        string datesArg = GetArg(args, "--dates") ?? date;
        var dateList = datesArg.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        Array.Sort(dateList, StringComparer.Ordinal);

        string fundingPath = Path.Combine(dataDir, "raw", "funding", $"symbol={symbol}", "funding.parquet");
        var fundingHistory = await DollarBarBuilder.ReadFundingHistoryAsync(fundingPath);
        Console.WriteLine($"[export-bars] Loaded {fundingHistory.Count} funding records from {fundingPath}");

        var builder = new DollarBarBuilder(instCfg, simCfg);
        var prevDailyNotionals = new List<Int128>();
        Int128 fallbackThreshold = (Int128)10_000_000 * instCfg.QuoteScale; // $10M fallback for day 0

        foreach (var d in dateList)
        {
            string trPath = Path.Combine(dataDir, "raw", "trades", $"symbol={symbol}", $"date={d}");
            var trades = await StreamMerger.ReadTradeEventsAsync(trPath);
            trades.Sort(StreamMerger.CompareMarketEvents);

            // Causal threshold strictly from previous days (< d), never using day d's own volume!
            var lookback = prevDailyNotionals.Count > simCfg.DollarBars.ThresholdLookbackDays
                ? prevDailyNotionals.GetRange(prevDailyNotionals.Count - simCfg.DollarBars.ThresholdLookbackDays, simCfg.DollarBars.ThresholdLookbackDays)
                : prevDailyNotionals;

            Int128 dayNotional = DollarBarBuilder.ComputeDayTotalNotional(instCfg, trades);
            Int128 threshold = prevDailyNotionals.Count > 0
                ? DollarBarBuilder.ComputeCausalDailyThreshold(lookback, simCfg.DollarBars.TargetBarsPerDay, fallbackThreshold)
                : (dayNotional > 0 ? dayNotional / simCfg.DollarBars.TargetBarsPerDay : fallbackThreshold);

            var bars = builder.BuildBarsForDay(trades, threshold, fundingHistory);
            string outPath = Path.Combine(dataDir, "bars", $"symbol={symbol}", $"date={d}", "bars.parquet");
            await DollarBarBuilder.WriteDollarBarsAsync(outPath, bars);
            Console.WriteLine($"[export-bars] {d}: {trades.Count:N0} trades -> {bars.Count} DollarBars -> {outPath}");

            if (dayNotional > 0) prevDailyNotionals.Add(dayNotional);
        }
        return 0;
    }

    case "replay-bars":
    {
        string datesArg = GetArg(args, "--dates") ?? date;
        var dateList = datesArg.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        Array.Sort(dateList, StringComparer.Ordinal);

        bool bypassMeta = args.Contains("--bypass-meta");
        bool contrarian = args.Contains("--contrarian");
        double k1Tp = double.Parse(GetArg(args, "--k1-tp", "2.0")!, System.Globalization.CultureInfo.InvariantCulture);
        double k2Sl = double.Parse(GetArg(args, "--k2-sl", "1.0")!, System.Globalization.CultureInfo.InvariantCulture);
        int verticalBars = int.Parse(GetArg(args, "--vertical-bars", simCfg.DollarBars.VerticalBarrierBars.ToString())!);

        string entryModeArg = GetArg(args, "--entry-exec-mode", "maker_trade_through")!;
        var entryMode = entryModeArg.Equals("taker_market", StringComparison.OrdinalIgnoreCase)
            ? EntryExecMode.TakerMarket
            : EntryExecMode.MakerTradeThrough;

        string fundingPath = Path.Combine(dataDir, "raw", "funding", $"symbol={symbol}", "funding.parquet");
        var fundingHistory = await DollarBarBuilder.ReadFundingHistoryAsync(fundingPath);

        using IMetaInferenceModel metaModel = bypassMeta
            ? new BypassMetaModel(k1Tp: k1Tp, k2Sl: k2Sl)
            : new OnnxInferenceModel(
                Path.Combine(dataDir, "models", $"{modelPrefix}.onnx"),
                Path.Combine(dataDir, "models", $"{modelPrefix}.meta.json"));

        var builder = new DollarBarBuilder(instCfg, simCfg);
        var prevDailyNotionals = new List<Int128>();
        Int128 fallbackThreshold = (Int128)10_000_000 * instCfg.QuoteScale;

        string? warmupArg = GetArg(args, "--warmup-dates");
        if (!string.IsNullOrEmpty(warmupArg))
        {
            var warmupDates = warmupArg.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            Array.Sort(warmupDates, StringComparer.Ordinal);
            foreach (var wd in warmupDates)
            {
                string wTrPath = Path.Combine(dataDir, "raw", "trades", $"symbol={symbol}", $"date={wd}");
                var wTrades = await StreamMerger.ReadTradeEventsAsync(wTrPath);
                EnsureSorted(wTrades);
                Int128 wNotional = DollarBarBuilder.ComputeDayTotalNotional(instCfg, wTrades);
                var lookback = prevDailyNotionals.Count > simCfg.DollarBars.ThresholdLookbackDays
                    ? prevDailyNotionals.GetRange(prevDailyNotionals.Count - simCfg.DollarBars.ThresholdLookbackDays, simCfg.DollarBars.ThresholdLookbackDays)
                    : prevDailyNotionals;
                Int128 thresh = prevDailyNotionals.Count > 0
                    ? DollarBarBuilder.ComputeCausalDailyThreshold(lookback, simCfg.DollarBars.TargetBarsPerDay, fallbackThreshold)
                    : (wNotional > 0 ? wNotional / simCfg.DollarBars.TargetBarsPerDay : fallbackThreshold);
                builder.BuildBarsForDay(wTrades, thresh, fundingHistory);
                if (wNotional > 0) prevDailyNotionals.Add(wNotional);
            }
        }

        var runner = new TradesOnlyReplayRunner(instCfg, simCfg, entryMode, contrarian, verticalBars);
        int totalSignals = 0;
        int totalEntriesFilled = 0;
        Int128 totalFundingQuote = 0;
        foreach (var d in dateList)
        {
            string trPath = Path.Combine(dataDir, "raw", "trades", $"symbol={symbol}", $"date={d}");
            var trades = await StreamMerger.ReadTradeEventsAsync(trPath);
            EnsureSorted(trades);

            var lookback = prevDailyNotionals.Count > simCfg.DollarBars.ThresholdLookbackDays
                ? prevDailyNotionals.GetRange(prevDailyNotionals.Count - simCfg.DollarBars.ThresholdLookbackDays, simCfg.DollarBars.ThresholdLookbackDays)
                : prevDailyNotionals;
            Int128 dayNotional = DollarBarBuilder.ComputeDayTotalNotional(instCfg, trades);
            Int128 threshold = prevDailyNotionals.Count > 0
                ? DollarBarBuilder.ComputeCausalDailyThreshold(lookback, simCfg.DollarBars.TargetBarsPerDay, fallbackThreshold)
                : (dayNotional > 0 ? dayNotional / simCfg.DollarBars.TargetBarsPerDay : fallbackThreshold);

            var bars = builder.BuildBarsForDay(trades, threshold, fundingHistory);
            if (dayNotional > 0) prevDailyNotionals.Add(dayNotional);

            string dayRunId = dateList.Length == 1 ? runId : $"{runId}_{d.Replace("-", "")}";
            var (summary, accounting) = runner.RunDayReplay(trades, bars, metaModel, dayRunId, fundingHistory);

            int dayEntries = accounting.Fills.Count(f => f.ExitReason == "ENTRY");
            totalSignals += summary.FeaturesSampled;
            totalEntriesFilled += dayEntries;
            totalFundingQuote += accounting.TotalFundingQuoteRaw;

            string resDir = Path.Combine(dataDir, "results", $"run_id={dayRunId}");
            await ParquetWriters.WriteFillsAsync(Path.Combine(resDir, "fills.parquet"), accounting.Fills);
            await ParquetWriters.WriteEquityCurveAsync(Path.Combine(resDir, "equity_curve.parquet"), accounting.EquitySnapshots);
            Console.WriteLine($"[replay-bars:{entryMode}] {d}: Trades={summary.EventsProcessed:N0}, PrimarySignals={summary.FeaturesSampled}, EntriesFilled={dayEntries}, TotalFills={summary.TotalFills}, MaxDD={summary.MaxDrawdownBps}bps");
        }
        double fillRate = totalSignals > 0 ? (100.0 * totalEntriesFilled / totalSignals) : 0.0;
        double fundingUsd = (double)totalFundingQuote / instCfg.QuoteScale;
        Console.WriteLine($"[replay-bars:{entryMode}] TOTAL: PrimarySignals={totalSignals}, EntriesFilled={totalEntriesFilled}, EntryFillRate={fillRate:F1}%, NetFunding={fundingUsd:F6}");
        return 0;
    }

    default:
        Console.Error.WriteLine($"Unknown command '{command}'. Expected: export-features | replay | export-bars | replay-bars | paper-live");
        return 1;
}

static void EnsureSorted(List<MarketEvent> events)
{
    for (int i = 1; i < events.Count; i++)
    {
        if (StreamMerger.CompareMarketEvents(events[i - 1], events[i]) > 0)
        {
            events.Sort(StreamMerger.CompareMarketEvents);
            return;
        }
    }
}

static string ResolveOkxInstId(string sym) => sym.ToUpperInvariant() switch
{
    "BTCUSDT_PERP" => "BTC-USDT-SWAP",
    "ETHUSDT_PERP" => "ETH-USDT-SWAP",
    "BTCUSDT_SPOT" => "BTC-USDT",
    "ETHUSDT_SPOT" => "ETH-USDT",
    _ => sym.Contains("PERP", StringComparison.OrdinalIgnoreCase)
        ? $"{sym.Replace("USDT_PERP", "", StringComparison.OrdinalIgnoreCase)}-USDT-SWAP"
        : $"{sym.Replace("USDT_SPOT", "", StringComparison.OrdinalIgnoreCase)}-USDT"
};
