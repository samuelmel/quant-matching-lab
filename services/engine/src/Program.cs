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

    default:
        Console.Error.WriteLine($"Unknown command '{command}'. Expected: export-features | replay | paper-live");
        return 1;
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
