using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace QuantEngine;

public sealed class ModelMetadata
{
    [JsonPropertyName("symbol")]
    public string Symbol { get; set; } = "";

    [JsonPropertyName("book_capability")]
    public string BookCapability { get; set; } = "L2_FULL";

    [JsonPropertyName("features")]
    public List<string> Features { get; set; } = new();

    [JsonPropertyName("schema_hash")]
    public string SchemaHash { get; set; } = "";

    [JsonPropertyName("k1_tp")]
    public double K1Tp { get; set; } = 2.0;

    [JsonPropertyName("k2_sl")]
    public double K2Sl { get; set; } = 1.5;

    [JsonPropertyName("max_hold_s")]
    public long MaxHoldS { get; set; } = 60;

    [JsonPropertyName("classes")]
    public List<int> Classes { get; set; } = new() { -1, 0, 1 };

    public static ModelMetadata Load(string metaPath)
    {
        var json = File.ReadAllText(metaPath);
        return JsonSerializer.Deserialize<ModelMetadata>(json)
            ?? throw new InvalidOperationException($"Failed to parse model metadata: {metaPath}");
    }
}

/// <summary>
/// Probabilities for classes (-1 = Short, 0 = Neutral, +1 = Long).
/// </summary>
public readonly record struct ModelPrediction(double ProbShort, double ProbNeutral, double ProbLong);

public interface IInferenceModel : IDisposable
{
    ModelMetadata Metadata { get; }
    ModelPrediction Predict(in FeatureRow row);
}

public interface IMetaInferenceModel : IDisposable
{
    ModelMetadata Metadata { get; }
    double PredictMetaProb(in DollarBarRecord bar);
}

/// <summary>
/// In-process ONNX Runtime inference engine for LightGBM models exported from Python.
/// Supports both L2 FeatureRow (3-class/binary) and DollarBarRecord (binary Meta-Labeling).
/// </summary>
public sealed class OnnxInferenceModel : IInferenceModel, IMetaInferenceModel
{
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly string _probOutputName;
    private readonly float[] _buffer;

    public ModelMetadata Metadata { get; }

    public OnnxInferenceModel(string onnxPath, string metaPath)
    {
        Metadata = ModelMetadata.Load(metaPath);
        if (Metadata.Features.Count == 0)
            throw new InvalidOperationException("Model metadata has empty feature list.");

        var opts = new SessionOptions
        {
            InterOpNumThreads = 1,
            IntraOpNumThreads = 1,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL
        };

        _session = new InferenceSession(onnxPath, opts);
        _inputName = _session.InputMetadata.Keys.First();

        // LightGBM ONNX exports typically output [label, probabilities]
        _probOutputName = _session.OutputMetadata.Keys.FirstOrDefault(k =>
            k.Contains("prob", StringComparison.OrdinalIgnoreCase))
            ?? _session.OutputMetadata.Keys.Last();

        _buffer = new float[Metadata.Features.Count];
    }

    public ModelPrediction Predict(in FeatureRow row)
    {
        for (int i = 0; i < Metadata.Features.Count; i++)
        {
            _buffer[i] = FeatureExtractor.ExtractNamedFeature(in row, Metadata.Features[i]);
        }

        var arr = RunRawProbabilities();
        double pShort = 0, pNeutral = 1, pLong = 0;
        AssignFromArray(arr, ref pShort, ref pNeutral, ref pLong);
        return new ModelPrediction(pShort, pNeutral, pLong);
    }

    /// <summary>
    /// Binary Meta-Labeling prediction: returns P(label == 1), i.e., probability that the
    /// Primary Causal signal reaches net-of-cost Take-Profit before Stop-Loss/Timeout.
    /// </summary>
    public double PredictMetaProb(in DollarBarRecord bar)
    {
        for (int i = 0; i < Metadata.Features.Count; i++)
        {
            _buffer[i] = DollarBarBuilder.ExtractBarFeature(in bar, Metadata.Features[i]);
        }

        var arr = RunRawProbabilities();
        for (int i = 0; i < Math.Min(arr.Length, Metadata.Classes.Count); i++)
        {
            if (Metadata.Classes[i] == 1) return arr[i];
        }
        return arr.Length >= 2 ? arr[1] : 0.0;
    }

    private float[] RunRawProbabilities()
    {
        var tensor = new DenseTensor<float>(_buffer, new[] { 1, _buffer.Length });
        var inputs = new List<NamedOnnxValue>(1) { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };

        using var results = _session.Run(inputs);
        var probResult = results.First(r => r.Name == _probOutputName);

        if (probResult.Value is Tensor<float> probTensor)
        {
            return probTensor.ToArray();
        }

        var seq = probResult.AsEnumerable<NamedOnnxValue>();
        var firstMap = seq.FirstOrDefault()?.AsDictionary<long, float>();
        if (firstMap != null)
        {
            var outArr = new float[Metadata.Classes.Count];
            for (int i = 0; i < Metadata.Classes.Count; i++)
            {
                firstMap.TryGetValue(Metadata.Classes[i], out outArr[i]);
            }
            return outArr;
        }
        return Array.Empty<float>();
    }

    private void AssignFromArray(float[] arr, ref double pShort, ref double pNeutral, ref double pLong)
    {
        pShort = 0;
        pNeutral = 0;
        pLong = 0;
        for (int i = 0; i < Math.Min(arr.Length, Metadata.Classes.Count); i++)
        {
            int cls = Metadata.Classes[i];
            if (cls == -1) pShort = arr[i];
            else if (cls == 0) pNeutral = arr[i];
            else if (cls == 1) pLong = arr[i];
        }
    }

    public void Dispose()
    {
        _session.Dispose();
    }
}
