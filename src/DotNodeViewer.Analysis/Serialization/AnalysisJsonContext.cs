using System.Text.Json;
using System.Text.Json.Serialization;
using DotNodeViewer.Analysis.Weights;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Serialization;

/// <summary>
/// Source-generated (NativeAOT and trim safe) JSON serialization metadata for analysis results.
/// Property names are camelCase, enums are written as strings, and undefined values are <c>null</c>.
/// </summary>
[JsonSourceGenerationOptions(
    WriteIndented = true,
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    Converters =
    [
        typeof(JsonStringEnumConverter<DataType>),
        typeof(JsonStringEnumConverter<TensorKind>),
        typeof(JsonStringEnumConverter<WeightHealthIndicator>),
        typeof(JsonStringEnumConverter<AnalysisSeverity>),
    ])]
[JsonSerializable(typeof(ModelWeightReport))]
[JsonSerializable(typeof(TensorStatistics))]
public sealed partial class AnalysisJsonContext : JsonSerializerContext
{
    /// <summary>
    /// Serializes a <see cref="ModelWeightReport"/> to indented JSON.
    /// </summary>
    /// <param name="report">The report to serialize.</param>
    /// <returns>The JSON text.</returns>
    public static string Serialize(ModelWeightReport report)
    {
        ArgumentNullException.ThrowIfNull(report);
        return JsonSerializer.Serialize(report, Default.ModelWeightReport);
    }
}
