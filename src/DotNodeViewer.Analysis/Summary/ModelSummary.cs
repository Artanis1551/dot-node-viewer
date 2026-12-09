using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Summary;

/// <summary>
/// Fast, zero-I/O structural summary of an entire <see cref="ModelGraph"/> aggregated across all subgraphs.
/// </summary>
/// <param name="FormatId">The canonical format identifier string (for example, <c>"onnx"</c>).</param>
/// <param name="FormatDisplayName">The formatted human-readable format and version string.</param>
/// <param name="Producer">The optional producer tool or framework string.</param>
/// <param name="SubgraphCount">The total number of top-level subgraphs in the model.</param>
/// <param name="TotalNodeCount">The total number of operator nodes across all subgraphs.</param>
/// <param name="TotalTensorCount">The total number of declared tensor edges across all subgraphs.</param>
/// <param name="WeightTensorCount">The total number of distinct weight/constant tensors across all subgraphs.</param>
/// <param name="QuantizedTensorCount">The total number of quantized tensors across all subgraphs.</param>
/// <param name="BlockQuantizedTensorCount">The total number of block-quantized tensors across all subgraphs.</param>
/// <param name="ParameterCount">The total number of weight/constant elements across all subgraphs.</param>
/// <param name="TotalWeightBytes">The total stored payload size in bytes across all weight tensors.</param>
/// <param name="BytesByDataType">The weight payload bytes grouped by element data type name.</param>
/// <param name="OperatorCategoryCounts">The aggregated operator counts grouped by <see cref="OperatorCategory"/>.</param>
/// <param name="HasDynamicShapes"><see langword="true"/> if any subgraph contains dynamic or symbolic tensor dimensions.</param>
/// <param name="DetectedDelegates">The distinct hardware or runtime delegate names detected across the model.</param>
/// <param name="Subgraphs">The per-subgraph summaries in model order.</param>
public sealed record ModelSummary(
    string FormatId,
    string FormatDisplayName,
    string? Producer,
    int SubgraphCount,
    int TotalNodeCount,
    int TotalTensorCount,
    int WeightTensorCount,
    int QuantizedTensorCount,
    int BlockQuantizedTensorCount,
    long ParameterCount,
    long TotalWeightBytes,
    IReadOnlyDictionary<string, long> BytesByDataType,
    IReadOnlyDictionary<OperatorCategory, int> OperatorCategoryCounts,
    bool HasDynamicShapes,
    IReadOnlyList<string> DetectedDelegates,
    IReadOnlyList<SubgraphSummary> Subgraphs)
{
    /// <summary>
    /// Gets a value indicating whether any tensor in this model is quantized.
    /// </summary>
    public bool IsQuantized => QuantizedTensorCount > 0;

    /// <summary>
    /// Gets a value indicating whether any tensor in this model uses block-wise quantization.
    /// </summary>
    public bool HasBlockQuantization => BlockQuantizedTensorCount > 0;

    /// <summary>
    /// Computes a zero-I/O structural <see cref="ModelSummary"/> from <paramref name="graph"/>.
    /// </summary>
    /// <param name="graph">The model graph to summarize.</param>
    /// <returns>An immutable <see cref="ModelSummary"/>.</returns>
    public static ModelSummary Compute(ModelGraph graph)
    {
        ArgumentNullException.ThrowIfNull(graph);

        SubgraphSummary[] subgraphSummaries = new SubgraphSummary[graph.Subgraphs.Count];
        int totalNodes = 0;
        int totalTensors = 0;
        int weightTensors = 0;
        int quantizedTensors = 0;
        int blockQuantizedTensors = 0;
        long totalParams = 0;
        long totalBytes = 0;
        bool hasDynamicShapes = false;

        SortedDictionary<string, long> bytesByType = new(StringComparer.Ordinal);
        Dictionary<OperatorCategory, int> categoryCounts = new();
        List<string> delegates = [];
        HashSet<string> seenDelegates = new(StringComparer.OrdinalIgnoreCase);

        for (int i = 0; i < graph.Subgraphs.Count; i++)
        {
            SubgraphSummary sub = SubgraphSummary.Compute(graph.Subgraphs[i]);
            subgraphSummaries[i] = sub;

            totalNodes += sub.NodeCount;
            totalTensors += sub.TensorCount;
            weightTensors += sub.WeightTensorCount;
            quantizedTensors += sub.QuantizedTensorCount;
            blockQuantizedTensors += sub.BlockQuantizedTensorCount;
            totalParams += sub.ParameterCount;
            totalBytes += sub.TotalWeightBytes;
            hasDynamicShapes |= sub.HasDynamicShapes;

            foreach ((string dtype, long bytes) in sub.BytesByDataType)
            {
                bytesByType[dtype] = bytesByType.GetValueOrDefault(dtype) + bytes;
            }

            foreach ((OperatorCategory category, int count) in sub.OperatorCategoryCounts)
            {
                categoryCounts[category] = categoryCounts.GetValueOrDefault(category) + count;
            }

            foreach (string del in sub.DetectedDelegates)
            {
                if (seenDelegates.Add(del))
                {
                    delegates.Add(del);
                }
            }
        }

        return new ModelSummary(
            FormatId: graph.Format.Id.Value,
            FormatDisplayName: graph.Format.ToDisplayString(),
            Producer: graph.Producer,
            SubgraphCount: graph.Subgraphs.Count,
            TotalNodeCount: totalNodes,
            TotalTensorCount: totalTensors,
            WeightTensorCount: weightTensors,
            QuantizedTensorCount: quantizedTensors,
            BlockQuantizedTensorCount: blockQuantizedTensors,
            ParameterCount: totalParams,
            TotalWeightBytes: totalBytes,
            BytesByDataType: bytesByType,
            OperatorCategoryCounts: categoryCounts,
            HasDynamicShapes: hasDynamicShapes,
            DetectedDelegates: delegates,
            Subgraphs: subgraphSummaries);
    }
}
