using DotNodeViewer.Analysis.Weights;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Summary;

/// <summary>
/// Fast, zero-I/O structural summary of a single <see cref="Subgraph"/> computed purely from IR metadata.
/// </summary>
/// <param name="SubgraphName">The name of the summarized subgraph.</param>
/// <param name="NodeCount">The number of operator nodes in the subgraph.</param>
/// <param name="TensorCount">The number of declared tensor edges in <see cref="Subgraph.Tensors"/>.</param>
/// <param name="InputCount">The number of formal subgraph input ports.</param>
/// <param name="OutputCount">The number of formal subgraph output ports.</param>
/// <param name="WeightTensorCount">The number of distinct initializer and constant weight tensors with backing data.</param>
/// <param name="QuantizedTensorCount">The number of tensors carrying quantization metadata or quantized element data types.</param>
/// <param name="BlockQuantizedTensorCount">The number of tensors carrying <see cref="BlockQuantization"/> metadata.</param>
/// <param name="ParameterCount">The total number of weight/constant elements in the subgraph.</param>
/// <param name="TotalWeightBytes">The total stored payload size in bytes across all weight tensors in the subgraph.</param>
/// <param name="BytesByDataType">The weight payload bytes grouped by element data type name.</param>
/// <param name="OperatorCategoryCounts">The operator counts grouped by <see cref="OperatorCategory"/>.</param>
/// <param name="HasDynamicShapes"><see langword="true"/> if any tensor shape in the subgraph contains dynamic or symbolic dimensions.</param>
/// <param name="DetectedDelegates">The distinct hardware or runtime delegate names detected among the subgraph's operators.</param>
public sealed record SubgraphSummary(
    string SubgraphName,
    int NodeCount,
    int TensorCount,
    int InputCount,
    int OutputCount,
    int WeightTensorCount,
    int QuantizedTensorCount,
    int BlockQuantizedTensorCount,
    long ParameterCount,
    long TotalWeightBytes,
    IReadOnlyDictionary<string, long> BytesByDataType,
    IReadOnlyDictionary<OperatorCategory, int> OperatorCategoryCounts,
    bool HasDynamicShapes,
    IReadOnlyList<string> DetectedDelegates)
{
    /// <summary>
    /// Gets a value indicating whether any tensor in this subgraph is quantized.
    /// </summary>
    public bool IsQuantized => QuantizedTensorCount > 0;

    /// <summary>
    /// Gets a value indicating whether any tensor in this subgraph uses block-wise quantization.
    /// </summary>
    public bool HasBlockQuantization => BlockQuantizedTensorCount > 0;

    /// <summary>
    /// Computes a zero-I/O structural <see cref="SubgraphSummary"/> from <paramref name="subgraph"/>.
    /// </summary>
    /// <param name="subgraph">The subgraph to summarize.</param>
    /// <returns>An immutable <see cref="SubgraphSummary"/>.</returns>
    public static SubgraphSummary Compute(Subgraph subgraph)
    {
        ArgumentNullException.ThrowIfNull(subgraph);

        int quantizedCount = 0;
        int blockQuantizedCount = 0;
        bool hasDynamicShapes = false;

        foreach (TensorEdge tensor in subgraph.Tensors)
        {
            if (tensor.Descriptor.Quantization is BlockQuantization)
            {
                blockQuantizedCount++;
                quantizedCount++;
            }
            else if (IsQuantizedTensor(tensor.Descriptor))
            {
                quantizedCount++;
            }

            if (!hasDynamicShapes && ContainsDynamicOrSymbolicDimension(tensor.Descriptor.Shape))
            {
                hasDynamicShapes = true;
            }
        }

        int weightTensorCount = 0;
        long parameterCount = 0;
        long totalWeightBytes = 0;
        SortedDictionary<string, long> bytesByDataType = new(StringComparer.Ordinal);

        foreach (TensorEdge weight in TensorMetadataMetrics.EnumerateUniqueWeightTensors(subgraph))
        {
            weightTensorCount++;
            parameterCount += TensorMetadataMetrics.GetTopologyElementCount(weight);
            long byteLen = TensorMetadataMetrics.GetPayloadByteLength(weight);
            totalWeightBytes += byteLen;

            string dtypeKey = TensorMetadataMetrics.GetEffectiveDataType(weight).ToString();
            bytesByDataType[dtypeKey] = bytesByDataType.GetValueOrDefault(dtypeKey) + byteLen;
        }

        Dictionary<OperatorCategory, int> categoryCounts = new();
        List<string> delegates = [];
        HashSet<string> seenDelegates = new(StringComparer.OrdinalIgnoreCase);

        foreach (GraphNode node in subgraph.Nodes)
        {
            OperatorCategory category = node.Operator.Category;
            categoryCounts[category] = categoryCounts.GetValueOrDefault(category) + 1;

            string? delegateLabel = DetectDelegateLabel(node.Operator.Name);
            if (delegateLabel is not null && seenDelegates.Add(delegateLabel))
            {
                delegates.Add(delegateLabel);
            }
        }

        return new SubgraphSummary(
            SubgraphName: subgraph.Name,
            NodeCount: subgraph.Nodes.Count,
            TensorCount: subgraph.Tensors.Count,
            InputCount: subgraph.Inputs.Count,
            OutputCount: subgraph.Outputs.Count,
            WeightTensorCount: weightTensorCount,
            QuantizedTensorCount: quantizedCount,
            BlockQuantizedTensorCount: blockQuantizedCount,
            ParameterCount: parameterCount,
            TotalWeightBytes: totalWeightBytes,
            BytesByDataType: bytesByDataType,
            OperatorCategoryCounts: categoryCounts,
            HasDynamicShapes: hasDynamicShapes,
            DetectedDelegates: delegates);
    }

    /// <summary>
    /// Determines whether <paramref name="dataType"/> represents an integer or sub-byte quantized element type.
    /// </summary>
    /// <param name="dataType">The element data type to check.</param>
    /// <returns><see langword="true"/> for quantized/sub-byte integer data types; otherwise, <see langword="false"/>.</returns>
    public static bool IsQuantizedDataType(DataType dataType) =>
        dataType is DataType.Int4
            or DataType.UInt4
            or DataType.Int8
            or DataType.UInt8
            or DataType.QuantizedInt8
            or DataType.QuantizedUInt8
            or DataType.QuantizedInt16
            or DataType.QuantizedInt32;

    /// <summary>
    /// Determines whether a <see cref="TensorDescriptor"/> carries quantization metadata or uses a quantized data type.
    /// </summary>
    /// <param name="descriptor">The tensor descriptor to inspect.</param>
    /// <returns><see langword="true"/> if quantized; otherwise, <see langword="false"/>.</returns>
    public static bool IsQuantizedTensor(TensorDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        return descriptor.Quantization is not null || IsQuantizedDataType(descriptor.DataType);
    }

    private static bool ContainsDynamicOrSymbolicDimension(TensorShape? shape)
    {
        if (shape is null)
        {
            return false;
        }

        for (int i = 0; i < shape.Dimensions.Count; i++)
        {
            if (shape.Dimensions[i] is TensorDimension.Dynamic or TensorDimension.Symbolic)
            {
                return true;
            }
        }

        return false;
    }

    private static string? DetectDelegateLabel(string opName)
    {
        if (opName.Contains("xnnpack", StringComparison.OrdinalIgnoreCase))
        {
            return "XNNPACK";
        }

        if (opName.Contains("ethos-u", StringComparison.OrdinalIgnoreCase) ||
            opName.Contains("ethosu", StringComparison.OrdinalIgnoreCase))
        {
            return "Ethos-U";
        }

        if (opName.Contains("delegate", StringComparison.OrdinalIgnoreCase))
        {
            return opName;
        }

        return null;
    }
}
