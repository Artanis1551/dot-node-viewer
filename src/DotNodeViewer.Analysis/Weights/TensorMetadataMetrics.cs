using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Weights;

/// <summary>
/// Shared topology-level weight counting helpers ensuring <see cref="Summary.ModelSummary"/> and
/// <see cref="ModelWeightReport"/> agree on parameter counts, payload byte totals, and data-type breakdowns.
/// </summary>
internal static class TensorMetadataMetrics
{
    public static bool IsWeightTensor(TensorEdge tensor) =>
        tensor.Data is not null && tensor.Kind is TensorKind.Initializer or TensorKind.Constant;

    public static IEnumerable<TensorEdge> EnumerateUniqueWeightTensors(Subgraph subgraph)
    {
        HashSet<string> seen = new(StringComparer.Ordinal);

        foreach (TensorEdge tensor in subgraph.Tensors)
        {
            if (IsWeightTensor(tensor) && seen.Add(tensor.Name))
            {
                yield return tensor;
            }
        }

        foreach (GraphNode node in subgraph.Nodes)
        {
            foreach (NodePort port in node.Inputs)
            {
                foreach (TensorEdge tensor in port.Tensors)
                {
                    if (IsWeightTensor(tensor) && seen.Add(tensor.Name))
                    {
                        yield return tensor;
                    }
                }
            }
        }
    }

    public static long GetPayloadByteLength(TensorEdge tensor) =>
        tensor.Data switch
        {
            TensorDataSlice slice => slice.ByteLength,
            ExternalTensorDataReference external => external.Length ?? 0,
            _ => 0,
        };

    public static DataType GetEffectiveDataType(TensorEdge tensor) =>
        tensor.Data is TensorDataSlice slice ? slice.DataType : tensor.Descriptor.DataType;

    public static long GetTopologyElementCount(TensorEdge tensor)
    {
        long? shapeCount = TensorElementDecoder.TryGetStaticElementCount(tensor.Descriptor.Shape);

        if (tensor.Data is TensorDataSlice slice &&
            slice.Encoding == TensorDataEncoding.Raw &&
            TensorElementDecoder.TryGetKind(slice.DataType, out TensorElementKind kind))
        {
            int bits = TensorElementDecoder.GetBitsPerElement(kind);
            int elementBytes = Math.Max(1, bits / 8);
            long fromBytes = bits == 4 ? slice.ByteLength * 2 : slice.ByteLength / elementBytes;
            return shapeCount is long sc ? Math.Min(sc, fromBytes) : fromBytes;
        }

        return shapeCount ?? 0;
    }
}
