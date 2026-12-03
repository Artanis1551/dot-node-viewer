using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Weights;

/// <summary>
/// The weight statistics of a whole model.
/// </summary>
/// <param name="ModelName">The display name of the analyzed model.</param>
/// <param name="Tensors">The per-tensor statistics in model order (including tensors that could not be analyzed).</param>
/// <param name="ParameterCount">The total number of weight elements.</param>
/// <param name="TotalWeightBytes">The total size of all weight payloads in bytes.</param>
/// <param name="BytesByDataType">The payload bytes grouped by element data type name.</param>
/// <param name="FlagCounts">The number of tensors raising each <see cref="WeightHealthIndicator"/>, keyed by flag name.</param>
/// <param name="IsExact"><see langword="true"/> when every analyzed tensor was read completely.</param>
/// <param name="Diagnostics">All diagnostics raised for individual tensors.</param>
public sealed record ModelWeightReport(
    string ModelName,
    IReadOnlyList<TensorStatistics> Tensors,
    long ParameterCount,
    long TotalWeightBytes,
    IReadOnlyDictionary<string, long> BytesByDataType,
    IReadOnlyDictionary<string, int> FlagCounts,
    bool IsExact,
    IReadOnlyList<AnalysisDiagnostic> Diagnostics)
{
    /// <summary>The metric id of the largest absolute weight per node.</summary>
    public const string AbsMaxMetricId = "weights.absmax";

    /// <summary>The metric id of the largest weight standard deviation per node.</summary>
    public const string StdDevMetricId = "weights.std";

    /// <summary>The metric id of the element-weighted weight sparsity per node.</summary>
    public const string SparsityMetricId = "weights.sparsity";

    /// <summary>The metric id of the count of NaN and infinite weights per node.</summary>
    public const string NonFiniteMetricId = "weights.nonfinite_count";

    /// <summary>The metric id of the weight payload size in bytes per node.</summary>
    public const string BytesMetricId = "weights.bytes";

    /// <summary>
    /// Creates the metric providers that map this report onto the nodes of <paramref name="graph"/> (a node's value aggregates
    /// all weight tensors it consumes), so a UI can color nodes without knowing analyzer internals.
    /// </summary>
    /// <param name="graph">The graph the report was computed for.</param>
    /// <returns>One provider per weight metric.</returns>
    public IReadOnlyList<IMetricProvider> CreateMetricProviders(ModelGraph graph)
    {
        ArgumentNullException.ThrowIfNull(graph);

        Dictionary<(string Subgraph, string Tensor), TensorStatistics> lookup = new();
        foreach (TensorStatistics tensor in Tensors)
        {
            lookup[(tensor.SubgraphName, tensor.TensorName)] = tensor;
        }

        Dictionary<GraphNode, List<TensorStatistics>> nodeTensors = new(ReferenceEqualityComparer.Instance);
        foreach (Subgraph subgraph in graph.Subgraphs)
        {
            foreach (GraphNode node in subgraph.Nodes)
            {
                List<TensorStatistics>? list = null;
                foreach (NodePort port in node.Inputs)
                {
                    foreach (TensorEdge edge in port.Tensors)
                    {
                        if (lookup.TryGetValue((subgraph.Name, edge.Name), out TensorStatistics? stats))
                        {
                            (list ??= []).Add(stats);
                        }
                    }
                }

                if (list is not null)
                {
                    nodeTensors[node] = list;
                }
            }
        }

        return
        [
            new WeightMetricProvider(
                new MetricDescriptor(AbsMaxMetricId, "Max |weight|", string.Empty, PrefersLogScale: true, HigherIsWorse: false),
                nodeTensors,
                tensors => MaxOf(tensors, t => t.AbsMax)),
            new WeightMetricProvider(
                new MetricDescriptor(StdDevMetricId, "Weight std. deviation", string.Empty, PrefersLogScale: true, HigherIsWorse: false),
                nodeTensors,
                tensors => MaxOf(tensors, t => t.StdDev)),
            new WeightMetricProvider(
                new MetricDescriptor(SparsityMetricId, "Weight sparsity", "fraction", PrefersLogScale: false, HigherIsWorse: false),
                nodeTensors,
                WeightedSparsity),
            new WeightMetricProvider(
                new MetricDescriptor(NonFiniteMetricId, "NaN / Inf weights", "elements", PrefersLogScale: false, HigherIsWorse: true),
                nodeTensors,
                tensors => tensors.Sum(t => t.NaNCount + t.PositiveInfinityCount + t.NegativeInfinityCount)),
            new WeightMetricProvider(
                new MetricDescriptor(BytesMetricId, "Weight bytes", "bytes", PrefersLogScale: true, HigherIsWorse: false),
                nodeTensors,
                tensors => tensors.Sum(t => t.ByteLength)),
        ];
    }

    internal static ModelWeightReport Create(string modelName, IReadOnlyList<TensorStatistics> tensors)
    {
        long parameters = 0;
        long bytes = 0;
        bool exact = true;
        SortedDictionary<string, long> byType = new(StringComparer.Ordinal);
        SortedDictionary<string, int> flagCounts = new(StringComparer.Ordinal);
        List<AnalysisDiagnostic> diagnostics = [];
        foreach (TensorStatistics tensor in tensors)
        {
            parameters += tensor.ElementCount;
            bytes += tensor.ByteLength;
            exact &= tensor.IsComputed && tensor.IsExact;
            string key = tensor.DataType.ToString();
            byType[key] = byType.GetValueOrDefault(key) + tensor.ByteLength;
            foreach (WeightHealthIndicator flag in tensor.Flags)
            {
                string flagName = flag.ToString();
                flagCounts[flagName] = flagCounts.GetValueOrDefault(flagName) + 1;
            }

            diagnostics.AddRange(tensor.Diagnostics);
        }

        return new ModelWeightReport(modelName, tensors, parameters, bytes, byType, flagCounts, exact, diagnostics);
    }

    private static double? MaxOf(IEnumerable<TensorStatistics> tensors, Func<TensorStatistics, double?> selector)
    {
        double? best = null;
        foreach (TensorStatistics tensor in tensors)
        {
            if (tensor.IsComputed && selector(tensor) is { } value && (best is null || value > best))
            {
                best = value;
            }
        }

        return best;
    }

    private static double? WeightedSparsity(IEnumerable<TensorStatistics> tensors)
    {
        double zeros = 0;
        double total = 0;
        foreach (TensorStatistics tensor in tensors)
        {
            if (tensor.IsComputed && tensor.SampledCount > 0)
            {
                zeros += tensor.ZeroCount;
                total += tensor.SampledCount;
            }
        }

        return total > 0 ? zeros / total : null;
    }

    private sealed class WeightMetricProvider : IMetricProvider
    {
        private readonly IReadOnlyDictionary<GraphNode, List<TensorStatistics>> _nodeTensors;
        private readonly Func<IEnumerable<TensorStatistics>, double?> _aggregate;

        public WeightMetricProvider(
            MetricDescriptor descriptor,
            IReadOnlyDictionary<GraphNode, List<TensorStatistics>> nodeTensors,
            Func<IEnumerable<TensorStatistics>, double?> aggregate)
        {
            Descriptor = descriptor;
            _nodeTensors = nodeTensors;
            _aggregate = aggregate;
        }

        public MetricDescriptor Descriptor { get; }

        public bool TryGetNodeValue(GraphNode node, out double value)
        {
            if (_nodeTensors.TryGetValue(node, out List<TensorStatistics>? tensors) && _aggregate(tensors) is { } aggregated)
            {
                value = aggregated;
                return true;
            }

            value = 0;
            return false;
        }
    }
}
