using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis;

/// <summary>
/// Describes how a metric should be interpreted and presented by a host (for example, as a heatmap color scale).
/// </summary>
/// <param name="Id">The stable metric identifier (for example, <c>weights.absmax</c>).</param>
/// <param name="DisplayName">A short human-readable name.</param>
/// <param name="Unit">The unit of the value, or an empty string for dimensionless values.</param>
/// <param name="PrefersLogScale"><see langword="true"/> when the metric spans many orders of magnitude and should be shown on a log scale.</param>
/// <param name="HigherIsWorse"><see langword="true"/> when larger values indicate a problem (for example, NaN counts).</param>
public sealed record MetricDescriptor(
    string Id,
    string DisplayName,
    string Unit,
    bool PrefersLogScale,
    bool HigherIsWorse);

/// <summary>
/// Exposes a per-node numeric metric so UIs can color graph nodes without knowing analyzer internals.
/// </summary>
public interface IMetricProvider
{
    /// <summary>
    /// Gets the descriptor of the metric.
    /// </summary>
    MetricDescriptor Descriptor { get; }

    /// <summary>
    /// Tries to get the metric value of a node.
    /// </summary>
    /// <param name="node">The graph node.</param>
    /// <param name="value">The metric value when this method returns <see langword="true"/>.</param>
    /// <returns><see langword="true"/> when the node has a value for this metric; otherwise <see langword="false"/>.</returns>
    bool TryGetNodeValue(GraphNode node, out double value);
}
