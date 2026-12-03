namespace DotNodeViewer.Analysis.Weights;

/// <summary>
/// Controls how much work the weight statistics analyzer performs per tensor.
/// </summary>
public enum StatisticsDetail
{
    /// <summary>A single streaming pass: moments, counts, ranges, magnitude histogram, percentiles, distinct values, per-channel ranges.</summary>
    Summary,

    /// <summary>Adds a second streaming pass that fills the linear histogram and computes the outlier ratio.</summary>
    Full,
}

/// <summary>
/// Options for <see cref="WeightStatisticsAnalyzer"/>.
/// </summary>
public sealed record WeightStatisticsOptions
{
    /// <summary>
    /// Gets the optional predicate that selects tensors by name; <see langword="null"/> selects all weight tensors.
    /// </summary>
    public Func<string, bool>? TensorFilter { get; init; }

    /// <summary>
    /// Gets the maximum number of tensors analyzed concurrently. Defaults to <c>min(4, cores)</c>, or 1 in the browser.
    /// </summary>
    public int MaxDegreeOfParallelism { get; init; } = OperatingSystem.IsBrowser() ? 1 : Math.Min(4, Environment.ProcessorCount);

    /// <summary>
    /// Gets the size in bytes of each streamed read block. Defaults to 256 KiB.
    /// </summary>
    public int ChunkBytes { get; init; } = 256 * 1024;

    /// <summary>
    /// Gets the maximum number of elements read per tensor before evenly spaced blocks are sampled instead;
    /// <see langword="null"/> reads every element. Sampled results are flagged with <c>IsExact = false</c>.
    /// </summary>
    public long? SampleBudgetElements { get; init; }

    /// <summary>
    /// Gets the amount of work performed per tensor.
    /// </summary>
    public StatisticsDetail Detail { get; init; } = StatisticsDetail.Full;

    /// <summary>
    /// Gets the axis used for per-channel ranges of tensors with rank 2 or more. Defaults to axis 0.
    /// </summary>
    public int ChannelAxis { get; init; }

    /// <summary>
    /// Gets the sparsity at or above which <see cref="WeightHealthIndicator.HighSparsity"/> is raised. Defaults to 0.5.
    /// </summary>
    public double HighSparsityThreshold { get; init; } = 0.5;

    /// <summary>
    /// Gets the excess kurtosis above which <see cref="WeightHealthIndicator.HeavyTailed"/> is raised. Defaults to 10.
    /// </summary>
    public double HeavyTailKurtosisThreshold { get; init; } = 10.0;

    /// <summary>
    /// Gets the number of standard deviations beyond which a value counts as an outlier. Defaults to 6.
    /// </summary>
    public double OutlierSigma { get; init; } = 6.0;

    /// <summary>
    /// Gets the maximum number of distinct values tracked per tensor. Defaults to 4096.
    /// </summary>
    public int DistinctValueCap { get; init; } = 4096;
}
