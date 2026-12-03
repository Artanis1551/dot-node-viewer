using System.Text.Json.Serialization;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Weights;

/// <summary>
/// A health observation about the weights of a tensor.
/// </summary>
public enum WeightHealthIndicator
{
    /// <summary>Every sampled element is zero.</summary>
    AllZero,

    /// <summary>At least one sampled element is NaN.</summary>
    HasNaN,

    /// <summary>At least one sampled element is positive or negative infinity.</summary>
    HasInfinity,

    /// <summary>The fraction of zero elements is at or above <see cref="WeightStatisticsOptions.HighSparsityThreshold"/>.</summary>
    HighSparsity,

    /// <summary>The excess kurtosis is above <see cref="WeightStatisticsOptions.HeavyTailKurtosisThreshold"/>, indicating outlier-dominated weights that are hard to quantize.</summary>
    HeavyTailed,

    /// <summary>All finite elements have the same value.</summary>
    ConstantValue,

    /// <summary>A floating-point tensor holds at most 256 distinct values, suggesting it was quantized and stored as float.</summary>
    QuantizedLooking,
}

/// <summary>
/// A fixed-width linear histogram of the finite values of a tensor.
/// </summary>
/// <param name="Min">The lower edge of the first bin (the minimum finite value).</param>
/// <param name="Max">The upper edge of the last bin (the maximum finite value).</param>
/// <param name="Counts">The element count per bin; bins are equal-width over [<paramref name="Min"/>, <paramref name="Max"/>] and the last bin is closed.</param>
public sealed record LinearHistogram(double Min, double Max, IReadOnlyList<long> Counts);

/// <summary>
/// A histogram of <c>floor(log2(|x|))</c> over the finite, non-zero values of a tensor.
/// </summary>
/// <param name="MinExponent">The exponent of the first bin. Values below it are counted in the first bin and values above the last bin are counted in the last bin.</param>
/// <param name="Counts">The element count per exponent bin.</param>
public sealed record MagnitudeHistogram(int MinExponent, IReadOnlyList<long> Counts);

/// <summary>
/// A percentile of the finite values of a tensor.
/// </summary>
/// <param name="Percentile">The percentile in the range 0 to 100.</param>
/// <param name="Value">The approximate value; the relative error is at most about 0.8% (2^-7).</param>
public sealed record PercentileValue(double Percentile, double Value);

/// <summary>
/// Per-channel value ranges along one tensor axis.
/// </summary>
/// <param name="Axis">The channel axis.</param>
/// <param name="ChannelCount">The number of channels (the size of <paramref name="Axis"/>).</param>
/// <param name="Min">The minimum finite value per channel, or <see langword="null"/> for channels without finite samples.</param>
/// <param name="Max">The maximum finite value per channel, or <see langword="null"/> for channels without finite samples.</param>
/// <param name="AbsMax">The maximum absolute finite value per channel, or <see langword="null"/> for channels without finite samples.</param>
public sealed record ChannelRanges(
    int Axis,
    int ChannelCount,
    IReadOnlyList<double?> Min,
    IReadOnlyList<double?> Max,
    IReadOnlyList<double?> AbsMax);

/// <summary>
/// Statistics for the weights of one tensor.
/// </summary>
/// <param name="SubgraphName">The name of the subgraph that owns the tensor.</param>
/// <param name="TensorName">The tensor name.</param>
/// <param name="Kind">The tensor kind (initializer or constant).</param>
/// <param name="DataType">The element data type.</param>
/// <param name="Shape">The display string of the tensor shape.</param>
/// <param name="ByteLength">The size of the stored payload in bytes.</param>
/// <param name="IsComputed"><see langword="false"/> when the tensor could not be analyzed; see <paramref name="Diagnostics"/>.</param>
/// <param name="ElementCount">The number of elements in the tensor.</param>
/// <param name="SampledCount">The number of elements the statistics were computed from.</param>
/// <param name="IsExact"><see langword="true"/> when every element was read; <see langword="false"/> when the result is sampled.</param>
/// <param name="Min">The minimum finite value.</param>
/// <param name="Max">The maximum finite value.</param>
/// <param name="Mean">The mean of the finite values.</param>
/// <param name="StdDev">The population standard deviation of the finite values.</param>
/// <param name="AbsMax">The maximum absolute finite value.</param>
/// <param name="ZeroCount">The number of elements equal to zero.</param>
/// <param name="NaNCount">The number of NaN elements.</param>
/// <param name="PositiveInfinityCount">The number of <c>+Inf</c> elements.</param>
/// <param name="NegativeInfinityCount">The number of <c>-Inf</c> elements.</param>
/// <param name="Sparsity">The fraction of sampled elements equal to zero.</param>
/// <param name="ExcessKurtosis">The population excess kurtosis of the finite values; 0 for a normal distribution.</param>
/// <param name="OutlierRatio">The fraction of finite values further than <see cref="WeightStatisticsOptions.OutlierSigma"/> standard deviations from the mean; only computed with <see cref="StatisticsDetail.Full"/>.</param>
/// <param name="DistinctValueCount">The number of distinct finite values, capped at <see cref="WeightStatisticsOptions.DistinctValueCap"/>.</param>
/// <param name="DistinctValueCountIsCapped"><see langword="true"/> when more distinct values exist than <paramref name="DistinctValueCount"/>.</param>
/// <param name="EffectiveBitWidth"><c>ceil(log2(distinct))</c> when the distinct count is not capped; otherwise <see langword="null"/>.</param>
/// <param name="Histogram">The 256-bin linear histogram; only computed with <see cref="StatisticsDetail.Full"/> and when the values are not constant.</param>
/// <param name="MagnitudeHistogram">The log2 magnitude histogram.</param>
/// <param name="Percentiles">Approximate percentiles of the finite values.</param>
/// <param name="PerChannel">Per-channel ranges, or <see langword="null"/> when the tensor has no usable channel axis.</param>
/// <param name="Flags">The health flags raised for this tensor.</param>
/// <param name="Diagnostics">Diagnostics about unsupported or approximate aspects of this tensor.</param>
public sealed record TensorStatistics(
    string SubgraphName,
    string TensorName,
    TensorKind Kind,
    DataType DataType,
    string Shape,
    long ByteLength,
    bool IsComputed,
    long ElementCount,
    long SampledCount,
    bool IsExact,
    double? Min,
    double? Max,
    double? Mean,
    double? StdDev,
    double? AbsMax,
    long ZeroCount,
    [property: JsonPropertyName("nanCount")] long NaNCount,
    long PositiveInfinityCount,
    long NegativeInfinityCount,
    double Sparsity,
    double? ExcessKurtosis,
    double? OutlierRatio,
    long DistinctValueCount,
    bool DistinctValueCountIsCapped,
    int? EffectiveBitWidth,
    LinearHistogram? Histogram,
    MagnitudeHistogram? MagnitudeHistogram,
    IReadOnlyList<PercentileValue> Percentiles,
    ChannelRanges? PerChannel,
    IReadOnlyList<WeightHealthIndicator> Flags,
    IReadOnlyList<AnalysisDiagnostic> Diagnostics);
