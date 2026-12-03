namespace DotNodeViewer.Analysis.Weights;

/// <summary>
/// Streaming accumulator for the statistics of one tensor. Pass 1 consumes decoded chunks via <see cref="AddChunk"/>;
/// the optional pass 2 (<see cref="BeginSecondPass"/>/<see cref="AddSecondPassChunk"/>) fills the exact linear histogram
/// and counts outliers using the pass-1 mean and standard deviation.
/// </summary>
/// <remarks>
/// Moments are accumulated per chunk with a two-pass formula and merged with the Pébay (2008) pairwise update, which is
/// numerically stable and associative, so results do not depend on chunk size.
/// </remarks>
internal sealed class TensorAccumulator
{
    public const int LinearBins = 256;
    public const int MagnitudeMinExponent = -40;
    public const int MagnitudeBins = 64;

    private readonly PercentileSketch _sketch = new();
    private readonly DistinctValueTracker _distinct;

    // Per-channel state (null when not applicable).
    private readonly double[]? _channelMin;
    private readonly double[]? _channelMax;
    private readonly bool[]? _channelSeen;
    private readonly long _channelInner;
    private readonly int _channelCount;

    // Pass-2 state.
    private long[]? _histogram;
    private double[]? _edges;
    private double _histFirst;
    private double _histDenominator;
    private double _outlierThreshold;
    private double _meanForOutliers;
    private long _outliers;
    private long _pass2Finite;

    // Running moments of finite values.
    private long _n;
    private double _mean;
    private double _m2;
    private double _m3;
    private double _m4;

    public TensorAccumulator(int distinctCap, int channelCount, long channelInner)
    {
        _distinct = new DistinctValueTracker(distinctCap);
        if (channelCount > 0 && channelInner > 0)
        {
            _channelCount = channelCount;
            _channelInner = channelInner;
            _channelMin = new double[channelCount];
            _channelMax = new double[channelCount];
            _channelSeen = new bool[channelCount];
        }
    }

    public long SampledCount { get; private set; }

    public long FiniteCount => _n;

    public long ZeroCount { get; private set; }

    public long NaNCount { get; private set; }

    public long PositiveInfinityCount { get; private set; }

    public long NegativeInfinityCount { get; private set; }

    public double Minimum { get; private set; } = double.PositiveInfinity;

    public double Maximum { get; private set; } = double.NegativeInfinity;

    public double Mean => _mean;

    public double StdDev => _n > 0 ? Math.Sqrt(_m2 / _n) : 0.0;

    public double? ExcessKurtosis => _n >= 4 && _m2 > 0 ? ((_n * _m4) / (_m2 * _m2)) - 3.0 : null;

    public int DistinctCount => _distinct.Count;

    public bool DistinctIsCapped => _distinct.IsCapped;

    public long Outliers => _outliers;

    public long SecondPassFiniteCount => _pass2Finite;

    public long[]? Histogram => _histogram;

    /// <summary>
    /// Consumes a chunk of decoded values. The span is reordered in place (finite values are compacted to the front).
    /// </summary>
    /// <param name="values">The decoded values.</param>
    /// <param name="firstElementIndex">The absolute element index of <paramref name="values"/>[0] within the tensor.</param>
    public void AddChunk(Span<double> values, long firstElementIndex)
    {
        SampledCount += values.Length;

        if (_channelMin is not null)
        {
            UpdateChannels(values, firstElementIndex);
        }

        int finite = 0;
        double sum = 0;
        double min = Minimum;
        double max = Maximum;
        long zeros = 0;
        for (int i = 0; i < values.Length; i++)
        {
            double v = values[i];
            if (!double.IsFinite(v))
            {
                if (double.IsNaN(v))
                {
                    NaNCount++;
                }
                else if (v > 0)
                {
                    PositiveInfinityCount++;
                }
                else
                {
                    NegativeInfinityCount++;
                }

                continue;
            }

            if (v == 0.0)
            {
                zeros++;
            }

            if (v < min)
            {
                min = v;
            }

            if (v > max)
            {
                max = v;
            }

            sum += v;
            values[finite++] = v;
        }

        ZeroCount += zeros;
        Minimum = min;
        Maximum = max;
        if (finite == 0)
        {
            return;
        }

        Span<double> finiteValues = values[..finite];
        for (int i = 0; i < finiteValues.Length; i++)
        {
            double v = finiteValues[i];
            _sketch.Add(v);
            _distinct.Add(v);
        }

        double chunkMean = sum / finite;
        double m2 = 0;
        double m3 = 0;
        double m4 = 0;
        for (int i = 0; i < finiteValues.Length; i++)
        {
            double d = finiteValues[i] - chunkMean;
            double d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
            m4 += d2 * d2;
        }

        Merge(finite, chunkMean, m2, m3, m4);
    }

    public IReadOnlyList<PercentileValue> GetPercentiles(IReadOnlyList<double> percentiles)
    {
        if (_n == 0)
        {
            return Array.Empty<PercentileValue>();
        }

        PercentileValue[] result = new PercentileValue[percentiles.Count];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = new PercentileValue(percentiles[i], _sketch.GetPercentile(percentiles[i], Minimum, Maximum));
        }

        return result;
    }

    public MagnitudeHistogram? GetMagnitudeHistogram() =>
        _n == 0 || _n == ZeroCount
            ? null
            : new MagnitudeHistogram(MagnitudeMinExponent, _sketch.GetMagnitudeHistogram(MagnitudeMinExponent, MagnitudeBins));

    public ChannelRanges? GetChannelRanges(int axis)
    {
        if (_channelMin is null || _channelMax is null || _channelSeen is null)
        {
            return null;
        }

        double?[] min = new double?[_channelCount];
        double?[] max = new double?[_channelCount];
        double?[] absMax = new double?[_channelCount];
        for (int c = 0; c < _channelCount; c++)
        {
            if (!_channelSeen[c])
            {
                continue;
            }

            min[c] = _channelMin[c];
            max[c] = _channelMax[c];
            absMax[c] = Math.Max(Math.Abs(_channelMin[c]), Math.Abs(_channelMax[c]));
        }

        return new ChannelRanges(axis, _channelCount, min, max, absMax);
    }

    /// <summary>
    /// Prepares pass 2 using the final pass-1 range and moments.
    /// </summary>
    public void BeginSecondPass(double outlierSigma)
    {
        _meanForOutliers = _mean;
        double sigma = StdDev;
        _outlierThreshold = sigma > 0 ? outlierSigma * sigma : double.PositiveInfinity;
        if (_n > 0 && Maximum > Minimum)
        {
            _histogram = new long[LinearBins];
            _histFirst = Minimum;
            _histDenominator = Maximum - Minimum;

            // Mirrors numpy.linspace(first, last, bins + 1) so bin assignment matches numpy.histogram exactly.
            _edges = new double[LinearBins + 1];
            double step = _histDenominator / LinearBins;
            for (int i = 0; i <= LinearBins; i++)
            {
                _edges[i] = (i * step) + Minimum;
            }

            _edges[LinearBins] = Maximum;
        }
    }

    public void AddSecondPassChunk(ReadOnlySpan<double> values)
    {
        long[]? histogram = _histogram;
        double[]? edges = _edges;
        for (int i = 0; i < values.Length; i++)
        {
            double v = values[i];
            if (!double.IsFinite(v))
            {
                continue;
            }

            _pass2Finite++;
            if (Math.Abs(v - _meanForOutliers) > _outlierThreshold)
            {
                _outliers++;
            }

            if (histogram is null || edges is null)
            {
                continue;
            }

            int index = (int)((v - _histFirst) / _histDenominator * LinearBins);
            if (index == LinearBins)
            {
                index--;
            }

            if (v < edges[index])
            {
                index--;
            }

            if (v >= edges[index + 1] && index != LinearBins - 1)
            {
                index++;
            }

            histogram[index]++;
        }
    }

    private void UpdateChannels(ReadOnlySpan<double> values, long firstElementIndex)
    {
        double[] channelMin = _channelMin!;
        double[] channelMax = _channelMax!;
        bool[] seen = _channelSeen!;

        long inner = _channelInner;
        int channel = (int)((firstElementIndex / inner) % _channelCount);
        long remaining = inner - (firstElementIndex % inner);
        for (int i = 0; i < values.Length; i++)
        {
            double v = values[i];
            if (double.IsFinite(v))
            {
                if (!seen[channel])
                {
                    seen[channel] = true;
                    channelMin[channel] = v;
                    channelMax[channel] = v;
                }
                else if (v < channelMin[channel])
                {
                    channelMin[channel] = v;
                }
                else if (v > channelMax[channel])
                {
                    channelMax[channel] = v;
                }
            }

            if (--remaining == 0)
            {
                remaining = inner;
                if (++channel == _channelCount)
                {
                    channel = 0;
                }
            }
        }
    }

    private void Merge(long nB, double meanB, double m2B, double m3B, double m4B)
    {
        long nA = _n;
        if (nA == 0)
        {
            _n = nB;
            _mean = meanB;
            _m2 = m2B;
            _m3 = m3B;
            _m4 = m4B;
            return;
        }

        double n = nA + nB;
        double delta = meanB - _mean;
        double delta2 = delta * delta;
        double delta3 = delta2 * delta;
        double delta4 = delta2 * delta2;
        double a = nA;
        double b = nB;

        double m4 = _m4 + m4B
            + (delta4 * a * b * ((a * a) - (a * b) + (b * b)) / (n * n * n))
            + (6.0 * delta2 * (((a * a) * m2B) + ((b * b) * _m2)) / (n * n))
            + (4.0 * delta * ((a * m3B) - (b * _m3)) / n);
        double m3 = _m3 + m3B
            + (delta3 * a * b * (a - b) / (n * n))
            + (3.0 * delta * ((a * m2B) - (b * _m2)) / n);
        double m2 = _m2 + m2B + (delta2 * a * b / n);

        _mean += delta * b / n;
        _m2 = m2;
        _m3 = m3;
        _m4 = m4;
        _n = nA + nB;
    }
}
