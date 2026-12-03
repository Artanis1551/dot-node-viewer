namespace DotNodeViewer.Analysis.Weights;

/// <summary>
/// A fixed-memory, mergeable quantile sketch based on IEEE-754 binary64 bit patterns: every (sign, exponent, top-6-mantissa-bits)
/// triple is one bucket, so the relative error of a reported value is at most <see cref="MaxRelativeError"/> (2<sup>-7</sup>).
/// </summary>
/// <remarks>
/// Updates are branch-light integer bit operations (no logarithms), and memory is proportional to the number of distinct
/// binary exponents touched (about 0.5 KiB each). Only finite values may be added.
/// </remarks>
internal sealed class PercentileSketch
{
    /// <summary>The guaranteed maximum relative error of a reported value.</summary>
    public const double MaxRelativeError = 1.0 / 128.0;

    private const int SubBucketBits = 6;
    private const int SubBuckets = 1 << SubBucketBits;
    private const int ExponentCount = 2048;

    private readonly long[]?[] _negative = new long[]?[ExponentCount];
    private readonly long[]?[] _positive = new long[]?[ExponentCount];
    private long _zeroCount;

    /// <summary>Gets the number of values added.</summary>
    public long Count { get; private set; }

    /// <summary>Adds one finite value.</summary>
    public void Add(double value)
    {
        Count++;
        ulong bits = BitConverter.DoubleToUInt64Bits(value);
        int exponent = (int)((bits >> 52) & 0x7FF);
        if (exponent == 0 && (bits & 0x000F_FFFF_FFFF_FFFFUL) == 0)
        {
            _zeroCount++;
            return;
        }

        int sub = (int)((bits >> (52 - SubBucketBits)) & (SubBuckets - 1));
        long[]?[] store = (bits >> 63) != 0 ? _negative : _positive;
        long[] buckets = store[exponent] ??= new long[SubBuckets];
        buckets[sub]++;
    }

    /// <summary>
    /// Gets the bucket count per unbiased exponent for the non-zero magnitudes, clamped into [<paramref name="minExponent"/>, <paramref name="minExponent"/> + <paramref name="binCount"/> - 1].
    /// </summary>
    public long[] GetMagnitudeHistogram(int minExponent, int binCount)
    {
        long[] result = new long[binCount];
        for (int e = 0; e < ExponentCount; e++)
        {
            long total = SumBuckets(_negative[e]) + SumBuckets(_positive[e]);
            if (total == 0)
            {
                continue;
            }

            int unbiased = e == 0 ? -1022 : e - 1023;
            int bin = Math.Clamp(unbiased - minExponent, 0, binCount - 1);
            result[bin] += total;
        }

        return result;
    }

    /// <summary>
    /// Returns the value at the rank <c>floor((n - 1) * percentile / 100)</c> of the ascending order, approximated to <see cref="MaxRelativeError"/>.
    /// </summary>
    /// <param name="percentile">The percentile in the range 0 to 100.</param>
    /// <param name="minimum">The exact minimum, used to clamp the result.</param>
    /// <param name="maximum">The exact maximum, used to clamp the result.</param>
    public double GetPercentile(double percentile, double minimum, double maximum)
    {
        if (Count == 0)
        {
            return double.NaN;
        }

        double fraction = percentile / 100.0;
        long rank = (long)Math.Floor((Count - 1) * fraction);
        rank = Math.Clamp(rank, 0, Count - 1);

        long seen = 0;

        // Negative values in ascending order: largest magnitude first.
        for (int e = ExponentCount - 1; e >= 0; e--)
        {
            long[]? buckets = _negative[e];
            if (buckets is null)
            {
                continue;
            }

            for (int s = SubBuckets - 1; s >= 0; s--)
            {
                seen += buckets[s];
                if (seen > rank)
                {
                    return Math.Clamp(-BucketMidpoint(e, s), minimum, maximum);
                }
            }
        }

        seen += _zeroCount;
        if (seen > rank)
        {
            return Math.Clamp(0.0, minimum, maximum);
        }

        for (int e = 0; e < ExponentCount; e++)
        {
            long[]? buckets = _positive[e];
            if (buckets is null)
            {
                continue;
            }

            for (int s = 0; s < SubBuckets; s++)
            {
                seen += buckets[s];
                if (seen > rank)
                {
                    return Math.Clamp(BucketMidpoint(e, s), minimum, maximum);
                }
            }
        }

        return maximum;
    }

    private static long SumBuckets(long[]? buckets)
    {
        if (buckets is null)
        {
            return 0;
        }

        long total = 0;
        for (int i = 0; i < buckets.Length; i++)
        {
            total += buckets[i];
        }

        return total;
    }

    private static double BucketMidpoint(int biasedExponent, int subBucket)
    {
        double fraction = (subBucket + 0.5) / SubBuckets;
        return biasedExponent == 0
            ? fraction * Math.ScaleB(1.0, -1022)
            : (1.0 + fraction) * Math.ScaleB(1.0, biasedExponent - 1023);
    }
}
