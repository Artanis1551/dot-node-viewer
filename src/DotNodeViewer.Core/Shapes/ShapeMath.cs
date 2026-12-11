using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Core.Shapes;

/// <summary>
/// Describes how a convolution or pooling window is padded when computing output lengths.
/// </summary>
internal enum SpatialPadding
{
    /// <summary>No implicit padding; windows must fit inside the input.</summary>
    Valid,

    /// <summary>Zero padding so that the output length is <c>ceil(input / stride)</c>.</summary>
    Same,
}

/// <summary>
/// Format-independent tensor shape arithmetic shared by readers that must infer activation shapes the file does not store.
/// </summary>
/// <remarks>
/// An unknown shape is represented as <see langword="null"/> (matching <see cref="TensorDescriptor.Shape"/>), never as the
/// rank-0 <see cref="TensorShape.Scalar"/>. Dimensions that are not <see cref="TensorDimension.Fixed"/> propagate as
/// <see cref="TensorDimension.Dynamic"/> whenever an operation needs their value. Every method is pure.
/// </remarks>
internal static class ShapeMath
{
    /// <summary>
    /// Gets a shared unnamed dynamic dimension.
    /// </summary>
    public static TensorDimension Unknown => TensorDimension.Dynamic.Instance;

    /// <summary>
    /// Creates a fixed dimension.
    /// </summary>
    /// <param name="value">The non-negative size.</param>
    /// <returns>A fixed dimension.</returns>
    public static TensorDimension Fixed(long value) => new TensorDimension.Fixed(value);

    /// <summary>
    /// Tries to read the size of a fixed dimension.
    /// </summary>
    /// <param name="dimension">The dimension to inspect.</param>
    /// <param name="value">The size when <paramref name="dimension"/> is fixed.</param>
    /// <returns><see langword="true"/> if <paramref name="dimension"/> is fixed and non-negative.</returns>
    public static bool TryGetFixed(TensorDimension dimension, out long value)
    {
        if (dimension is TensorDimension.Fixed fixedDim && fixedDim.Value >= 0)
        {
            value = fixedDim.Value;
            return true;
        }

        value = 0;
        return false;
    }

    /// <summary>
    /// Resolves a possibly negative axis against <paramref name="rank"/> (Python-style, so <c>-1</c> is the last axis).
    /// </summary>
    /// <param name="axis">The axis to normalize.</param>
    /// <param name="rank">The tensor rank.</param>
    /// <returns>The zero-based axis, or <see langword="null"/> if it is out of range.</returns>
    public static int? NormalizeAxis(int axis, int rank)
    {
        int resolved = axis < 0 ? axis + rank : axis;
        return resolved >= 0 && resolved < rank ? resolved : null;
    }

    /// <summary>
    /// Computes the output length of a convolution along one spatial axis.
    /// </summary>
    /// <param name="input">The input length.</param>
    /// <param name="kernel">The kernel size.</param>
    /// <param name="stride">The stride.</param>
    /// <param name="dilation">The dilation rate.</param>
    /// <param name="padding">The padding mode.</param>
    /// <returns>The output length, or <see cref="Unknown"/> when <paramref name="input"/> is not fixed or the window cannot fit.</returns>
    public static TensorDimension ConvOutputLength(
        TensorDimension input,
        long kernel,
        long stride,
        long dilation,
        SpatialPadding padding)
    {
        if (!TryGetFixed(input, out long length) || kernel < 1 || stride < 1 || dilation < 1)
        {
            return Unknown;
        }

        if (padding == SpatialPadding.Same)
        {
            return Fixed((length + stride - 1) / stride);
        }

        long effectiveKernel = kernel + ((kernel - 1) * (dilation - 1));
        long span = length - effectiveKernel;
        return span < 0 ? Unknown : Fixed((span / stride) + 1);
    }

    /// <summary>
    /// Computes the output length of a pooling window along one spatial axis.
    /// </summary>
    /// <param name="input">The input length.</param>
    /// <param name="window">The pooling window size.</param>
    /// <param name="stride">The stride.</param>
    /// <param name="padding">The padding mode.</param>
    /// <returns>The output length, or <see cref="Unknown"/> when it cannot be determined.</returns>
    public static TensorDimension PoolOutputLength(TensorDimension input, long window, long stride, SpatialPadding padding) =>
        ConvOutputLength(input, window, stride, dilation: 1, padding);

    /// <summary>
    /// Computes the output length of a transposed convolution along one spatial axis.
    /// </summary>
    /// <param name="input">The input length.</param>
    /// <param name="kernel">The kernel size.</param>
    /// <param name="stride">The stride.</param>
    /// <param name="dilation">The dilation rate.</param>
    /// <param name="padding">The padding mode.</param>
    /// <param name="outputPadding">The explicit output padding, or <see langword="null"/> for the default.</param>
    /// <returns>The output length, or <see cref="Unknown"/> when <paramref name="input"/> is not fixed.</returns>
    public static TensorDimension TransposedConvOutputLength(
        TensorDimension input,
        long kernel,
        long stride,
        long dilation,
        SpatialPadding padding,
        long? outputPadding)
    {
        if (!TryGetFixed(input, out long length) || kernel < 1 || stride < 1 || dilation < 1)
        {
            return Unknown;
        }

        long effectiveKernel = kernel + ((kernel - 1) * (dilation - 1));
        if (outputPadding is null)
        {
            return padding == SpatialPadding.Same
                ? Fixed(length * stride)
                : Fixed((length * stride) + Math.Max(effectiveKernel - stride, 0));
        }

        long pad = padding == SpatialPadding.Same ? effectiveKernel / 2 : 0;
        long result = ((length - 1) * stride) + effectiveKernel - (2 * pad) + outputPadding.Value;
        return result >= 0 ? Fixed(result) : Unknown;
    }

    /// <summary>
    /// Multiplies two dimensions.
    /// </summary>
    /// <param name="left">The first factor.</param>
    /// <param name="right">The second factor.</param>
    /// <returns>The product, or <see cref="Unknown"/> if either factor is not fixed or the product overflows.</returns>
    public static TensorDimension Multiply(TensorDimension left, TensorDimension right)
    {
        if (!TryGetFixed(left, out long a) || !TryGetFixed(right, out long b))
        {
            return Unknown;
        }

        try
        {
            return Fixed(checked(a * b));
        }
        catch (OverflowException)
        {
            return Unknown;
        }
    }

    /// <summary>
    /// Adds two dimensions.
    /// </summary>
    /// <param name="left">The first addend.</param>
    /// <param name="right">The second addend.</param>
    /// <returns>The sum, or <see cref="Unknown"/> if either addend is not fixed.</returns>
    public static TensorDimension Add(TensorDimension left, TensorDimension right) =>
        TryGetFixed(left, out long a) && TryGetFixed(right, out long b) ? Fixed(a + b) : Unknown;

    /// <summary>
    /// Multiplies the dimensions of <paramref name="shape"/> from <paramref name="start"/> to the end.
    /// </summary>
    /// <param name="shape">The shape to reduce.</param>
    /// <param name="start">The first axis included in the product.</param>
    /// <returns>The product (<c>1</c> for an empty range), or <see cref="Unknown"/> if any factor is not fixed.</returns>
    public static TensorDimension Product(TensorShape shape, int start = 0)
    {
        ArgumentNullException.ThrowIfNull(shape);

        TensorDimension product = Fixed(1);
        for (int i = Math.Max(0, start); i < shape.Dimensions.Count; i++)
        {
            product = Multiply(product, shape.Dimensions[i]);
        }

        return product;
    }

    /// <summary>
    /// Applies NumPy-style broadcasting to two shapes.
    /// </summary>
    /// <param name="left">The first shape, or <see langword="null"/> if unknown.</param>
    /// <param name="right">The second shape, or <see langword="null"/> if unknown.</param>
    /// <returns>The broadcast shape, or <see langword="null"/> if either shape is unknown or the shapes are incompatible.</returns>
    public static TensorShape? Broadcast(TensorShape? left, TensorShape? right)
    {
        if (left is null || right is null)
        {
            return null;
        }

        int rank = Math.Max(left.Rank, right.Rank);
        TensorDimension[] result = new TensorDimension[rank];
        for (int i = 0; i < rank; i++)
        {
            TensorDimension? merged = BroadcastDimension(DimensionFromEnd(left, i), DimensionFromEnd(right, i));
            if (merged is null)
            {
                return null;
            }

            result[rank - 1 - i] = merged;
        }

        return new TensorShape(result);
    }

    /// <summary>
    /// Concatenates shapes along <paramref name="axis"/>.
    /// </summary>
    /// <param name="shapes">The input shapes; all must be known and of equal rank.</param>
    /// <param name="axis">The axis (negative values count from the end).</param>
    /// <returns>The concatenated shape, or <see langword="null"/> if any input is unknown, ranks differ, or the axis is invalid.</returns>
    public static TensorShape? Concatenate(IReadOnlyList<TensorShape?> shapes, int axis)
    {
        ArgumentNullException.ThrowIfNull(shapes);
        if (shapes.Count == 0 || shapes[0] is not TensorShape first || NormalizeAxis(axis, first.Rank) is not int resolved)
        {
            return null;
        }

        TensorDimension[] result = [.. first.Dimensions];
        TensorDimension total = result[resolved];
        for (int i = 1; i < shapes.Count; i++)
        {
            if (shapes[i] is not TensorShape shape || shape.Rank != first.Rank)
            {
                return null;
            }

            total = Add(total, shape.Dimensions[resolved]);
        }

        result[resolved] = total;
        return new TensorShape(result);
    }

    /// <summary>
    /// Reshapes <paramref name="input"/> to <paramref name="target"/>, resolving a single <c>-1</c> entry from the element count.
    /// </summary>
    /// <param name="input">The input shape, or <see langword="null"/> if unknown.</param>
    /// <param name="target">The requested dimensions; <c>-1</c> marks the inferred one.</param>
    /// <returns>The reshaped shape. A <c>-1</c> that cannot be resolved becomes <see cref="Unknown"/>.</returns>
    public static TensorShape Reshape(TensorShape? input, IReadOnlyList<long> target)
    {
        ArgumentNullException.ThrowIfNull(target);

        TensorDimension[] result = new TensorDimension[target.Count];
        int inferredIndex = -1;
        int inferredCount = 0;
        long knownProduct = 1;
        for (int i = 0; i < target.Count; i++)
        {
            if (target[i] < 0)
            {
                inferredIndex = i;
                inferredCount++;
                result[i] = Unknown;
                continue;
            }

            result[i] = Fixed(target[i]);
            knownProduct *= target[i];
        }

        if (inferredCount == 1 && knownProduct > 0 && input is not null &&
            TryGetFixed(Product(input), out long total) && total % knownProduct == 0)
        {
            result[inferredIndex] = Fixed(total / knownProduct);
        }

        return new TensorShape(result);
    }

    /// <summary>
    /// Replaces the dimension at <paramref name="axis"/> with <paramref name="value"/>.
    /// </summary>
    /// <param name="shape">The source shape.</param>
    /// <param name="axis">The axis to replace (negative values count from the end).</param>
    /// <param name="value">The new dimension.</param>
    /// <returns>The new shape, or <see langword="null"/> if <paramref name="shape"/> is unknown or the axis is invalid.</returns>
    public static TensorShape? WithDimension(TensorShape? shape, int axis, TensorDimension value)
    {
        if (shape is null || NormalizeAxis(axis, shape.Rank) is not int resolved)
        {
            return null;
        }

        TensorDimension[] dims = [.. shape.Dimensions];
        dims[resolved] = value;
        return new TensorShape(dims);
    }

    /// <summary>
    /// Removes the dimension at <paramref name="axis"/>.
    /// </summary>
    /// <param name="shape">The source shape.</param>
    /// <param name="axis">The axis to remove (negative values count from the end).</param>
    /// <returns>The reduced shape, or <see langword="null"/> if <paramref name="shape"/> is unknown or the axis is invalid.</returns>
    public static TensorShape? WithoutDimension(TensorShape? shape, int axis)
    {
        if (shape is null || NormalizeAxis(axis, shape.Rank) is not int resolved)
        {
            return null;
        }

        List<TensorDimension> dims = [.. shape.Dimensions];
        dims.RemoveAt(resolved);
        return new TensorShape(dims);
    }

    private static TensorDimension? DimensionFromEnd(TensorShape shape, int indexFromEnd) =>
        indexFromEnd < shape.Rank ? shape.Dimensions[shape.Rank - 1 - indexFromEnd] : null;

    private static TensorDimension? BroadcastDimension(TensorDimension? a, TensorDimension? b)
    {
        if (a is null)
        {
            return b;
        }

        if (b is null)
        {
            return a;
        }

        bool aFixed = TryGetFixed(a, out long av);
        bool bFixed = TryGetFixed(b, out long bv);
        if (aFixed && bFixed)
        {
            return av == bv || bv == 1 ? a : av == 1 ? b : null;
        }

        if (aFixed)
        {
            return av == 1 ? b : a;
        }

        if (bFixed)
        {
            return bv == 1 ? a : b;
        }

        return a.Equals(b) ? a : Unknown;
    }
}
