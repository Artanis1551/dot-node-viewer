using DotNodeViewer.Core.Ir;
using DotNodeViewer.Core.Shapes;

namespace DotNodeViewer.Core.Tests;

/// <summary>
/// Unit tests for the shared <see cref="ShapeMath"/> shape arithmetic (spatial output lengths, broadcasting,
/// concatenation, reshape inference, and unknown-dimension propagation).
/// </summary>
public sealed class ShapeMathTests
{
    private static TensorShape Shape(params long[] dims) =>
        new([.. dims.Select(d => d < 0 ? ShapeMath.Unknown : ShapeMath.Fixed(d))]);

    private static SpatialPadding ToPadding(bool same) => same ? SpatialPadding.Same : SpatialPadding.Valid;

    private static string Text(TensorShape? shape) => shape?.ToDisplayString() ?? "unknown";

    [Test]
    [Arguments(32L, 3L, 1L, 1L, true, "32")]
    [Arguments(32L, 3L, 2L, 1L, true, "16")]
    [Arguments(33L, 3L, 2L, 1L, true, "17")]
    [Arguments(32L, 3L, 1L, 1L, false, "30")]
    [Arguments(32L, 3L, 2L, 1L, false, "15")]
    [Arguments(13L, 3L, 1L, 2L, false, "9")]
    [Arguments(2L, 3L, 1L, 1L, false, "?")]
    public async Task ConvOutputLength_MatchesWindowArithmetic(long input, long kernel, long stride, long dilation, bool same, string expected)
    {
        TensorDimension result = ShapeMath.ConvOutputLength(ShapeMath.Fixed(input), kernel, stride, dilation, ToPadding(same));

        await Assert.That(result.ToDisplayString()).IsEqualTo(expected);
    }

    [Test]
    public async Task ConvOutputLength_DynamicInput_StaysUnknown()
    {
        await Assert.That(ShapeMath.ConvOutputLength(ShapeMath.Unknown, 3, 1, 1, SpatialPadding.Same).ToDisplayString()).IsEqualTo("?");
    }

    [Test]
    [Arguments(10L, 3L, 2L, true, null, "20")]
    [Arguments(10L, 3L, 2L, false, null, "21")]
    [Arguments(10L, 3L, 1L, false, null, "12")]
    [Arguments(10L, 3L, 2L, false, 1L, "22")]
    public async Task TransposedConvOutputLength_MatchesKerasFormula(long input, long kernel, long stride, bool same, long? outputPadding, string expected)
    {
        TensorDimension result = ShapeMath.TransposedConvOutputLength(ShapeMath.Fixed(input), kernel, stride, 1, ToPadding(same), outputPadding);

        await Assert.That(result.ToDisplayString()).IsEqualTo(expected);
    }

    [Test]
    public async Task Broadcast_AppliesNumpyRulesAndRejectsMismatches()
    {
        await Assert.That(Text(ShapeMath.Broadcast(Shape(-1, 8), Shape(-1, 8)))).IsEqualTo("[?, 8]");
        await Assert.That(Text(ShapeMath.Broadcast(Shape(4, 1, 8), Shape(3, 1)))).IsEqualTo("[4, 3, 8]");
        await Assert.That(Text(ShapeMath.Broadcast(Shape(-1, 8), Shape(8)))).IsEqualTo("[?, 8]");
        await Assert.That(Text(ShapeMath.Broadcast(Shape(-1, 1), Shape(-1, 5)))).IsEqualTo("[?, 5]");
        await Assert.That(Text(ShapeMath.Broadcast(Shape(2, 3), Shape(2, 4)))).IsEqualTo("unknown");
        await Assert.That(Text(ShapeMath.Broadcast(Shape(2, 3), null))).IsEqualTo("unknown");
    }

    [Test]
    public async Task Concatenate_SumsAxisAndRequiresKnownEqualRank()
    {
        await Assert.That(Text(ShapeMath.Concatenate([Shape(-1, 4, 4, 5), Shape(-1, 4, 4, 5)], -1))).IsEqualTo("[?, 4, 4, 10]");
        await Assert.That(Text(ShapeMath.Concatenate([Shape(-1, 3), Shape(-1, 4)], 1))).IsEqualTo("[?, 7]");
        await Assert.That(Text(ShapeMath.Concatenate([Shape(-1, 3), Shape(-1, -1)], 1))).IsEqualTo("[?, ?]");
        await Assert.That(Text(ShapeMath.Concatenate([Shape(-1, 3), null], 1))).IsEqualTo("unknown");
        await Assert.That(Text(ShapeMath.Concatenate([Shape(-1, 3), Shape(-1, 3, 1)], 1))).IsEqualTo("unknown");
        await Assert.That(Text(ShapeMath.Concatenate([Shape(-1, 3)], 5))).IsEqualTo("unknown");
    }

    [Test]
    public async Task Reshape_ResolvesSingleInferredDimensionFromElementCount()
    {
        await Assert.That(Text(ShapeMath.Reshape(Shape(4, 6), [-1, 3]))).IsEqualTo("[8, 3]");
        await Assert.That(Text(ShapeMath.Reshape(Shape(4, 6), [24]))).IsEqualTo("[24]");
        await Assert.That(Text(ShapeMath.Reshape(Shape(4, -1), [-1, 3]))).IsEqualTo("[?, 3]");
        await Assert.That(Text(ShapeMath.Reshape(null, [-1, 3]))).IsEqualTo("[?, 3]");
        await Assert.That(Text(ShapeMath.Reshape(Shape(5), [-1, 3]))).IsEqualTo("[?, 3]");
    }

    [Test]
    public async Task ProductAndAxisHelpers_HandleDynamicDimensionsAndNegativeAxes()
    {
        await Assert.That(ShapeMath.Product(Shape(-1, 4, 5), 1).ToDisplayString()).IsEqualTo("20");
        await Assert.That(ShapeMath.Product(Shape(-1, -1, 5), 1).ToDisplayString()).IsEqualTo("?");
        await Assert.That(ShapeMath.Product(Shape(7), 1).ToDisplayString()).IsEqualTo("1");
        await Assert.That(ShapeMath.NormalizeAxis(-1, 4)).IsEqualTo(3);
        await Assert.That(ShapeMath.NormalizeAxis(4, 4)).IsNull();
        await Assert.That(Text(ShapeMath.WithDimension(Shape(-1, 8), -1, ShapeMath.Fixed(3)))).IsEqualTo("[?, 3]");
        await Assert.That(Text(ShapeMath.WithoutDimension(Shape(-1, 8, 2), 1))).IsEqualTo("[?, 2]");
        await Assert.That(Text(ShapeMath.WithDimension(null, 0, ShapeMath.Fixed(1)))).IsEqualTo("unknown");
    }
}
