using System.Globalization;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Core.Tests;

/// <summary>
/// Unit tests for <see cref="IrFormatting"/> verifying all <see cref="AttributeValue"/> and
/// <see cref="QuantizationInfo"/> union cases as well as culture invariance.
/// </summary>
public sealed class IrFormattingTests
{
    [Test]
    public async Task AttributeHelpers_AllUnionCases_ReturnExpectedTypeNamesAndFormattedValues()
    {
        TensorShape shape = new([new TensorDimension.Fixed(1), new TensorDimension.Symbolic("batch"), TensorDimension.Dynamic.Instance]);
        TensorEdge tensorEdge = new("w", new TensorDescriptor(DataType.Float16, shape), TensorKind.Initializer);
        Subgraph child = new("then_branch", [], [], [], []);
        Subgraph secondChild = new("else_branch", [], [], [], []);
        TensorDataSlice slice = new(0, 128, DataType.UInt8);

        (AttributeValue Value, string ExpectedType, string ExpectedFormatted)[] cases =
        [
            (new AttributeValue.Int64(42), "Int64", "42"),
            (new AttributeValue.Float64(1.25), "Float64", "1.25"),
            (new AttributeValue.Bool(true), "Bool", "true"),
            (new AttributeValue.Bool(false), "Bool", "false"),
            (new AttributeValue.String("relu"), "String", "\"relu\""),
            (new AttributeValue.Int64List([1, 2, 3]), "Int64[]", "[1, 2, 3]"),
            (new AttributeValue.Float64List([0.5, 1.5]), "Float64[]", "[0.5, 1.5]"),
            (new AttributeValue.StringList(["a", "b"]), "String[]", "[\"a\", \"b\"]"),
            (new AttributeValue.DataTypeValue(DataType.BFloat16), "DataType", "BFloat16"),
            (new AttributeValue.ShapeValue(shape), "TensorShape", "[1, batch, ?]"),
            (new AttributeValue.Tensor(tensorEdge), "Tensor", "Tensor<Float16>[1, batch, ?]"),
            (new AttributeValue.Graph(child), "Graph", "Graph 'then_branch'"),
            (new AttributeValue.GraphList([child, secondChild]), "Graph[]", "Graphs (2)"),
            (new AttributeValue.Bytes(slice), "Bytes", "Bytes (128 bytes)"),
        ];

        CultureInfo previous = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("fr-FR");

            foreach ((AttributeValue value, string expectedType, string expectedFormatted) in cases)
            {
                await Assert.That(IrFormatting.GetAttributeTypeName(value)).IsEqualTo(expectedType);
                await Assert.That(IrFormatting.FormatAttributeValue(value)).IsEqualTo(expectedFormatted);
            }
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    [Test]
    public async Task QuantizationAndDescriptorFormatting_HandlesAllVariantsInvariant()
    {
        CultureInfo previous = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("fr-FR");

            await Assert.That(IrFormatting.FormatQuantization(null)).IsEqualTo(string.Empty);
            await Assert.That(IrFormatting.FormatQuantization(new AffineQuantization([], []))).IsEqualTo("Affine Quantization");
            await Assert.That(IrFormatting.FormatQuantization(new AffineQuantization([0.25f], [128])))
                .IsEqualTo("Scale: 0.25, Zero-Point: 128");
            await Assert.That(IrFormatting.FormatQuantization(new AffineQuantization([0.1f, 0.5f], [0, 1], QuantizedDimension: 0)))
                .IsEqualTo("Per-channel (axis 0, 2 ch, Scale: [0.1..0.5])");
            await Assert.That(IrFormatting.FormatQuantization(new AffineQuantization([0.2f, 0.4f], [0, 0])))
                .IsEqualTo("Per-channel (2 ch, Scale: [0.2..0.4])");
            await Assert.That(IrFormatting.FormatQuantization(new BlockQuantization("Q4_0", BlockSize: 32, Bits: 4)))
                .IsEqualTo("Q4_0 (Block Size: 32, 4-bit)");

            await Assert.That(IrFormatting.FormatShape(null)).IsEqualTo("[]");
            await Assert.That(IrFormatting.FormatDataType(DataType.Float32)).IsEqualTo("Float32");

            TensorDescriptor desc = new(
                DataType.Int8,
                new TensorShape([new TensorDimension.Fixed(4), new TensorDimension.Fixed(8)]),
                Quantization: new AffineQuantization([0.5f], [0]));

            await Assert.That(IrFormatting.FormatTensorDescriptor(desc)).IsEqualTo("Int8[4, 8]");
            await Assert.That(IrFormatting.FormatTensorDescriptor(desc, includeQuantization: true))
                .IsEqualTo("Int8[4, 8] (Scale: 0.5, Zero-Point: 0)");
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }
}
