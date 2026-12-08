using System.Globalization;

namespace DotNodeViewer.Core.Ir;

/// <summary>
/// Provides culture-invariant formatting helpers for Unified Graph IR attributes, tensors, shapes, and quantization metadata.
/// </summary>
public static class IrFormatting
{
    /// <summary>
    /// Gets the canonical type label for an <see cref="AttributeValue"/> discriminated-union case.
    /// </summary>
    /// <param name="value">The attribute value to classify.</param>
    /// <returns>A concise display type name (for example, <c>"Int64"</c>, <c>"Int64[]"</c>, or <c>"Graph"</c>).</returns>
    public static string GetAttributeTypeName(AttributeValue value)
    {
        ArgumentNullException.ThrowIfNull(value);

        return value switch
        {
            AttributeValue.Int64 => "Int64",
            AttributeValue.Float64 => "Float64",
            AttributeValue.Bool => "Bool",
            AttributeValue.String => "String",
            AttributeValue.Int64List => "Int64[]",
            AttributeValue.Float64List => "Float64[]",
            AttributeValue.StringList => "String[]",
            AttributeValue.DataTypeValue => "DataType",
            AttributeValue.ShapeValue => "TensorShape",
            AttributeValue.Tensor => "Tensor",
            AttributeValue.Graph => "Graph",
            AttributeValue.GraphList => "Graph[]",
            AttributeValue.Bytes => "Bytes",
            _ => "Attribute",
        };
    }

    /// <summary>
    /// Formats an <see cref="AttributeValue"/> into a culture-invariant human-readable summary string.
    /// </summary>
    /// <param name="value">The attribute value to format.</param>
    /// <returns>A formatted string representation of <paramref name="value"/>.</returns>
    public static string FormatAttributeValue(AttributeValue value)
    {
        ArgumentNullException.ThrowIfNull(value);

        return value switch
        {
            AttributeValue.Int64 v => v.Value.ToString(CultureInfo.InvariantCulture),
            AttributeValue.Float64 v => v.Value.ToString("G6", CultureInfo.InvariantCulture),
            AttributeValue.Bool v => v.Value ? "true" : "false",
            AttributeValue.String v => $"\"{v.Value}\"",
            AttributeValue.Int64List v => $"[{string.Join(", ", v.Values.Select(x => x.ToString(CultureInfo.InvariantCulture)))}]",
            AttributeValue.Float64List v => $"[{string.Join(", ", v.Values.Select(x => x.ToString("G4", CultureInfo.InvariantCulture)))}]",
            AttributeValue.StringList v => $"[{string.Join(", ", v.Values.Select(s => $"\"{s}\""))}]",
            AttributeValue.DataTypeValue v => FormatDataType(v.Value),
            AttributeValue.ShapeValue v => FormatShape(v.Value),
            AttributeValue.Tensor v => $"Tensor<{FormatDataType(v.Value.Descriptor.DataType)}>{FormatShape(v.Value.Descriptor.Shape)}",
            AttributeValue.Graph v => $"Graph '{v.Value.Name}'",
            AttributeValue.GraphList v => string.Create(CultureInfo.InvariantCulture, $"Graphs ({v.Values.Count})"),
            AttributeValue.Bytes v => string.Create(CultureInfo.InvariantCulture, $"Bytes ({v.Slice.ByteLength} bytes)"),
            _ => value.ToString() ?? string.Empty,
        };
    }

    /// <summary>
    /// Formats a <see cref="DataType"/> value using its canonical IR name.
    /// </summary>
    /// <param name="dataType">The element data type.</param>
    /// <returns>The canonical data type name.</returns>
    public static string FormatDataType(DataType dataType) => dataType.ToString();

    /// <summary>
    /// Formats a <see cref="TensorShape"/> using its canonical bracket notation, or <c>"[]"</c> when <see langword="null"/>.
    /// </summary>
    /// <param name="shape">The tensor shape to format.</param>
    /// <returns>The formatted shape string (for example, <c>"[1, 3, 224, 224]"</c> or <c>"[]"</c>).</returns>
    public static string FormatShape(TensorShape? shape) => shape?.ToDisplayString() ?? "[]";

    /// <summary>
    /// Formats a <see cref="TensorDescriptor"/> as type and shape (and optionally quantization details).
    /// </summary>
    /// <param name="descriptor">The tensor descriptor to format.</param>
    /// <param name="includeQuantization">Whether to append quantization parameters when present.</param>
    /// <returns>A formatted tensor descriptor summary (for example, <c>"Float32[1, 3, 224, 224]"</c>).</returns>
    public static string FormatTensorDescriptor(TensorDescriptor descriptor, bool includeQuantization = false)
    {
        ArgumentNullException.ThrowIfNull(descriptor);

        string core = $"{FormatDataType(descriptor.DataType)}{FormatShape(descriptor.Shape)}";
        if (!includeQuantization || descriptor.Quantization is null)
        {
            return core;
        }

        string quant = FormatQuantization(descriptor.Quantization);
        return string.IsNullOrEmpty(quant) ? core : $"{core} ({quant})";
    }

    /// <summary>
    /// Formats a <see cref="QuantizationInfo"/> instance into a culture-invariant summary string.
    /// </summary>
    /// <param name="quantization">The quantization metadata, or <see langword="null"/>.</param>
    /// <returns>A human-readable quantization description, or <see cref="string.Empty"/> when <paramref name="quantization"/> is <see langword="null"/>.</returns>
    public static string FormatQuantization(QuantizationInfo? quantization)
    {
        switch (quantization)
        {
            case null:
                return string.Empty;

            case AffineQuantization affine:
                if (affine.Scale.Count == 0)
                {
                    return "Affine Quantization";
                }

                if (affine.Scale.Count == 1 && affine.QuantizedDimension is null)
                {
                    float scale = affine.Scale[0];
                    long zp = affine.ZeroPoint.Count > 0 ? affine.ZeroPoint[0] : 0;
                    return string.Create(CultureInfo.InvariantCulture, $"Scale: {scale:G6}, Zero-Point: {zp}");
                }

                float minScale = affine.Scale[0];
                float maxScale = affine.Scale[0];
                for (int i = 1; i < affine.Scale.Count; i++)
                {
                    float s = affine.Scale[i];
                    if (s < minScale)
                    {
                        minScale = s;
                    }

                    if (s > maxScale)
                    {
                        maxScale = s;
                    }
                }

                return affine.QuantizedDimension is int axis
                    ? string.Create(
                        CultureInfo.InvariantCulture,
                        $"Per-channel (axis {axis}, {affine.Scale.Count} ch, Scale: [{minScale:G4}..{maxScale:G4}])")
                    : string.Create(
                        CultureInfo.InvariantCulture,
                        $"Per-channel ({affine.Scale.Count} ch, Scale: [{minScale:G4}..{maxScale:G4}])");

            case BlockQuantization block:
                return string.Create(
                    CultureInfo.InvariantCulture,
                    $"{block.Scheme} (Block Size: {block.BlockSize}, {block.Bits}-bit)");

            default:
                return quantization.ToString() ?? string.Empty;
        }
    }
}
