using System.Buffers.Binary;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Core.Abstractions;

/// <summary>
/// Specifies the numeric element interpretation used by <see cref="TensorElementDecoder"/> to decode raw tensor payload bytes into <see cref="double"/> values.
/// </summary>
[SuppressMessage("Naming", "CA1720:Identifier contains type name", Justification = "TensorElementKind enum members intentionally represent numeric tensor element types.")]
public enum TensorElementKind
{
    /// <summary>An 8-bit boolean element decoded as <c>0.0</c> or <c>1.0</c>.</summary>
    Bool,

    /// <summary>A signed 4-bit two's-complement integer packed two elements per byte (low nibble first).</summary>
    Int4,

    /// <summary>An unsigned 4-bit integer packed two elements per byte (low nibble first).</summary>
    UInt4,

    /// <summary>A signed 8-bit integer.</summary>
    Int8,

    /// <summary>An unsigned 8-bit integer.</summary>
    UInt8,

    /// <summary>A little-endian signed 16-bit integer.</summary>
    Int16,

    /// <summary>A little-endian unsigned 16-bit integer.</summary>
    UInt16,

    /// <summary>A little-endian signed 32-bit integer.</summary>
    Int32,

    /// <summary>A little-endian unsigned 32-bit integer.</summary>
    UInt32,

    /// <summary>A little-endian signed 64-bit integer.</summary>
    Int64,

    /// <summary>A little-endian unsigned 64-bit integer.</summary>
    UInt64,

    /// <summary>An OCP FP8 E4M3FN floating-point value (bias 7, no infinities, <c>0x7F</c>/<c>0xFF</c> are NaN).</summary>
    Float8E4M3,

    /// <summary>An OCP FP8 E5M2 floating-point value (bias 15, IEEE-like infinities and NaNs).</summary>
    Float8E5M2,

    /// <summary>A little-endian IEEE 754 binary16 half-precision floating-point value.</summary>
    Float16,

    /// <summary>A little-endian brain floating-point (<c>bfloat16</c>) value.</summary>
    BFloat16,

    /// <summary>A little-endian IEEE 754 single-precision floating-point value.</summary>
    Float32,

    /// <summary>A little-endian IEEE 754 double-precision floating-point value.</summary>
    Float64,
}

/// <summary>
/// Holds a partially decoded Protobuf base-128 varint between consecutive chunk calls to <see cref="TensorElementDecoder.DecodeVarint"/>.
/// </summary>
/// <param name="Accumulator">The accumulated payload bits decoded so far.</param>
/// <param name="Shift">The bit shift to apply to the next 7-bit group.</param>
public readonly record struct VarintDecodeState(ulong Accumulator, int Shift);

/// <summary>
/// Zero-allocation span decoders and affine dequantization helpers for raw and varint-packed tensor payloads.
/// </summary>
/// <remarks>
/// <c>Int4</c>/<c>UInt4</c> pack two elements per byte with the low nibble first; <c>Float8E4M3</c> follows OCP
/// <c>E4M3FN</c> (bias 7, no infinities, <c>0x7F</c>/<c>0xFF</c> are NaN); <c>Float8E5M2</c> follows IEEE-like E5M2
/// (bias 15, infinities and NaNs). Quantized integer types decode to their stored integer values before optional affine
/// dequantization via <see cref="ApplyAffineDequantization"/>.
/// </remarks>
public static class TensorElementDecoder
{
    private static readonly double[] E4M3Table = BuildFp8Table(exponentBits: 4, mantissaBits: 3, bias: 7, hasInfinity: false);
    private static readonly double[] E5M2Table = BuildFp8Table(exponentBits: 5, mantissaBits: 2, bias: 15, hasInfinity: true);

    /// <summary>
    /// Maps a <see cref="DataType"/> to its corresponding <see cref="TensorElementKind"/>, if supported for numeric decoding.
    /// </summary>
    /// <param name="dataType">The IR element data type.</param>
    /// <param name="kind">When this method returns <see langword="true"/>, receives the matching <see cref="TensorElementKind"/>.</param>
    /// <returns><see langword="true"/> if <paramref name="dataType"/> can be decoded to numeric values; otherwise, <see langword="false"/>.</returns>
    public static bool TryGetKind(DataType dataType, out TensorElementKind kind)
    {
        switch (dataType)
        {
            case DataType.Bool: kind = TensorElementKind.Bool; return true;
            case DataType.Int4: kind = TensorElementKind.Int4; return true;
            case DataType.UInt4: kind = TensorElementKind.UInt4; return true;
            case DataType.Int8:
            case DataType.QuantizedInt8: kind = TensorElementKind.Int8; return true;
            case DataType.UInt8:
            case DataType.QuantizedUInt8: kind = TensorElementKind.UInt8; return true;
            case DataType.Int16:
            case DataType.QuantizedInt16: kind = TensorElementKind.Int16; return true;
            case DataType.UInt16: kind = TensorElementKind.UInt16; return true;
            case DataType.Int32:
            case DataType.QuantizedInt32: kind = TensorElementKind.Int32; return true;
            case DataType.UInt32: kind = TensorElementKind.UInt32; return true;
            case DataType.Int64: kind = TensorElementKind.Int64; return true;
            case DataType.UInt64: kind = TensorElementKind.UInt64; return true;
            case DataType.Float8E4M3: kind = TensorElementKind.Float8E4M3; return true;
            case DataType.Float8E5M2: kind = TensorElementKind.Float8E5M2; return true;
            case DataType.Float16: kind = TensorElementKind.Float16; return true;
            case DataType.BFloat16: kind = TensorElementKind.BFloat16; return true;
            case DataType.Float32: kind = TensorElementKind.Float32; return true;
            case DataType.Float64: kind = TensorElementKind.Float64; return true;
            default: kind = default; return false;
        }
    }

    /// <summary>
    /// Gets the number of bits occupied by one element in a raw payload.
    /// </summary>
    /// <param name="kind">The element interpretation.</param>
    /// <returns>The bit width per element (4, 8, 16, 32, or 64).</returns>
    public static int GetBitsPerElement(TensorElementKind kind) => kind switch
    {
        TensorElementKind.Int4 or TensorElementKind.UInt4 => 4,
        TensorElementKind.Bool or TensorElementKind.Int8 or TensorElementKind.UInt8 or TensorElementKind.Float8E4M3 or TensorElementKind.Float8E5M2 => 8,
        TensorElementKind.Int16 or TensorElementKind.UInt16 or TensorElementKind.Float16 or TensorElementKind.BFloat16 => 16,
        TensorElementKind.Int32 or TensorElementKind.UInt32 or TensorElementKind.Float32 => 32,
        _ => 64,
    };

    /// <summary>
    /// Returns <see langword="true"/> when <paramref name="kind"/> is a floating-point interpretation.
    /// </summary>
    /// <param name="kind">The element interpretation.</param>
    /// <returns><see langword="true"/> for floating-point kinds; otherwise, <see langword="false"/>.</returns>
    public static bool IsFloatingPoint(TensorElementKind kind) =>
        kind is TensorElementKind.Float8E4M3 or TensorElementKind.Float8E5M2 or TensorElementKind.Float16 or TensorElementKind.BFloat16
            or TensorElementKind.Float32 or TensorElementKind.Float64;

    /// <summary>
    /// Returns the number of whole elements contained in <paramref name="byteCount"/> raw payload bytes.
    /// </summary>
    /// <param name="kind">The element interpretation.</param>
    /// <param name="byteCount">The byte count.</param>
    /// <returns>The number of whole elements.</returns>
    public static int CountElements(TensorElementKind kind, int byteCount) =>
        GetBitsPerElement(kind) == 4 ? checked(byteCount * 2) : byteCount / (GetBitsPerElement(kind) / 8);

    /// <summary>
    /// Computes the exact static element count from <paramref name="shape"/> when all dimensions are fixed and non-negative.
    /// </summary>
    /// <param name="shape">The tensor shape, or <see langword="null"/>.</param>
    /// <returns>The static element count (<c>1</c> for scalars), or <see langword="null"/> if <paramref name="shape"/> is null, dynamic, symbolic, negative, or overflows <see cref="long"/>.</returns>
    public static long? TryGetStaticElementCount(TensorShape? shape)
    {
        if (shape is null)
        {
            return null;
        }

        if (shape.IsScalar)
        {
            return 1;
        }

        long count = 1;
        for (int i = 0; i < shape.Dimensions.Count; i++)
        {
            if (shape.Dimensions[i] is not TensorDimension.Fixed fixedDim || fixedDim.Value < 0)
            {
                return null;
            }

            try
            {
                count = checked(count * fixedDim.Value);
            }
            catch (OverflowException)
            {
                return null;
            }
        }

        return count;
    }

    /// <summary>
    /// Decodes whole elements from raw little-endian <paramref name="bytes"/> into <paramref name="destination"/>.
    /// </summary>
    /// <param name="kind">The element interpretation.</param>
    /// <param name="bytes">The raw payload bytes. Trailing bytes that do not form a whole element are ignored.</param>
    /// <param name="destination">The destination buffer; decoding stops at <c>Math.Min(CountElements(kind, bytes.Length), destination.Length)</c>.</param>
    /// <returns>The number of decoded elements written to <paramref name="destination"/>.</returns>
    public static int DecodeRaw(TensorElementKind kind, ReadOnlySpan<byte> bytes, Span<double> destination)
    {
        int count = Math.Min(CountElements(kind, bytes.Length), destination.Length);
        switch (kind)
        {
            case TensorElementKind.Bool:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = bytes[i] != 0 ? 1.0 : 0.0;
                }

                break;
            case TensorElementKind.Int4:
                for (int i = 0; i < count; i++)
                {
                    int nibble = (i & 1) == 0 ? bytes[i >> 1] & 0xF : bytes[i >> 1] >> 4;
                    destination[i] = nibble >= 8 ? nibble - 16 : nibble;
                }

                break;
            case TensorElementKind.UInt4:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = (i & 1) == 0 ? bytes[i >> 1] & 0xF : bytes[i >> 1] >> 4;
                }

                break;
            case TensorElementKind.Int8:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = (sbyte)bytes[i];
                }

                break;
            case TensorElementKind.UInt8:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = bytes[i];
                }

                break;
            case TensorElementKind.Float8E4M3:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = E4M3Table[bytes[i]];
                }

                break;
            case TensorElementKind.Float8E5M2:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = E5M2Table[bytes[i]];
                }

                break;
            case TensorElementKind.Int16:
                DecodeInt16(bytes, destination, count, signed: true);
                break;
            case TensorElementKind.UInt16:
                DecodeInt16(bytes, destination, count, signed: false);
                break;
            case TensorElementKind.Float16:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = (double)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(bytes[(i * 2)..]));
                }

                break;
            case TensorElementKind.BFloat16:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = BFloat16ToDouble(BinaryPrimitives.ReadUInt16LittleEndian(bytes[(i * 2)..]));
                }

                break;
            case TensorElementKind.Int32:
                DecodeInt32(bytes, destination, count, signed: true);
                break;
            case TensorElementKind.UInt32:
                DecodeInt32(bytes, destination, count, signed: false);
                break;
            case TensorElementKind.Float32:
                DecodeFloat32(bytes, destination, count);
                break;
            case TensorElementKind.Int64:
                DecodeInt64(bytes, destination, count, signed: true);
                break;
            case TensorElementKind.UInt64:
                DecodeInt64(bytes, destination, count, signed: false);
                break;
            case TensorElementKind.Float64:
                DecodeFloat64(bytes, destination, count);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(kind));
        }

        return count;
    }

    /// <summary>
    /// Decodes a Protobuf base-128 varint stream into <paramref name="destination"/>, carrying partial varint state across chunk boundaries.
    /// </summary>
    /// <remarks>
    /// For <see cref="TensorElementKind.Int4"/> and <see cref="TensorElementKind.UInt4"/> (ONNX <c>int32_data</c>), each
    /// varint holds one packed byte containing two 4-bit nibbles (low nibble first, high nibble second), so <paramref name="destination"/>
    /// should have capacity for at least <c>bytes.Length * 2</c> elements when decoding 4-bit varint streams.
    /// </remarks>
    /// <param name="kind">The element interpretation of each decoded varint.</param>
    /// <param name="bytes">The next bytes of the varint-packed stream.</param>
    /// <param name="destination">The destination buffer for decoded elements.</param>
    /// <param name="state">The partially decoded varint carried between consecutive calls; initialize to <c>default</c>.</param>
    /// <returns>The number of decoded elements written to <paramref name="destination"/>.</returns>
    public static int DecodeVarint(TensorElementKind kind, ReadOnlySpan<byte> bytes, Span<double> destination, ref VarintDecodeState state)
    {
        int written = 0;
        ulong acc = state.Accumulator;
        int shift = state.Shift;
        bool isPacked4Bit = kind is TensorElementKind.Int4 or TensorElementKind.UInt4;
        bool isSigned4Bit = kind == TensorElementKind.Int4;

        for (int i = 0; i < bytes.Length; i++)
        {
            byte b = bytes[i];
            if (shift < 64)
            {
                acc |= (ulong)(b & 0x7F) << shift;
            }

            if ((b & 0x80) != 0)
            {
                shift += 7;
                continue;
            }

            if (isPacked4Bit)
            {
                byte packed = (byte)acc;
                if (written < destination.Length)
                {
                    int low = packed & 0x0F;
                    destination[written++] = isSigned4Bit && (low & 0x08) != 0 ? low - 16 : low;
                }

                if (written < destination.Length)
                {
                    int high = (packed >> 4) & 0x0F;
                    destination[written++] = isSigned4Bit && (high & 0x08) != 0 ? high - 16 : high;
                }
            }
            else if (written < destination.Length)
            {
                destination[written++] = ConvertVarintValue(kind, acc);
            }

            acc = 0;
            shift = 0;
        }

        state = new VarintDecodeState(acc, shift);
        return written;
    }

    /// <summary>
    /// Dequantizes a single raw element using per-tensor or per-channel <see cref="AffineQuantization"/>.
    /// </summary>
    /// <param name="rawValue">The decoded stored numeric value.</param>
    /// <param name="quantization">The affine quantization parameters.</param>
    /// <param name="linearIndex">The zero-based linear element index in row-major storage order.</param>
    /// <param name="shape">The optional tensor shape used to compute per-channel strides when <see cref="AffineQuantization.Scale"/> has multiple entries.</param>
    /// <returns>The dequantized real value <c>scale * (rawValue - zeroPoint)</c>.</returns>
    public static double DequantizeAffine(
        double rawValue,
        AffineQuantization quantization,
        long linearIndex,
        TensorShape? shape = null)
    {
        ArgumentNullException.ThrowIfNull(quantization);

        ResolveAffineChannelStrides(quantization, shape, out long innerStride, out long channelDim);
        return DequantizeElement(rawValue, quantization, linearIndex, innerStride, channelDim);
    }

    /// <summary>
    /// Applies per-tensor or per-channel <see cref="AffineQuantization"/> to a span of decoded raw elements.
    /// </summary>
    /// <param name="rawValues">The decoded stored numeric values in row-major order.</param>
    /// <param name="destination">The destination span receiving dequantized values (must be at least <paramref name="rawValues"/>.Length).</param>
    /// <param name="quantization">The affine quantization parameters.</param>
    /// <param name="shape">The optional tensor shape used to resolve <see cref="AffineQuantization.QuantizedDimension"/> strides.</param>
    /// <param name="startIndex">The zero-based linear index of <c>rawValues[0]</c> within the tensor.</param>
    public static void ApplyAffineDequantization(
        ReadOnlySpan<double> rawValues,
        Span<double> destination,
        AffineQuantization quantization,
        TensorShape? shape = null,
        long startIndex = 0)
    {
        ArgumentNullException.ThrowIfNull(quantization);
        if (destination.Length < rawValues.Length)
        {
            throw new ArgumentException("Destination span must be at least as long as rawValues.", nameof(destination));
        }

        if (quantization.Scale.Count <= 1)
        {
            double scale = quantization.Scale.Count == 1 ? quantization.Scale[0] : 1.0;
            long zp = quantization.ZeroPoint.Count > 0 ? quantization.ZeroPoint[0] : 0L;
            for (int i = 0; i < rawValues.Length; i++)
            {
                destination[i] = (rawValues[i] - zp) * scale;
            }

            return;
        }

        ResolveAffineChannelStrides(quantization, shape, out long innerStride, out long channelDim);
        for (int i = 0; i < rawValues.Length; i++)
        {
            destination[i] = DequantizeElement(rawValues[i], quantization, startIndex + i, innerStride, channelDim);
        }
    }

    private static void ResolveAffineChannelStrides(
        AffineQuantization quantization,
        TensorShape? shape,
        out long innerStride,
        out long channelDim)
    {
        int scaleCount = quantization.Scale.Count;
        if (scaleCount <= 1)
        {
            innerStride = 1;
            channelDim = 1;
            return;
        }

        int axis = quantization.QuantizedDimension ?? 0;
        if (shape is null || shape.Rank == 0)
        {
            innerStride = 1;
            channelDim = scaleCount;
            return;
        }

        if (axis < 0)
        {
            axis += shape.Rank;
        }

        if (axis < 0 || axis >= shape.Rank)
        {
            innerStride = 1;
            channelDim = scaleCount;
            return;
        }

        channelDim = shape.Dimensions[axis] is TensorDimension.Fixed axisDim && axisDim.Value > 0
            ? axisDim.Value
            : scaleCount;

        long stride = 1;
        for (int d = axis + 1; d < shape.Rank; d++)
        {
            if (shape.Dimensions[d] is not TensorDimension.Fixed dim || dim.Value <= 0)
            {
                stride = 1;
                break;
            }

            try
            {
                stride = checked(stride * dim.Value);
            }
            catch (OverflowException)
            {
                stride = 1;
                break;
            }
        }

        innerStride = stride;
    }

    private static double DequantizeElement(
        double rawValue,
        AffineQuantization quantization,
        long linearIndex,
        long innerStride,
        long channelDim)
    {
        int scaleCount = quantization.Scale.Count;
        if (scaleCount == 0)
        {
            return rawValue;
        }

        int channelIndex;
        if (scaleCount == 1)
        {
            channelIndex = 0;
        }
        else
        {
            long rawChannel = (linearIndex / Math.Max(1L, innerStride)) % Math.Max(1L, channelDim);
            channelIndex = (int)Math.Clamp(rawChannel, 0, scaleCount - 1);
        }

        double scale = quantization.Scale[channelIndex];
        long zp = quantization.ZeroPoint.Count switch
        {
            0 => 0L,
            1 => quantization.ZeroPoint[0],
            _ => quantization.ZeroPoint[Math.Clamp(channelIndex, 0, quantization.ZeroPoint.Count - 1)],
        };

        return (rawValue - zp) * scale;
    }

    private static double BFloat16ToDouble(ushort bits) => BitConverter.UInt32BitsToSingle((uint)bits << 16);

    private static double ConvertVarintValue(TensorElementKind kind, ulong raw) => kind switch
    {
        TensorElementKind.Bool => raw != 0 ? 1.0 : 0.0,
        TensorElementKind.Int8 => (sbyte)raw,
        TensorElementKind.UInt8 => (byte)raw,
        TensorElementKind.Int16 => (short)raw,
        TensorElementKind.UInt16 => (ushort)raw,
        TensorElementKind.Int32 => (int)raw,
        TensorElementKind.UInt32 => (uint)raw,
        TensorElementKind.Int64 => (long)raw,
        TensorElementKind.UInt64 => raw,
        TensorElementKind.Float16 => (double)BitConverter.UInt16BitsToHalf((ushort)raw),
        TensorElementKind.BFloat16 => BFloat16ToDouble((ushort)raw),
        TensorElementKind.Float8E4M3 => E4M3Table[(byte)raw],
        TensorElementKind.Float8E5M2 => E5M2Table[(byte)raw],
        TensorElementKind.Float32 => BitConverter.UInt32BitsToSingle((uint)raw),
        _ => BitConverter.UInt64BitsToDouble(raw),
    };

    private static void DecodeInt16(ReadOnlySpan<byte> bytes, Span<double> destination, int count, bool signed)
    {
        for (int i = 0; i < count; i++)
        {
            ushort v = BinaryPrimitives.ReadUInt16LittleEndian(bytes[(i * 2)..]);
            destination[i] = signed ? (short)v : v;
        }
    }

    private static void DecodeInt32(ReadOnlySpan<byte> bytes, Span<double> destination, int count, bool signed)
    {
        for (int i = 0; i < count; i++)
        {
            uint v = BinaryPrimitives.ReadUInt32LittleEndian(bytes[(i * 4)..]);
            destination[i] = signed ? (int)v : v;
        }
    }

    private static void DecodeInt64(ReadOnlySpan<byte> bytes, Span<double> destination, int count, bool signed)
    {
        for (int i = 0; i < count; i++)
        {
            ulong v = BinaryPrimitives.ReadUInt64LittleEndian(bytes[(i * 8)..]);
            destination[i] = signed ? (long)v : v;
        }
    }

    private static void DecodeFloat32(ReadOnlySpan<byte> bytes, Span<double> destination, int count)
    {
        if (BitConverter.IsLittleEndian)
        {
            ReadOnlySpan<float> src = MemoryMarshal.Cast<byte, float>(bytes[..(count * 4)]);
            for (int i = 0; i < src.Length; i++)
            {
                destination[i] = src[i];
            }

            return;
        }

        for (int i = 0; i < count; i++)
        {
            destination[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes[(i * 4)..]);
        }
    }

    private static void DecodeFloat64(ReadOnlySpan<byte> bytes, Span<double> destination, int count)
    {
        for (int i = 0; i < count; i++)
        {
            destination[i] = BinaryPrimitives.ReadDoubleLittleEndian(bytes[(i * 8)..]);
        }
    }

    private static double[] BuildFp8Table(int exponentBits, int mantissaBits, int bias, bool hasInfinity)
    {
        double[] table = new double[256];
        int exponentMask = (1 << exponentBits) - 1;
        int mantissaMask = (1 << mantissaBits) - 1;
        for (int b = 0; b < 256; b++)
        {
            bool negative = (b & 0x80) != 0;
            int exponent = (b >> mantissaBits) & exponentMask;
            int mantissa = b & mantissaMask;
            double value;
            if (hasInfinity && exponent == exponentMask)
            {
                value = mantissa == 0 ? double.PositiveInfinity : double.NaN;
            }
            else if (!hasInfinity && exponent == exponentMask && mantissa == mantissaMask)
            {
                value = double.NaN;
            }
            else if (exponent == 0)
            {
                value = mantissa / (double)(1 << mantissaBits) * Math.ScaleB(1.0, 1 - bias);
            }
            else
            {
                value = (1.0 + (mantissa / (double)(1 << mantissaBits))) * Math.ScaleB(1.0, exponent - bias);
            }

            table[b] = negative ? -value : value;
        }

        return table;
    }
}
