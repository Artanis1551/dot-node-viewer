using System.Buffers.Binary;
using System.Runtime.InteropServices;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Weights;

/// <summary>
/// The in-memory element interpretation used to decode raw tensor payload bytes into <see cref="double"/> values.
/// </summary>
internal enum ElementKind
{
    Bool,
    Int4,
    UInt4,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float8E4M3,
    Float8E5M2,
    Float16,
    BFloat16,
    Float32,
    Float64,
}

/// <summary>
/// Streaming-friendly decoders that convert raw tensor payload bytes into <see cref="double"/> values without allocating.
/// </summary>
/// <remarks>
/// Assumptions that are documented in the analysis guide: <c>Int4</c>/<c>UInt4</c> pack two elements per byte with the
/// low nibble first; <c>Float8E4M3</c> is the OCP <c>E4M3FN</c> variant (bias 7, no infinities, <c>0x7F</c>/<c>0xFF</c> are NaN);
/// <c>Float8E5M2</c> is IEEE-like (bias 15, infinities and NaNs). Quantized integer types decode to their stored integer values.
/// </remarks>
internal static class ElementDecoder
{
    private static readonly double[] E4M3Table = BuildFp8Table(exponentBits: 4, mantissaBits: 3, bias: 7, hasInfinity: false);
    private static readonly double[] E5M2Table = BuildFp8Table(exponentBits: 5, mantissaBits: 2, bias: 15, hasInfinity: true);

    /// <summary>
    /// Maps a <see cref="DataType"/> to the <see cref="ElementKind"/> used to decode it, if supported.
    /// </summary>
    public static bool TryGetKind(DataType dataType, out ElementKind kind)
    {
        switch (dataType)
        {
            case DataType.Bool: kind = ElementKind.Bool; return true;
            case DataType.Int4: kind = ElementKind.Int4; return true;
            case DataType.UInt4: kind = ElementKind.UInt4; return true;
            case DataType.Int8:
            case DataType.QuantizedInt8: kind = ElementKind.Int8; return true;
            case DataType.UInt8:
            case DataType.QuantizedUInt8: kind = ElementKind.UInt8; return true;
            case DataType.Int16:
            case DataType.QuantizedInt16: kind = ElementKind.Int16; return true;
            case DataType.UInt16: kind = ElementKind.UInt16; return true;
            case DataType.Int32:
            case DataType.QuantizedInt32: kind = ElementKind.Int32; return true;
            case DataType.UInt32: kind = ElementKind.UInt32; return true;
            case DataType.Int64: kind = ElementKind.Int64; return true;
            case DataType.UInt64: kind = ElementKind.UInt64; return true;
            case DataType.Float8E4M3: kind = ElementKind.Float8E4M3; return true;
            case DataType.Float8E5M2: kind = ElementKind.Float8E5M2; return true;
            case DataType.Float16: kind = ElementKind.Float16; return true;
            case DataType.BFloat16: kind = ElementKind.BFloat16; return true;
            case DataType.Float32: kind = ElementKind.Float32; return true;
            case DataType.Float64: kind = ElementKind.Float64; return true;
            default: kind = default; return false;
        }
    }

    /// <summary>
    /// Gets the number of bits one element occupies in a raw payload.
    /// </summary>
    public static int GetBitsPerElement(ElementKind kind) => kind switch
    {
        ElementKind.Int4 or ElementKind.UInt4 => 4,
        ElementKind.Bool or ElementKind.Int8 or ElementKind.UInt8 or ElementKind.Float8E4M3 or ElementKind.Float8E5M2 => 8,
        ElementKind.Int16 or ElementKind.UInt16 or ElementKind.Float16 or ElementKind.BFloat16 => 16,
        ElementKind.Int32 or ElementKind.UInt32 or ElementKind.Float32 => 32,
        _ => 64,
    };

    /// <summary>
    /// Returns <see langword="true"/> when <paramref name="kind"/> is a floating-point interpretation.
    /// </summary>
    public static bool IsFloatingPoint(ElementKind kind) =>
        kind is ElementKind.Float8E4M3 or ElementKind.Float8E5M2 or ElementKind.Float16 or ElementKind.BFloat16
            or ElementKind.Float32 or ElementKind.Float64;

    /// <summary>
    /// Decodes whole elements from raw little-endian <paramref name="bytes"/> into <paramref name="destination"/>.
    /// </summary>
    /// <param name="kind">The element interpretation.</param>
    /// <param name="bytes">The raw payload bytes. Trailing bytes that do not form a whole element are ignored.</param>
    /// <param name="destination">The destination buffer; must hold at least <see cref="CountElements"/> values.</param>
    /// <returns>The number of decoded elements.</returns>
    public static int DecodeRaw(ElementKind kind, ReadOnlySpan<byte> bytes, Span<double> destination)
    {
        int count = CountElements(kind, bytes.Length);
        switch (kind)
        {
            case ElementKind.Bool:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = bytes[i] != 0 ? 1.0 : 0.0;
                }

                break;
            case ElementKind.Int4:
                for (int i = 0; i < count; i++)
                {
                    int nibble = (i & 1) == 0 ? bytes[i >> 1] & 0xF : bytes[i >> 1] >> 4;
                    destination[i] = nibble >= 8 ? nibble - 16 : nibble;
                }

                break;
            case ElementKind.UInt4:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = (i & 1) == 0 ? bytes[i >> 1] & 0xF : bytes[i >> 1] >> 4;
                }

                break;
            case ElementKind.Int8:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = (sbyte)bytes[i];
                }

                break;
            case ElementKind.UInt8:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = bytes[i];
                }

                break;
            case ElementKind.Float8E4M3:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = E4M3Table[bytes[i]];
                }

                break;
            case ElementKind.Float8E5M2:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = E5M2Table[bytes[i]];
                }

                break;
            case ElementKind.Int16:
                DecodeInt16(bytes, destination, count, signed: true);
                break;
            case ElementKind.UInt16:
                DecodeInt16(bytes, destination, count, signed: false);
                break;
            case ElementKind.Float16:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = (double)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(bytes[(i * 2)..]));
                }

                break;
            case ElementKind.BFloat16:
                for (int i = 0; i < count; i++)
                {
                    destination[i] = BFloat16ToDouble(BinaryPrimitives.ReadUInt16LittleEndian(bytes[(i * 2)..]));
                }

                break;
            case ElementKind.Int32:
                DecodeInt32(bytes, destination, count, signed: true);
                break;
            case ElementKind.UInt32:
                DecodeInt32(bytes, destination, count, signed: false);
                break;
            case ElementKind.Float32:
                DecodeFloat32(bytes, destination, count);
                break;
            case ElementKind.Int64:
                DecodeInt64(bytes, destination, count, signed: true);
                break;
            case ElementKind.UInt64:
                DecodeInt64(bytes, destination, count, signed: false);
                break;
            case ElementKind.Float64:
                DecodeFloat64(bytes, destination, count);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(kind));
        }

        return count;
    }

    /// <summary>
    /// Returns the number of whole elements contained in <paramref name="byteCount"/> bytes.
    /// </summary>
    public static int CountElements(ElementKind kind, int byteCount) =>
        GetBitsPerElement(kind) == 4 ? checked(byteCount * 2) : byteCount / (GetBitsPerElement(kind) / 8);

    /// <summary>
    /// Decodes a Protobuf base-128 varint stream. The decoder state carries over chunk boundaries so a varint may
    /// span two consecutive calls.
    /// </summary>
    /// <param name="kind">The element interpretation of each decoded integer.</param>
    /// <param name="bytes">The next bytes of the packed stream.</param>
    /// <param name="destination">The destination buffer; must hold at least <paramref name="bytes"/>.Length values.</param>
    /// <param name="state">The partially decoded varint carried between calls; start with <c>default</c>.</param>
    /// <returns>The number of completed elements written to <paramref name="destination"/>.</returns>
    public static int DecodeVarint(ElementKind kind, ReadOnlySpan<byte> bytes, Span<double> destination, ref VarintState state)
    {
        int written = 0;
        ulong acc = state.Accumulator;
        int shift = state.Shift;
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

            destination[written++] = ConvertVarintValue(kind, acc);
            acc = 0;
            shift = 0;
        }

        state = new VarintState(acc, shift);
        return written;
    }

    internal static double BFloat16ToDouble(ushort bits) => BitConverter.UInt32BitsToSingle((uint)bits << 16);

    private static double ConvertVarintValue(ElementKind kind, ulong raw) => kind switch
    {
        ElementKind.Bool => raw != 0 ? 1.0 : 0.0,
        ElementKind.Int4 => ((long)raw & 0xF) >= 8 ? ((long)raw & 0xF) - 16 : (long)raw & 0xF,
        ElementKind.UInt4 => (long)raw & 0xF,
        ElementKind.Int8 => (sbyte)raw,
        ElementKind.UInt8 => (byte)raw,
        ElementKind.Int16 => (short)raw,
        ElementKind.UInt16 => (ushort)raw,
        ElementKind.Int32 => (int)raw,
        ElementKind.UInt32 => (uint)raw,
        ElementKind.Int64 => (long)raw,
        ElementKind.UInt64 => raw,
        ElementKind.Float16 => (double)BitConverter.UInt16BitsToHalf((ushort)raw),
        ElementKind.BFloat16 => BFloat16ToDouble((ushort)raw),
        ElementKind.Float8E4M3 => E4M3Table[(byte)raw],
        ElementKind.Float8E5M2 => E5M2Table[(byte)raw],
        ElementKind.Float32 => BitConverter.UInt32BitsToSingle((uint)raw),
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

/// <summary>
/// Holds a partially decoded Protobuf varint between consecutive chunk decodes.
/// </summary>
/// <param name="Accumulator">The bits decoded so far.</param>
/// <param name="Shift">The bit shift of the next group.</param>
internal readonly record struct VarintState(ulong Accumulator, int Shift);
