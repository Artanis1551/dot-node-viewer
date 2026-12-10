using System.Buffers.Binary;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Tests;

/// <summary>
/// Unit tests for <see cref="TensorElementDecoder"/> covering all supported element types and varint chunk boundaries.
/// </summary>
public sealed class ElementDecoderTests
{
    [Test]
    public async Task DecodeRaw_AllIntegerAndBoolTypes_MatchExpectedValues()
    {
        double[] dst = new double[8];

        // Bool
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.Bool, [0, 1, 42], dst)).IsEqualTo(3);
        await Assert.That(dst[0]).IsEqualTo(0.0);
        await Assert.That(dst[1]).IsEqualTo(1.0);
        await Assert.That(dst[2]).IsEqualTo(1.0);

        // Int4: low nibble first, two's complement (-8..7). 0x87 -> low=7, high=8 (-8). 0xF0 -> low=0, high=15 (-1).
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.Int4, [0x87, 0xF0], dst)).IsEqualTo(4);
        await Assert.That(dst[0]).IsEqualTo(7.0);
        await Assert.That(dst[1]).IsEqualTo(-8.0);
        await Assert.That(dst[2]).IsEqualTo(0.0);
        await Assert.That(dst[3]).IsEqualTo(-1.0);

        // UInt4
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.UInt4, [0xF2], dst)).IsEqualTo(2);
        await Assert.That(dst[0]).IsEqualTo(2.0);
        await Assert.That(dst[1]).IsEqualTo(15.0);

        // Int8 / UInt8
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.Int8, [0x80, 0x7F], dst)).IsEqualTo(2);
        await Assert.That(dst[0]).IsEqualTo(-128.0);
        await Assert.That(dst[1]).IsEqualTo(127.0);
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.UInt8, [0x00, 0xFF], dst)).IsEqualTo(2);
        await Assert.That(dst[0]).IsEqualTo(0.0);
        await Assert.That(dst[1]).IsEqualTo(255.0);

        // Int16 / UInt16
        byte[] b16 = new byte[4];
        BinaryPrimitives.WriteInt16LittleEndian(b16.AsSpan(0, 2), -1234);
        BinaryPrimitives.WriteInt16LittleEndian(b16.AsSpan(2, 2), 32000);
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.Int16, b16, dst)).IsEqualTo(2);
        await Assert.That(dst[0]).IsEqualTo(-1234.0);
        await Assert.That(dst[1]).IsEqualTo(32000.0);

        BinaryPrimitives.WriteUInt16LittleEndian(b16.AsSpan(0, 2), 65535);
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.UInt16, b16.AsSpan(0, 2), dst)).IsEqualTo(1);
        await Assert.That(dst[0]).IsEqualTo(65535.0);

        // Int32 / UInt32 / Int64 / UInt64
        byte[] b64 = new byte[8];
        BinaryPrimitives.WriteInt32LittleEndian(b64.AsSpan(0, 4), -100_000);
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.Int32, b64.AsSpan(0, 4), dst)).IsEqualTo(1);
        await Assert.That(dst[0]).IsEqualTo(-100_000.0);

        BinaryPrimitives.WriteUInt32LittleEndian(b64.AsSpan(0, 4), 3_000_000_000U);
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.UInt32, b64.AsSpan(0, 4), dst)).IsEqualTo(1);
        await Assert.That(dst[0]).IsEqualTo(3_000_000_000.0);

        BinaryPrimitives.WriteInt64LittleEndian(b64, -9_000_000_000L);
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.Int64, b64, dst)).IsEqualTo(1);
        await Assert.That(dst[0]).IsEqualTo(-9_000_000_000.0);

        BinaryPrimitives.WriteUInt64LittleEndian(b64, 9_000_000_000UL);
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.UInt64, b64, dst)).IsEqualTo(1);
        await Assert.That(dst[0]).IsEqualTo(9_000_000_000.0);
    }

    [Test]
    public async Task DecodeRaw_FloatingPointFormats_IncludingFp8Fp16Bf16SubnormalsAndNaN()
    {
        double[] dst = new double[8];

        // Float8E4M3FN: 0x00=0, 0x38=1.0, 0x7E=448.0, 0x7F=NaN, 0xFF=NaN
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.Float8E4M3, [0x00, 0x38, 0x7E, 0x7F, 0xFF], dst)).IsEqualTo(5);
        await Assert.That(dst[0]).IsEqualTo(0.0);
        await Assert.That(dst[1]).IsEqualTo(1.0);
        await Assert.That(dst[2]).IsEqualTo(448.0);
        await Assert.That(double.IsNaN(dst[3])).IsTrue();
        await Assert.That(double.IsNaN(dst[4])).IsTrue();

        // Float8E5M2: 0x3C=1.0, 0x7C=+Inf, 0xFC=-Inf, 0x7D=NaN
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.Float8E5M2, [0x3C, 0x7C, 0xFC, 0x7D], dst)).IsEqualTo(4);
        await Assert.That(dst[0]).IsEqualTo(1.0);
        await Assert.That(double.IsPositiveInfinity(dst[1])).IsTrue();
        await Assert.That(double.IsNegativeInfinity(dst[2])).IsTrue();
        await Assert.That(double.IsNaN(dst[3])).IsTrue();

        // Float16: normal + smallest positive subnormal (0x0001 = 2^-24)
        byte[] fp16 = new byte[4];
        BinaryPrimitives.WriteUInt16LittleEndian(fp16.AsSpan(0, 2), BitConverter.HalfToUInt16Bits((Half)(-2.5f)));
        BinaryPrimitives.WriteUInt16LittleEndian(fp16.AsSpan(2, 2), 0x0001);
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.Float16, fp16, dst)).IsEqualTo(2);
        await Assert.That(dst[0]).IsEqualTo(-2.5);
        await Assert.That(dst[1]).IsEqualTo(Math.ScaleB(1.0, -24));

        // BFloat16: 0x3F80 = 1.0, 0xC000 = -2.0
        byte[] bf16 = new byte[4];
        BinaryPrimitives.WriteUInt16LittleEndian(bf16.AsSpan(0, 2), 0x3F80);
        BinaryPrimitives.WriteUInt16LittleEndian(bf16.AsSpan(2, 2), 0xC000);
        await Assert.That(TensorElementDecoder.DecodeRaw(TensorElementKind.BFloat16, bf16, dst)).IsEqualTo(2);
        await Assert.That(dst[0]).IsEqualTo(1.0);
        await Assert.That(dst[1]).IsEqualTo(-2.0);
    }

    [Test]
    public async Task DecodeVarint_AcrossChunkBoundaries_DecodesAllValues()
    {
        // Encodes [1, 300 (0xAC 0x02), 150 (0x96 0x01)] split mid-varint across two chunks.
        byte[] chunk1 = [0x01, 0xAC];
        byte[] chunk2 = [0x02, 0x96, 0x01];
        double[] dst = new double[4];
        VarintDecodeState state = default;

        int n1 = TensorElementDecoder.DecodeVarint(TensorElementKind.Int32, chunk1, dst, ref state);
        await Assert.That(n1).IsEqualTo(1);
        await Assert.That(dst[0]).IsEqualTo(1.0);

        int n2 = TensorElementDecoder.DecodeVarint(TensorElementKind.Int32, chunk2, dst, ref state);
        await Assert.That(n2).IsEqualTo(2);
        await Assert.That(dst[0]).IsEqualTo(300.0);
        await Assert.That(dst[1]).IsEqualTo(150.0);
    }

    [Test]
    public async Task TryGetKind_UnsupportedTypes_ReturnsFalse()
    {
        await Assert.That(TensorElementDecoder.TryGetKind(DataType.Complex64, out _)).IsFalse();
        await Assert.That(TensorElementDecoder.TryGetKind(DataType.Complex128, out _)).IsFalse();
        await Assert.That(TensorElementDecoder.TryGetKind(DataType.String, out _)).IsFalse();
        await Assert.That(TensorElementDecoder.TryGetKind(DataType.Resource, out _)).IsFalse();
        await Assert.That(TensorElementDecoder.TryGetKind(DataType.Variant, out _)).IsFalse();
        await Assert.That(TensorElementDecoder.TryGetKind(DataType.Unknown, out _)).IsFalse();
    }
}
