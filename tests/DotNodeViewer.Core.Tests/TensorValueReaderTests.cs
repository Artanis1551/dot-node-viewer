using System.Buffers.Binary;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Core.Tests;

/// <summary>
/// Unit tests for <see cref="TensorValueReader"/> and <see cref="TensorElementDecoder"/> covering
/// element-count truncation, per-tensor and per-channel affine dequantization, varint chunk boundaries,
/// external shard resolution, and typed status outcomes.
/// </summary>
public sealed class TensorValueReaderTests
{
    private sealed class ByteCountingStream(byte[] buffer) : Stream
    {
        private readonly MemoryStream _inner = new(buffer, writable: false);

        public long TotalBytesRead { get; private set; }

        public override bool CanRead => _inner.CanRead;
        public override bool CanSeek => _inner.CanSeek;
        public override bool CanWrite => false;
        public override long Length => _inner.Length;
        public override long Position
        {
            get => _inner.Position;
            set => _inner.Position = value;
        }

        public override void Flush() => _inner.Flush();
        public override long Seek(long offset, SeekOrigin origin) => _inner.Seek(offset, origin);
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        public override int Read(byte[] buffer, int offset, int count)
        {
            int read = _inner.Read(buffer, offset, count);
            TotalBytesRead += read;
            return read;
        }

        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            int read = await _inner.ReadAsync(buffer, cancellationToken).ConfigureAwait(false);
            TotalBytesRead += read;
            return read;
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                _inner.Dispose();
            }

            base.Dispose(disposing);
        }
    }

    private sealed class NonSeekableStream : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => 0;
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    [Test]
    public async Task ReadAsync_PayloadShorterThanShape_ReportsDiagnosticWithActualElementCount()
    {
        // Shape declares 8 Float32 elements but the slice only holds 5.
        byte[] bytes = new byte[5 * 4];
        for (int i = 0; i < 5; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), i);
        }

        using MemoryStream stream = new(bytes);
        TensorEdge tensor = new(
            "short",
            new TensorDescriptor(DataType.Float32, new TensorShape([new TensorDimension.Fixed(8)])),
            TensorKind.Initializer,
            new TensorDataSlice(0, bytes.Length, DataType.Float32));

        TensorValues result = await TensorValueReader.ReadAsync(stream, tensor, maxElements: 100);

        await Assert.That(result.IsSuccess).IsTrue();
        await Assert.That(result.Values.Count).IsEqualTo(5);
        await Assert.That(result.TotalElementCount).IsEqualTo(5);
        await Assert.That(result.IsTruncated).IsFalse();
        await Assert.That(result.DiagnosticMessage).IsNotNull();
        await Assert.That(result.DiagnosticMessage!.Contains("declares 8", StringComparison.Ordinal)).IsTrue();

        TensorEdge complete = tensor with
        {
            Descriptor = new TensorDescriptor(DataType.Float32, new TensorShape([new TensorDimension.Fixed(5)])),
        };
        TensorValues ok = await TensorValueReader.ReadAsync(stream, complete, maxElements: 100);
        await Assert.That(ok.DiagnosticMessage).IsNull();
    }

    [Test]
    public async Task ReadAsync_TruncatesByMaxElements_ReadsOnlyRequiredBytes()
    {
        // 1000 Float32 elements (4000 bytes), request maxElements = 10 -> reads only 40 bytes.
        const int totalElements = 1000;
        byte[] bytes = new byte[totalElements * 4];
        for (int i = 0; i < totalElements; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), i * 0.5f);
        }

        using ByteCountingStream stream = new(bytes);
        TensorDataSlice slice = new(0, bytes.Length, DataType.Float32);
        TensorEdge tensor = new(
            "w",
            new TensorDescriptor(DataType.Float32, new TensorShape([new TensorDimension.Fixed(totalElements)])),
            TensorKind.Initializer,
            slice);

        TensorValues result = await TensorValueReader.ReadAsync(stream, tensor, maxElements: 10);

        await Assert.That(result.IsSuccess).IsTrue();
        await Assert.That(result.IsTruncated).IsTrue();
        await Assert.That(result.TotalElementCount).IsEqualTo(totalElements);
        await Assert.That(result.Values.Count).IsEqualTo(10);
        await Assert.That(result.DequantizedValues).IsNull();
        await Assert.That(stream.TotalBytesRead).IsEqualTo(40);
        await Assert.That(result.Values[0]).IsEqualTo(0.0);
        await Assert.That(result.Values[9]).IsEqualTo(4.5);
    }

    [Test]
    public async Task ReadAsync_PerChannelAffineQuantization_AppliesAxis0AndMiddleAxisScalesCorrectly()
    {
        // Shape [2, 3, 2] = 12 INT8 elements, quantized along axis 1 (3 channels, innerStride = 2).
        // Linear index -> channel = (idx / 2) % 3
        // ch 0: idx 0,1, 6,7   (scale 0.5, zp 0)
        // ch 1: idx 2,3, 8,9   (scale 1.0, zp 1)
        // ch 2: idx 4,5, 10,11 (scale 2.0, zp -2)
        sbyte[] raw = [2, 4, 3, 5, 1, 2, -2, 0, 1, 2, 0, -2];
        byte[] bytes = new byte[raw.Length];
        for (int i = 0; i < raw.Length; i++)
        {
            bytes[i] = (byte)raw[i];
        }

        using MemoryStream stream = new(bytes);
        AffineQuantization affine = new(
            Scale: [0.5f, 1.0f, 2.0f],
            ZeroPoint: [0, 1, -2],
            QuantizedDimension: 1);
        TensorShape shape = new([new TensorDimension.Fixed(2), new TensorDimension.Fixed(3), new TensorDimension.Fixed(2)]);
        TensorEdge tensor = new(
            "conv_w",
            new TensorDescriptor(DataType.Int8, shape, affine),
            TensorKind.Initializer,
            new TensorDataSlice(0, bytes.Length, DataType.Int8));

        TensorValues result = await TensorValueReader.ReadAsync(stream, tensor, maxElements: 64);

        await Assert.That(result.IsSuccess).IsTrue();
        await Assert.That(result.IsTruncated).IsFalse();
        await Assert.That(result.DequantizedValues).IsNotNull();

        double[] expected =
        [
            (2 - 0) * 0.5,    // ch 0 -> 1.0
            (4 - 0) * 0.5,    // ch 0 -> 2.0
            (3 - 1) * 1.0,    // ch 1 -> 2.0
            (5 - 1) * 1.0,    // ch 1 -> 4.0
            (1 - (-2)) * 2.0, // ch 2 -> 6.0
            (2 - (-2)) * 2.0, // ch 2 -> 8.0
            (-2 - 0) * 0.5,   // ch 0 -> -1.0
            (0 - 0) * 0.5,    // ch 0 -> 0.0
            (1 - 1) * 1.0,    // ch 1 -> 0.0
            (2 - 1) * 1.0,    // ch 1 -> 1.0
            (0 - (-2)) * 2.0, // ch 2 -> 4.0
            (-2 - (-2)) * 2.0 // ch 2 -> 0.0
        ];

        for (int i = 0; i < expected.Length; i++)
        {
            await Assert.That(result.DequantizedValues![i]).IsEqualTo(expected[i]).Within(1e-6);
        }

        // Also verify negative QuantizedDimension (-1 = last axis on [2, 3])
        AffineQuantization lastAxis = new([0.25f, 0.5f, 2.0f], [0, 0, 0], QuantizedDimension: -1);
        TensorShape shape2D = new([new TensorDimension.Fixed(2), new TensorDimension.Fixed(3)]);
        double dq = TensorElementDecoder.DequantizeAffine(4.0, lastAxis, linearIndex: 5, shape2D); // col 2 -> scale 2.0
        await Assert.That(dq).IsEqualTo(8.0);
    }

    [Test]
    public async Task ReadAsync_VarintPackedInt4WithOddShape_TrimsPaddingNibbleAndSupportsSmallChunks()
    {
        // ONNX INT4 shape [5] stored as varints [248 (0xF8 0x01), 16 (0x10), 7 (0x07)] -> [-8, -1, 0, 1, 7]
        byte[] varints = [0xF8, 0x01, 0x10, 0x07];
        using MemoryStream stream = new(varints);

        TensorEdge tensor = new(
            "int4_varint",
            new TensorDescriptor(DataType.Int4, new TensorShape([new TensorDimension.Fixed(5)])),
            TensorKind.Initializer,
            new TensorDataSlice(0, varints.Length, DataType.Int4, TensorDataEncoding.VarintPacked));

        // Force tiny 64-byte chunking (all 4 bytes) and test truncation at maxElements=3
        TensorValues truncated = await TensorValueReader.ReadAsync(stream, tensor, maxElements: 3);
        await Assert.That(truncated.IsSuccess).IsTrue();
        await Assert.That(truncated.IsTruncated).IsTrue();
        await Assert.That(truncated.TotalElementCount).IsEqualTo(5);
        await Assert.That(truncated.Values).IsEquivalentTo([-8.0, -1.0, 0.0]);

        TensorValues full = await TensorValueReader.ReadAsync(stream, tensor, maxElements: 16);
        await Assert.That(full.IsSuccess).IsTrue();
        await Assert.That(full.IsTruncated).IsFalse();
        await Assert.That(full.Values).IsEquivalentTo([-8.0, -1.0, 0.0, 1.0, 7.0]);
    }

    [Test]
    public async Task ReadAsync_SpecialEncodingsAndErrors_ReturnTypedStatuses()
    {
        using MemoryStream stream = new([1, 2, 3, 4]);

        // 1. NoData
        TensorValues noData = await TensorValueReader.ReadAsync(
            stream,
            new TensorEdge("act", new TensorDescriptor(DataType.Float32, TensorShape.Scalar), TensorKind.Activation),
            maxElements: 16);
        await Assert.That(noData.Status).IsEqualTo(TensorValueReadStatus.NoData);
        await Assert.That(noData.IsSuccess).IsFalse();

        // 2. NonSeekableStream
        using NonSeekableStream nonSeekable = new();
        TensorValues nonSeekResult = await TensorValueReader.ReadAsync(
            nonSeekable,
            new TensorEdge("w", new TensorDescriptor(DataType.UInt8, TensorShape.Scalar), TensorKind.Initializer, new TensorDataSlice(0, 1, DataType.UInt8)),
            maxElements: 16);
        await Assert.That(nonSeekResult.Status).IsEqualTo(TensorValueReadStatus.NonSeekableStream);

        // 3. EthosUCompressedWeights
        TensorValues ethosU = await TensorValueReader.ReadAsync(
            stream,
            new TensorEdge("npu_w", new TensorDescriptor(DataType.UInt8, TensorShape.Scalar), TensorKind.Initializer, new TensorDataSlice(0, 4, DataType.UInt8, TensorDataEncoding.EthosUCompressedWeights)),
            maxElements: 16);
        await Assert.That(ethosU.Status).IsEqualTo(TensorValueReadStatus.CompressedWeights);
        await Assert.That(ethosU.IsEncoded).IsTrue();
        await Assert.That(ethosU.Values.Count).IsEqualTo(0);

        // 4. GgmlQuantizedBlock
        TensorValues ggml = await TensorValueReader.ReadAsync(
            stream,
            new TensorEdge("q4_w", new TensorDescriptor(DataType.UInt8, TensorShape.Scalar, new BlockQuantization("Q4_0", 32, 4)), TensorKind.Initializer, new TensorDataSlice(0, 4, DataType.UInt8, TensorDataEncoding.GgmlQuantizedBlock)),
            maxElements: 16);
        await Assert.That(ggml.Status).IsEqualTo(TensorValueReadStatus.BlockQuantized);
        await Assert.That(ggml.IsEncoded).IsTrue();
        await Assert.That(ggml.DiagnosticMessage).Contains("Q4_0");

        // 5. UnsupportedDataType
        TensorValues unsupportedType = await TensorValueReader.ReadAsync(
            stream,
            new TensorEdge("str_t", new TensorDescriptor(DataType.String, TensorShape.Scalar), TensorKind.Constant, new TensorDataSlice(0, 4, DataType.String)),
            maxElements: 16);
        await Assert.That(unsupportedType.Status).IsEqualTo(TensorValueReadStatus.UnsupportedDataType);

        // 6. ReadError (out-of-bounds offset)
        TensorValues outOfBounds = await TensorValueReader.ReadAsync(
            stream,
            new TensorEdge("oob", new TensorDescriptor(DataType.Float32, TensorShape.Scalar), TensorKind.Initializer, new TensorDataSlice(100, 4, DataType.Float32)),
            maxElements: 16);
        await Assert.That(outOfBounds.Status).IsEqualTo(TensorValueReadStatus.ReadError);
    }

    [Test]
    public async Task ReadAsync_ExternalDataReference_ResolvesViaResolverOrReportsUnresolved()
    {
        byte[] shard = new byte[16];
        BinaryPrimitives.WriteSingleLittleEndian(shard.AsSpan(8, 4), 3.25f);
        BinaryPrimitives.WriteSingleLittleEndian(shard.AsSpan(12, 4), -1.5f);

        TensorEdge externalTensor = new(
            "ext_w",
            new TensorDescriptor(DataType.Float32, new TensorShape([new TensorDimension.Fixed(2)])),
            TensorKind.Initializer,
            new ExternalTensorDataReference("weights.bin", Offset: 8, Length: 8, DataType.Float32));

        TensorValues unresolved = await TensorValueReader.ReadAsync(null, externalTensor, maxElements: 16);
        await Assert.That(unresolved.Status).IsEqualTo(TensorValueReadStatus.ExternalDataUnresolved);

        bool disposed = false;
        TensorValueReadOptions options = new()
        {
            ExternalStreamResolver = (path, _) =>
            {
                if (!string.Equals(path, "weights.bin", StringComparison.Ordinal))
                {
                    return ValueTask.FromResult<Stream?>(null);
                }

                Stream s = new CallbackMemoryStream(shard, () => disposed = true);
                return ValueTask.FromResult<Stream?>(s);
            }
        };

        TensorValues resolved = await TensorValueReader.ReadAsync(null, externalTensor, maxElements: 16, options);
        await Assert.That(resolved.IsSuccess).IsTrue();
        await Assert.That(disposed).IsTrue();
        await Assert.That(resolved.Values).IsEquivalentTo([3.25, -1.5]);
    }

    private sealed class CallbackMemoryStream(byte[] buffer, Action onDispose) : MemoryStream(buffer, writable: false)
    {
        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                onDispose();
            }

            base.Dispose(disposing);
        }
    }
}
