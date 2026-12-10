using System.Buffers;
using System.Globalization;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Core.Abstractions;

/// <summary>
/// Describes the outcome of reading decoded element values from a tensor via <see cref="TensorValueReader"/>.
/// </summary>
public enum TensorValueReadStatus
{
    /// <summary>
    /// Element values were decoded successfully (the list may be empty when the tensor has zero elements).
    /// </summary>
    Success,

    /// <summary>
    /// The tensor carries no backing <see cref="TensorDataSource"/> (for example, a runtime activation).
    /// </summary>
    NoData,

    /// <summary>
    /// The supplied stream was <see langword="null"/>, unreadable, or not seekable.
    /// </summary>
    NonSeekableStream,

    /// <summary>
    /// The tensor references an <see cref="ExternalTensorDataReference"/> and no resolver supplied a stream for it.
    /// </summary>
    ExternalDataUnresolved,

    /// <summary>
    /// The tensor payload uses hardware-compressed weights (<see cref="TensorDataEncoding.EthosUCompressedWeights"/>) that cannot be decoded as scalar elements.
    /// </summary>
    CompressedWeights,

    /// <summary>
    /// The tensor payload uses GGML super-block quantization (<see cref="TensorDataEncoding.GgmlQuantizedBlock"/>) that cannot be decoded as scalar elements directly.
    /// </summary>
    BlockQuantized,

    /// <summary>
    /// The tensor uses an unrecognized or unsupported <see cref="TensorDataEncoding"/>.
    /// </summary>
    UnsupportedEncoding,

    /// <summary>
    /// The tensor <see cref="DataType"/> does not have a numeric scalar decoder (for example, <see cref="DataType.String"/> or <see cref="DataType.Complex64"/>).
    /// </summary>
    UnsupportedDataType,

    /// <summary>
    /// Reading the tensor slice failed due to out-of-bounds offsets, truncation, or an I/O error.
    /// </summary>
    ReadError,
}

/// <summary>
/// Configures bounded element reading in <see cref="TensorValueReader"/>.
/// </summary>
public sealed record TensorValueReadOptions
{
    /// <summary>
    /// Gets the default read options (no external stream resolver, 64 KB pooled streaming chunk size).
    /// </summary>
    public static TensorValueReadOptions Default { get; } = new();

    /// <summary>
    /// Gets an optional asynchronous resolver that opens a readable, seekable <see cref="Stream"/> for an
    /// <see cref="ExternalTensorDataReference"/> given its <see cref="ExternalTensorDataReference.RelativePath"/>.
    /// </summary>
    /// <remarks>
    /// Return <see langword="null"/> when the external shard cannot be located. <see cref="TensorValueReader"/>
    /// disposes any returned stream after reading.
    /// </remarks>
    public Func<string, CancellationToken, ValueTask<Stream?>>? ExternalStreamResolver { get; init; }

    /// <summary>
    /// Gets the size in bytes of the pooled streaming read chunk (minimum 64 bytes; defaults to 64 KB).
    /// </summary>
    public int ChunkBytes { get; init; } = 64 * 1024;
}

/// <summary>
/// Represents the bounded decoded values (and optional affine-dequantized values) read from a weight or constant tensor.
/// </summary>
/// <param name="Status">The typed read outcome.</param>
/// <param name="DataType">The element data type of the tensor payload.</param>
/// <param name="Encoding">The backing payload encoding when sourced from a slice or external shard, or <see langword="null"/>.</param>
/// <param name="TotalElementCount">The known total element count of the tensor, or <see langword="null"/> if unknown.</param>
/// <param name="Values">The decoded stored values in row-major storage order (up to <c>maxElements</c>).</param>
/// <param name="DequantizedValues">The affine-dequantized floating-point values when the tensor carries <see cref="AffineQuantization"/>; otherwise, <see langword="null"/>.</param>
/// <param name="IsTruncated"><see langword="true"/> if the tensor contains more elements than were returned in <paramref name="Values"/>.</param>
/// <param name="DiagnosticMessage">An optional human-readable explanation. Set when <paramref name="Status"/> is not <see cref="TensorValueReadStatus.Success"/>, and also for a successful read whose payload is shorter than the declared tensor shape (in which case <paramref name="TotalElementCount"/> reports the elements actually present).</param>
public sealed record TensorValues(
    TensorValueReadStatus Status,
    DataType DataType,
    TensorDataEncoding? Encoding,
    long? TotalElementCount,
    IReadOnlyList<double> Values,
    IReadOnlyList<double>? DequantizedValues,
    bool IsTruncated,
    string? DiagnosticMessage = null)
{
    /// <summary>
    /// Gets a value indicating whether element values were decoded successfully.
    /// </summary>
    public bool IsSuccess => Status == TensorValueReadStatus.Success;

    /// <summary>
    /// Gets a value indicating whether the tensor uses an opaque compressed or block-quantized encoding rather than scalar elements.
    /// </summary>
    public bool IsEncoded => Status is TensorValueReadStatus.CompressedWeights or TensorValueReadStatus.BlockQuantized;
}

/// <summary>
/// Reads bounded element previews from weight and constant <see cref="TensorEdge"/> instances using streaming pooled buffers,
/// per-tensor/per-channel affine dequantization, and explicit typed status reporting.
/// </summary>
public static class TensorValueReader
{
    /// <summary>
    /// Asynchronously reads up to <paramref name="maxElements"/> decoded numeric elements from <paramref name="tensor"/>.
    /// </summary>
    /// <param name="modelStream">The readable, seekable model stream (may be <see langword="null"/> when reading an external shard via <see cref="TensorValueReadOptions.ExternalStreamResolver"/>).</param>
    /// <param name="tensor">The tensor edge to read.</param>
    /// <param name="maxElements">The maximum number of elements to decode (must be non-negative).</param>
    /// <param name="options">Optional read options (chunk size and external shard resolver).</param>
    /// <param name="cancellationToken">A token to monitor for cancellation requests.</param>
    /// <returns>A <see cref="TensorValues"/> result describing decoded values or the typed reason decoding did not proceed.</returns>
    public static async ValueTask<TensorValues> ReadAsync(
        Stream? modelStream,
        TensorEdge tensor,
        int maxElements,
        TensorValueReadOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        ArgumentOutOfRangeException.ThrowIfNegative(maxElements);

        TensorValueReadOptions effectiveOptions = options ?? TensorValueReadOptions.Default;
        int chunkBytes = Math.Max(64, effectiveOptions.ChunkBytes);
        long? shapeCount = TensorElementDecoder.TryGetStaticElementCount(tensor.Descriptor.Shape);

        if (tensor.Data is null)
        {
            return new TensorValues(
                TensorValueReadStatus.NoData,
                tensor.Descriptor.DataType,
                Encoding: null,
                TotalElementCount: shapeCount,
                Values: [],
                DequantizedValues: null,
                IsTruncated: false,
                DiagnosticMessage: "Tensor does not carry an inline or external weight payload.");
        }

        if (tensor.Data is ExternalTensorDataReference external)
        {
            if (effectiveOptions.ExternalStreamResolver is null)
            {
                return new TensorValues(
                    TensorValueReadStatus.ExternalDataUnresolved,
                    external.DataType,
                    TensorDataEncoding.Raw,
                    TotalElementCount: shapeCount,
                    Values: [],
                    DequantizedValues: null,
                    IsTruncated: false,
                    DiagnosticMessage: $"Tensor data resides in external shard '{external.RelativePath}' and no external stream resolver was supplied.");
            }

            Stream? externalStream;
            try
            {
                externalStream = await effectiveOptions.ExternalStreamResolver(external.RelativePath, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                return new TensorValues(
                    TensorValueReadStatus.ReadError,
                    external.DataType,
                    TensorDataEncoding.Raw,
                    TotalElementCount: shapeCount,
                    Values: [],
                    DequantizedValues: null,
                    IsTruncated: false,
                    DiagnosticMessage: $"Failed to open external shard '{external.RelativePath}': {ex.Message}");
            }

            if (externalStream is null)
            {
                return new TensorValues(
                    TensorValueReadStatus.ExternalDataUnresolved,
                    external.DataType,
                    TensorDataEncoding.Raw,
                    TotalElementCount: shapeCount,
                    Values: [],
                    DequantizedValues: null,
                    IsTruncated: false,
                    DiagnosticMessage: $"External shard '{external.RelativePath}' could not be located.");
            }

            await using (externalStream.ConfigureAwait(false))
            {
                if (!externalStream.CanRead || !externalStream.CanSeek)
                {
                    return new TensorValues(
                        TensorValueReadStatus.NonSeekableStream,
                        external.DataType,
                        TensorDataEncoding.Raw,
                        TotalElementCount: shapeCount,
                        Values: [],
                        DequantizedValues: null,
                        IsTruncated: false,
                        DiagnosticMessage: $"External shard stream for '{external.RelativePath}' must be readable and seekable.");
                }

                long byteLength = external.Length ?? Math.Max(0, externalStream.Length - external.Offset);
                TensorDataSlice externalSlice = new(external.Offset, byteLength, external.DataType, TensorDataEncoding.Raw);
                return await ReadSliceValuesAsync(externalStream, tensor, externalSlice, shapeCount, maxElements, chunkBytes, cancellationToken)
                    .ConfigureAwait(false);
            }
        }

        if (tensor.Data is TensorDataSlice slice)
        {
            return await ReadSliceValuesAsync(modelStream, tensor, slice, shapeCount, maxElements, chunkBytes, cancellationToken)
                .ConfigureAwait(false);
        }

        return new TensorValues(
            TensorValueReadStatus.UnsupportedEncoding,
            tensor.Descriptor.DataType,
            Encoding: null,
            TotalElementCount: shapeCount,
            Values: [],
            DequantizedValues: null,
            IsTruncated: false,
            DiagnosticMessage: $"Unsupported tensor data source '{tensor.Data.GetType().Name}'.");
    }

    private static async ValueTask<TensorValues> ReadSliceValuesAsync(
        Stream? stream,
        TensorEdge tensor,
        TensorDataSlice slice,
        long? shapeCount,
        int maxElements,
        int chunkBytes,
        CancellationToken cancellationToken)
    {
        switch (slice.Encoding)
        {
            case TensorDataEncoding.EthosUCompressedWeights:
                return new TensorValues(
                    TensorValueReadStatus.CompressedWeights,
                    slice.DataType,
                    slice.Encoding,
                    TotalElementCount: shapeCount,
                    Values: [],
                    DequantizedValues: null,
                    IsTruncated: false,
                    DiagnosticMessage: "Hardware-compressed Arm Ethos-U weight bitstream cannot be decoded as scalar numeric values.");

            case TensorDataEncoding.GgmlQuantizedBlock:
                string schemeSuffix = tensor.Descriptor.Quantization is BlockQuantization bq && !string.IsNullOrWhiteSpace(bq.Scheme)
                    ? $" ({bq.Scheme})"
                    : string.Empty;
                return new TensorValues(
                    TensorValueReadStatus.BlockQuantized,
                    slice.DataType,
                    slice.Encoding,
                    TotalElementCount: shapeCount,
                    Values: [],
                    DequantizedValues: null,
                    IsTruncated: false,
                    DiagnosticMessage: $"Block-quantized GGML payload{schemeSuffix} cannot be decoded as scalar numeric values.");

            case TensorDataEncoding.Raw:
            case TensorDataEncoding.VarintPacked:
                break;

            default:
                return new TensorValues(
                    TensorValueReadStatus.UnsupportedEncoding,
                    slice.DataType,
                    slice.Encoding,
                    TotalElementCount: shapeCount,
                    Values: [],
                    DequantizedValues: null,
                    IsTruncated: false,
                    DiagnosticMessage: $"Tensor encoding '{slice.Encoding}' is not supported.");
        }

        if (!TensorElementDecoder.TryGetKind(slice.DataType, out TensorElementKind kind))
        {
            return new TensorValues(
                TensorValueReadStatus.UnsupportedDataType,
                slice.DataType,
                slice.Encoding,
                TotalElementCount: shapeCount,
                Values: [],
                DequantizedValues: null,
                IsTruncated: false,
                DiagnosticMessage: $"Element data type '{slice.DataType}' is not supported for numeric decoding.");
        }

        if (stream is null || !stream.CanRead || !stream.CanSeek)
        {
            return new TensorValues(
                TensorValueReadStatus.NonSeekableStream,
                slice.DataType,
                slice.Encoding,
                TotalElementCount: shapeCount,
                Values: [],
                DequantizedValues: null,
                IsTruncated: false,
                DiagnosticMessage: "Model stream must be non-null, readable, and seekable to read tensor values.");
        }

        try
        {
            if (slice.Encoding == TensorDataEncoding.Raw)
            {
                return await ReadRawValuesAsync(stream, tensor, slice, kind, shapeCount, maxElements, chunkBytes, cancellationToken)
                    .ConfigureAwait(false);
            }

            return await ReadVarintValuesAsync(stream, tensor, slice, kind, shapeCount, maxElements, chunkBytes, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelParseException ex)
        {
            return new TensorValues(
                TensorValueReadStatus.ReadError,
                slice.DataType,
                slice.Encoding,
                TotalElementCount: shapeCount,
                Values: [],
                DequantizedValues: null,
                IsTruncated: false,
                DiagnosticMessage: ex.Message);
        }
    }

    private static async ValueTask<TensorValues> ReadRawValuesAsync(
        Stream stream,
        TensorEdge tensor,
        TensorDataSlice slice,
        TensorElementKind kind,
        long? shapeCount,
        int maxElements,
        int chunkBytes,
        CancellationToken cancellationToken)
    {
        int bits = TensorElementDecoder.GetBitsPerElement(kind);
        int elementBytes = Math.Max(1, bits / 8);
        long fromBytes = bits == 4 ? slice.ByteLength * 2 : slice.ByteLength / elementBytes;
        long totalElements = shapeCount is long sc && sc <= fromBytes ? sc : fromBytes;
        string? shortPayloadMessage = shapeCount is long declared && declared > fromBytes
            ? string.Create(
                CultureInfo.InvariantCulture,
                $"Payload holds only {fromBytes:N0} elements but the tensor shape declares {declared:N0}; the remaining elements are not available.")
            : null;

        int toRead = (int)Math.Min(maxElements, totalElements);
        bool isTruncated = totalElements > toRead;
        if (toRead == 0)
        {
            double[]? emptyDequant = (tensor.Descriptor.Quantization is AffineQuantization) ? [] : null;
            return new TensorValues(
                TensorValueReadStatus.Success,
                slice.DataType,
                slice.Encoding,
                TotalElementCount: totalElements,
                Values: [],
                DequantizedValues: emptyDequant,
                IsTruncated: isTruncated,
                DiagnosticMessage: shortPayloadMessage);
        }

        long bytesNeeded = bits == 4 ? (toRead + 1L) / 2L : (long)toRead * elementBytes;
        int alignedChunk = Math.Max(elementBytes, (int)Math.Min(bytesNeeded, chunkBytes / elementBytes * elementBytes));
        int maxElementsPerChunk = bits == 4 ? alignedChunk * 2 : alignedChunk / elementBytes;

        double[] values = new double[toRead];
        byte[] byteBuffer = ArrayPool<byte>.Shared.Rent(alignedChunk);
        double[] valueBuffer = ArrayPool<double>.Shared.Rent(maxElementsPerChunk);
        try
        {
            long byteOffset = 0;
            int collected = 0;
            while (collected < toRead && byteOffset < bytesNeeded)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int readLen = (int)Math.Min(alignedChunk, bytesNeeded - byteOffset);
                TensorDataSlice chunkSlice = slice with { StreamOffset = slice.StreamOffset + byteOffset, ByteLength = readLen };
                int bytesRead = await TensorDataLoader.ReadSliceAsync(stream, chunkSlice, byteBuffer.AsMemory(0, readLen), cancellationToken)
                    .ConfigureAwait(false);
                if (bytesRead == 0)
                {
                    break;
                }

                int remaining = toRead - collected;
                int decoded = TensorElementDecoder.DecodeRaw(kind, byteBuffer.AsSpan(0, bytesRead), valueBuffer.AsSpan(0, Math.Min(maxElementsPerChunk, remaining)));
                valueBuffer.AsSpan(0, decoded).CopyTo(values.AsSpan(collected));
                collected += decoded;
                byteOffset += bytesRead;
            }

            if (collected < values.Length)
            {
                Array.Resize(ref values, collected);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(byteBuffer);
            ArrayPool<double>.Shared.Return(valueBuffer);
        }

        double[]? dequantized = ApplyDequantizationIfAffine(values, tensor.Descriptor);
        return new TensorValues(
            TensorValueReadStatus.Success,
            slice.DataType,
            slice.Encoding,
            TotalElementCount: totalElements,
            Values: values,
            DequantizedValues: dequantized,
            IsTruncated: isTruncated,
            DiagnosticMessage: shortPayloadMessage);
    }

    private static async ValueTask<TensorValues> ReadVarintValuesAsync(
        Stream stream,
        TensorEdge tensor,
        TensorDataSlice slice,
        TensorElementKind kind,
        long? shapeCount,
        int maxElements,
        int chunkBytes,
        CancellationToken cancellationToken)
    {
        if (slice.ByteLength == 0 || shapeCount == 0)
        {
            double[]? emptyDequant = (tensor.Descriptor.Quantization is AffineQuantization) ? [] : null;
            return new TensorValues(
                TensorValueReadStatus.Success,
                slice.DataType,
                slice.Encoding,
                TotalElementCount: 0,
                Values: [],
                DequantizedValues: emptyDequant,
                IsTruncated: false);
        }

        int readChunkSize = (int)Math.Min(slice.ByteLength, chunkBytes);
        int maxElementsPerChunk = kind is TensorElementKind.Int4 or TensorElementKind.UInt4
            ? readChunkSize * 2
            : readChunkSize;

        List<double> collected = new(Math.Min(maxElements, 256));
        bool truncated = false;
        long totalDecoded = 0;

        byte[] byteBuffer = ArrayPool<byte>.Shared.Rent(readChunkSize);
        double[] valueBuffer = ArrayPool<double>.Shared.Rent(maxElementsPerChunk);
        try
        {
            VarintDecodeState state = default;
            long offset = 0;
            while (offset < slice.ByteLength)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int len = (int)Math.Min(readChunkSize, slice.ByteLength - offset);
                TensorDataSlice chunkSlice = slice with { StreamOffset = slice.StreamOffset + offset, ByteLength = len };
                int bytesRead = await TensorDataLoader.ReadSliceAsync(stream, chunkSlice, byteBuffer.AsMemory(0, len), cancellationToken)
                    .ConfigureAwait(false);
                if (bytesRead == 0)
                {
                    break;
                }

                int decoded = TensorElementDecoder.DecodeVarint(kind, byteBuffer.AsSpan(0, bytesRead), valueBuffer.AsSpan(0, maxElementsPerChunk), ref state);
                if (shapeCount is long sc && totalDecoded + decoded > sc)
                {
                    decoded = (int)Math.Max(0, sc - totalDecoded);
                }

                for (int i = 0; i < decoded; i++)
                {
                    if (collected.Count < maxElements)
                    {
                        collected.Add(valueBuffer[i]);
                    }
                    else
                    {
                        truncated = true;
                        break;
                    }
                }

                totalDecoded += decoded;
                offset += bytesRead;

                if (truncated)
                {
                    break;
                }

                if (shapeCount is long knownCount && totalDecoded >= knownCount)
                {
                    break;
                }

                if (collected.Count >= maxElements && offset < slice.ByteLength && shapeCount is long sc2)
                {
                    truncated = sc2 > collected.Count;
                    break;
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(byteBuffer);
            ArrayPool<double>.Shared.Return(valueBuffer);
        }

        double[] values = [.. collected];
        long? totalElementCount = shapeCount ?? (truncated ? null : totalDecoded);
        double[]? dequantized = ApplyDequantizationIfAffine(values, tensor.Descriptor);

        return new TensorValues(
            TensorValueReadStatus.Success,
            slice.DataType,
            slice.Encoding,
            TotalElementCount: totalElementCount,
            Values: values,
            DequantizedValues: dequantized,
            IsTruncated: truncated);
    }

    private static double[]? ApplyDequantizationIfAffine(double[] values, TensorDescriptor descriptor)
    {
        if (descriptor.Quantization is not AffineQuantization affine)
        {
            return null;
        }

        double[] dequantized = new double[values.Length];
        TensorElementDecoder.ApplyAffineDequantization(values, dequantized, affine, descriptor.Shape);
        return dequantized;
    }
}
