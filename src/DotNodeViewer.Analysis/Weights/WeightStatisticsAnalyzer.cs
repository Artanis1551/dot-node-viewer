using System.Buffers;
using System.Numerics;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Weights;

/// <summary>
/// Computes per-tensor weight statistics by streaming each tensor payload through <see cref="TensorDataLoader"/> in bounded
/// chunks. No full-tensor array is ever allocated; memory per concurrently analyzed tensor is O(chunk size).
/// </summary>
/// <remarks>
/// Unsupported data types or encodings (complex, string, block-quantized, compressed, external shards) are reported as
/// <see cref="AnalysisDiagnostic"/> entries on the affected tensor instead of exceptions. When
/// <see cref="WeightStatisticsOptions.SampleBudgetElements"/> is set, large tensors are sampled with evenly spaced blocks and the
/// result is flagged with <see cref="TensorStatistics.IsExact"/> = <see langword="false"/>.
/// </remarks>
public sealed class WeightStatisticsAnalyzer : IModelAnalyzer<WeightStatisticsOptions, ModelWeightReport>
{
    private static readonly double[] DefaultPercentiles = [0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9];

    /// <summary>
    /// Gets a shared analyzer instance.
    /// </summary>
    public static WeightStatisticsAnalyzer Default { get; } = new();

    /// <summary>
    /// Computes streaming weight statistics for a single <paramref name="tensor"/> from an already-open seekable
    /// <paramref name="stream"/> without disposing <paramref name="stream"/>.
    /// </summary>
    /// <param name="tensor">The tensor to analyze.</param>
    /// <param name="stream">The readable, seekable stream containing the tensor payload.</param>
    /// <param name="options">Optional analysis options; defaults to a new <see cref="WeightStatisticsOptions"/> instance.</param>
    /// <param name="subgraphName">Optional owning subgraph name for diagnostic context.</param>
    /// <param name="cancellationToken">A token to monitor for cancellation requests.</param>
    /// <returns>The computed <see cref="TensorStatistics"/>.</returns>
    public static async ValueTask<TensorStatistics> AnalyzeTensorAsync(
        TensorEdge tensor,
        Stream stream,
        WeightStatisticsOptions? options = null,
        string subgraphName = "",
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        ArgumentNullException.ThrowIfNull(stream);

        WeightStatisticsOptions effectiveOptions = options ?? new WeightStatisticsOptions();
        ValidateOptions(effectiveOptions);

        TensorPlan plan = TensorPlan.Create(subgraphName ?? string.Empty, tensor, effectiveOptions);
        if (!plan.CanCompute)
        {
            return plan.ToUncomputed();
        }

        if (!stream.CanRead || !stream.CanSeek)
        {
            return plan.ToFailed("Stream must be readable and seekable to analyze tensor weights.");
        }

        byte[]? byteBuffer = null;
        double[]? valueBuffer = null;
        try
        {
            byteBuffer = ArrayPool<byte>.Shared.Rent(plan.BlockBytes);
            valueBuffer = ArrayPool<double>.Shared.Rent(plan.MaxElementsPerBlock);

            TensorAccumulator accumulator = new(effectiveOptions.DistinctValueCap, plan.ChannelCount, plan.ChannelInner);
            ProgressCounter counter = new(progress: null, total: 0);

            await RunPassAsync(plan, stream, byteBuffer, valueBuffer, secondPass: false, accumulator, counter, cancellationToken)
                .ConfigureAwait(false);

            if (effectiveOptions.Detail == StatisticsDetail.Full)
            {
                accumulator.BeginSecondPass(effectiveOptions.OutlierSigma);
                await RunPassAsync(plan, stream, byteBuffer, valueBuffer, secondPass: true, accumulator, counter, cancellationToken)
                    .ConfigureAwait(false);
            }

            return plan.ToStatistics(accumulator, effectiveOptions);
        }
        catch (ModelParseException ex)
        {
            return plan.ToFailed($"Failed to read tensor payload: {ex.Message}");
        }
        finally
        {
            if (byteBuffer is not null)
            {
                ArrayPool<byte>.Shared.Return(byteBuffer);
            }

            if (valueBuffer is not null)
            {
                ArrayPool<double>.Shared.Return(valueBuffer);
            }
        }
    }

    /// <inheritdoc />
    public async ValueTask<ModelWeightReport> AnalyzeAsync(
        ModelGraph graph,
        ModelSource source,
        WeightStatisticsOptions options,
        IProgress<AnalysisProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(graph);
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(options);
        ValidateOptions(options);

        List<TensorPlan> plans = BuildPlans(graph, options);
        int passes = options.Detail == StatisticsDetail.Full ? 2 : 1;
        long totalWork = 0;
        for (int i = 0; i < plans.Count; i++)
        {
            totalWork += plans[i].BytesToRead * passes;
        }

        ProgressCounter counter = new(progress, totalWork);
        counter.Report();

        TensorStatistics[] results = new TensorStatistics[plans.Count];
        int parallelism = Math.Max(1, options.MaxDegreeOfParallelism);
        if (parallelism == 1 || plans.Count <= 1)
        {
            for (int i = 0; i < plans.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                results[i] = await AnalyzeTensorAsync(plans[i], source, options, counter, cancellationToken).ConfigureAwait(false);
            }
        }
        else
        {
            await Parallel.ForEachAsync(
                Enumerable.Range(0, plans.Count),
                new ParallelOptions { MaxDegreeOfParallelism = parallelism, CancellationToken = cancellationToken },
                async (i, token) => results[i] = await AnalyzeTensorAsync(plans[i], source, options, counter, token).ConfigureAwait(false))
                .ConfigureAwait(false);
        }

        counter.Report();
        return ModelWeightReport.Create(source.Name, results);
    }

    private static void ValidateOptions(WeightStatisticsOptions options)
    {
        if (options.ChunkBytes < 64)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "ChunkBytes must be at least 64.");
        }

        if (options.SampleBudgetElements is < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "SampleBudgetElements must be positive.");
        }

        if (options.DistinctValueCap < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "DistinctValueCap must be positive.");
        }
    }

    private static List<TensorPlan> BuildPlans(ModelGraph graph, WeightStatisticsOptions options)
    {
        List<TensorPlan> plans = [];
        foreach (Subgraph subgraph in graph.Subgraphs)
        {
            HashSet<string> seen = new(StringComparer.Ordinal);
            foreach (TensorEdge tensor in EnumerateWeightTensors(subgraph))
            {
                if (!seen.Add(tensor.Name) || (options.TensorFilter is not null && !options.TensorFilter(tensor.Name)))
                {
                    continue;
                }

                plans.Add(TensorPlan.Create(subgraph.Name, tensor, options));
            }
        }

        return plans;
    }

    private static IEnumerable<TensorEdge> EnumerateWeightTensors(Subgraph subgraph)
    {
        foreach (TensorEdge tensor in subgraph.Tensors)
        {
            if (IsWeight(tensor))
            {
                yield return tensor;
            }
        }

        foreach (GraphNode node in subgraph.Nodes)
        {
            foreach (NodePort port in node.Inputs)
            {
                foreach (TensorEdge tensor in port.Tensors)
                {
                    if (IsWeight(tensor))
                    {
                        yield return tensor;
                    }
                }
            }
        }
    }

    private static bool IsWeight(TensorEdge tensor) =>
        tensor.Data is not null && tensor.Kind is TensorKind.Initializer or TensorKind.Constant;

    private static async Task<TensorStatistics> AnalyzeTensorAsync(
        TensorPlan plan,
        ModelSource source,
        WeightStatisticsOptions options,
        ProgressCounter counter,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!plan.CanCompute)
        {
            return plan.ToUncomputed();
        }

        byte[]? byteBuffer = null;
        double[]? valueBuffer = null;
        try
        {
            byteBuffer = ArrayPool<byte>.Shared.Rent(plan.BlockBytes);
            valueBuffer = ArrayPool<double>.Shared.Rent(plan.MaxElementsPerBlock);

            TensorAccumulator accumulator = new(options.DistinctValueCap, plan.ChannelCount, plan.ChannelInner);
            Stream stream = source.OpenRead();
            await using (stream.ConfigureAwait(false))
            {
                await RunPassAsync(plan, stream, byteBuffer, valueBuffer, secondPass: false, accumulator, counter, cancellationToken)
                    .ConfigureAwait(false);

                if (options.Detail == StatisticsDetail.Full)
                {
                    accumulator.BeginSecondPass(options.OutlierSigma);
                    await RunPassAsync(plan, stream, byteBuffer, valueBuffer, secondPass: true, accumulator, counter, cancellationToken)
                        .ConfigureAwait(false);
                }
            }

            return plan.ToStatistics(accumulator, options);
        }
        catch (ModelParseException ex)
        {
            return plan.ToFailed($"Failed to read tensor payload: {ex.Message}");
        }
        finally
        {
            if (byteBuffer is not null)
            {
                ArrayPool<byte>.Shared.Return(byteBuffer);
            }

            if (valueBuffer is not null)
            {
                ArrayPool<double>.Shared.Return(valueBuffer);
            }
        }
    }

    private static async Task RunPassAsync(
        TensorPlan plan,
        Stream stream,
        byte[] byteBuffer,
        double[] valueBuffer,
        bool secondPass,
        TensorAccumulator accumulator,
        ProgressCounter counter,
        CancellationToken cancellationToken)
    {
        TensorDataSlice payload = plan.Slice!;
        if (plan.IsVarint)
        {
            VarintDecodeState state = default;
            long absolute = 0;
            long offset = 0;
            while (offset < payload.ByteLength)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int length = (int)Math.Min(plan.BlockBytes, payload.ByteLength - offset);
                TensorDataSlice block = payload with { StreamOffset = payload.StreamOffset + offset, ByteLength = length };
                int read = await TensorDataLoader.ReadSliceAsync(stream, block, byteBuffer.AsMemory(0, length), cancellationToken).ConfigureAwait(false);
                int decoded = TensorElementDecoder.DecodeVarint(plan.Kind, byteBuffer.AsSpan(0, read), valueBuffer.AsSpan(0, plan.MaxElementsPerBlock), ref state);
                if (plan.TotalElements >= 0 && absolute + decoded > plan.TotalElements)
                {
                    decoded = (int)Math.Max(0, plan.TotalElements - absolute);
                }

                Consume(accumulator, valueBuffer.AsSpan(0, decoded), absolute, secondPass);
                absolute += decoded;
                offset += read;
                counter.Add(read);

                if (plan.TotalElements >= 0 && absolute >= plan.TotalElements)
                {
                    break;
                }
            }

            return;
        }

        for (long j = 0; j < plan.SelectedBlocks; j++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            long blockIndex = plan.GetBlockIndex(j);
            long byteOffset = blockIndex * plan.BlockBytes;
            int length = (int)Math.Min(plan.BlockBytes, plan.PayloadBytes - byteOffset);
            TensorDataSlice block = payload with { StreamOffset = payload.StreamOffset + byteOffset, ByteLength = length };
            int read = await TensorDataLoader.ReadSliceAsync(stream, block, byteBuffer.AsMemory(0, length), cancellationToken).ConfigureAwait(false);
            int decoded = TensorElementDecoder.DecodeRaw(plan.Kind, byteBuffer.AsSpan(0, read), valueBuffer);
            long absolute = blockIndex * plan.ElementsPerBlock;
            if (absolute + decoded > plan.TotalElements)
            {
                decoded = (int)Math.Max(0, plan.TotalElements - absolute);
            }

            Consume(accumulator, valueBuffer.AsSpan(0, decoded), absolute, secondPass);
            counter.Add(read);
        }

    }

    private static void Consume(TensorAccumulator accumulator, Span<double> values, long absoluteIndex, bool secondPass)
    {
        if (secondPass)
        {
            accumulator.AddSecondPassChunk(values);
        }
        else
        {
            accumulator.AddChunk(values, absoluteIndex);
        }
    }

    private sealed class ProgressCounter(IProgress<AnalysisProgress>? progress, long total)
    {
        private long _done;

        public void Add(long bytes)
        {
            long done = Interlocked.Add(ref _done, bytes);
            progress?.Report(new AnalysisProgress("weights", Math.Min(done, total), total));
        }

        public void Report() => progress?.Report(new AnalysisProgress("weights", Math.Min(Interlocked.Read(ref _done), total), total));
    }

    /// <summary>
    /// Immutable description of how one tensor is read, decoded and sampled.
    /// </summary>
    private sealed class TensorPlan
    {
        private readonly string _subgraphName;
        private readonly TensorEdge _tensor;
        private readonly List<AnalysisDiagnostic> _diagnostics = [];
        private long _blockCount;

        private TensorPlan(string subgraphName, TensorEdge tensor)
        {
            _subgraphName = subgraphName;
            _tensor = tensor;
        }

        public bool CanCompute { get; private set; }

        public TensorDataSlice? Slice { get; private set; }

        public TensorElementKind Kind { get; private set; }

        public bool IsVarint { get; private set; }

        public long TotalElements { get; private set; }

        public long PayloadBytes { get; private set; }

        public int BlockBytes { get; private set; }

        public int ElementsPerBlock { get; private set; }

        public int MaxElementsPerBlock { get; private set; }

        public long SelectedBlocks { get; private set; }

        public long BytesToRead { get; private set; }

        public int ChannelCount { get; private set; }

        public long ChannelInner { get; private set; }

        public int ChannelAxis { get; private set; }

        public bool IsSampled { get; private set; }

        public static TensorPlan Create(string subgraphName, TensorEdge tensor, WeightStatisticsOptions options)
        {
            TensorPlan plan = new(subgraphName, tensor);
            plan.Initialize(options);
            return plan;
        }

        public long GetBlockIndex(long selectedIndex) =>
            SelectedBlocks >= _blockCount ? selectedIndex : (long)((Int128)selectedIndex * _blockCount / SelectedBlocks);

        public TensorStatistics ToUncomputed() => Build(
            isComputed: false, ElementCountForReport(), 0, isExact: false, null, 0, 0, 0, 0, 0, 0.0, null, null, 0, false, null, null, null, [], null, [], _diagnostics);

        public TensorStatistics ToFailed(string message)
        {
            List<AnalysisDiagnostic> diagnostics = [.. _diagnostics, new AnalysisDiagnostic(AnalysisSeverity.Error, "READ_ERROR", message, _tensor.Name)];
            return Build(false, ElementCountForReport(), 0, false, null, 0, 0, 0, 0, 0, 0.0, null, null, 0, false, null, null, null, [], null, [], diagnostics);
        }

        public TensorStatistics ToStatistics(TensorAccumulator acc, WeightStatisticsOptions options)
        {
            List<AnalysisDiagnostic> diagnostics = [.. _diagnostics];
            bool exact = !IsSampled;
            if (IsSampled)
            {
                diagnostics.Add(new AnalysisDiagnostic(
                    AnalysisSeverity.Warning,
                    "SAMPLED",
                    $"Statistics were computed from {acc.SampledCount:N0} of {TotalElements:N0} elements (evenly spaced blocks).",
                    _tensor.Name));
            }

            double sparsity = acc.SampledCount > 0 ? (double)acc.ZeroCount / acc.SampledCount : 0.0;
            bool hasFinite = acc.FiniteCount > 0;
            double? min = hasFinite ? acc.Minimum : null;
            double? max = hasFinite ? acc.Maximum : null;
            double? absMax = hasFinite ? Math.Max(Math.Abs(acc.Minimum), Math.Abs(acc.Maximum)) : null;
            double? kurtosis = acc.ExcessKurtosis;
            double? outlierRatio = options.Detail == StatisticsDetail.Full && acc.SecondPassFiniteCount > 0
                ? (double)acc.Outliers / acc.SecondPassFiniteCount
                : null;

            int? effectiveBits = null;
            if (!acc.DistinctIsCapped && acc.DistinctCount >= 1)
            {
                effectiveBits = acc.DistinctCount == 1 ? 0 : BitOperations.Log2((uint)(acc.DistinctCount - 1)) + 1;
            }

            LinearHistogram? histogram = acc.Histogram is { } counts && hasFinite
                ? new LinearHistogram(acc.Minimum, acc.Maximum, counts)
                : null;

            List<WeightHealthIndicator> flags = [];
            if (acc.SampledCount > 0 && acc.ZeroCount == acc.SampledCount)
            {
                flags.Add(WeightHealthIndicator.AllZero);
            }

            if (acc.NaNCount > 0)
            {
                flags.Add(WeightHealthIndicator.HasNaN);
            }

            if (acc.PositiveInfinityCount + acc.NegativeInfinityCount > 0)
            {
                flags.Add(WeightHealthIndicator.HasInfinity);
            }

            if (acc.SampledCount > 0 && sparsity >= options.HighSparsityThreshold)
            {
                flags.Add(WeightHealthIndicator.HighSparsity);
            }

            if (kurtosis is { } k && k > options.HeavyTailKurtosisThreshold)
            {
                flags.Add(WeightHealthIndicator.HeavyTailed);
            }

            if (acc.FiniteCount > 1 && acc.Minimum == acc.Maximum)
            {
                flags.Add(WeightHealthIndicator.ConstantValue);
            }

            if (TensorElementDecoder.IsFloatingPoint(Kind) && !acc.DistinctIsCapped && acc.DistinctCount is >= 2 and <= 256 && acc.SampledCount > 256)
            {
                flags.Add(WeightHealthIndicator.QuantizedLooking);
            }

            return Build(
                isComputed: true,
                IsVarint ? acc.SampledCount : TotalElements,
                acc.SampledCount,
                exact,
                hasFinite ? acc.Mean : null,
                acc.ZeroCount,
                acc.NaNCount,
                acc.PositiveInfinityCount,
                acc.NegativeInfinityCount,
                hasFinite ? acc.StdDev : 0.0,
                sparsity,
                kurtosis,
                outlierRatio,
                acc.DistinctCount,
                acc.DistinctIsCapped,
                effectiveBits,
                histogram,
                acc.GetMagnitudeHistogram(),
                acc.GetPercentiles(DefaultPercentiles),
                acc.GetChannelRanges(ChannelAxis),
                flags,
                diagnostics,
                min,
                max,
                absMax);
        }

        private TensorStatistics Build(
            bool isComputed,
            long elementCount,
            long sampledCount,
            bool isExact,
            double? mean,
            long zero,
            long nan,
            long posInf,
            long negInf,
            double stdDevOrZero,
            double sparsity,
            double? kurtosis,
            double? outlierRatio,
            long distinct,
            bool distinctCapped,
            int? effectiveBits,
            LinearHistogram? histogram,
            MagnitudeHistogram? magnitude,
            IReadOnlyList<PercentileValue> percentiles,
            ChannelRanges? channels,
            IReadOnlyList<WeightHealthIndicator> flags,
            IReadOnlyList<AnalysisDiagnostic> diagnostics,
            double? min = null,
            double? max = null,
            double? absMax = null)
        {
            ByteLengthOf(out long byteLength);
            return new TensorStatistics(
                _subgraphName,
                _tensor.Name,
                _tensor.Kind,
                _tensor.Data is TensorDataSlice slice ? slice.DataType : _tensor.Descriptor.DataType,
                _tensor.Descriptor.Shape?.ToDisplayString() ?? "[]",
                byteLength,
                isComputed,
                elementCount,
                sampledCount,
                isExact,
                min,
                max,
                mean,
                isComputed && mean is not null ? stdDevOrZero : null,
                absMax,
                zero,
                nan,
                posInf,
                negInf,
                sparsity,
                kurtosis,
                outlierRatio,
                distinct,
                distinctCapped,
                effectiveBits,
                histogram,
                magnitude,
                percentiles,
                channels,
                flags,
                diagnostics);
        }

        private void ByteLengthOf(out long byteLength) =>
            byteLength = _tensor.Data switch
            {
                TensorDataSlice slice => slice.ByteLength,
                ExternalTensorDataReference external => external.Length ?? 0,
                _ => 0,
            };

        private long ElementCountForReport() => TotalElements > 0 ? TotalElements : TryGetStaticElementCount(_tensor.Descriptor.Shape) ?? 0;

        private void Initialize(WeightStatisticsOptions options)
        {
            switch (_tensor.Data)
            {
                case ExternalTensorDataReference external:
                    AddDiagnostic(AnalysisSeverity.Warning, "EXTERNAL_DATA_NOT_LOADED",
                        $"Tensor data is stored in external file '{external.RelativePath}'; external shard analysis is not supported yet.");
                    return;
                case TensorDataSlice slice:
                    InitializeSlice(slice, options);
                    return;
                default:
                    AddDiagnostic(AnalysisSeverity.Error, "UNSUPPORTED_DATA_SOURCE", "The tensor data source type is not supported.");
                    return;
            }
        }

        private void InitializeSlice(TensorDataSlice slice, WeightStatisticsOptions options)
        {
            if (slice.Encoding is not (TensorDataEncoding.Raw or TensorDataEncoding.VarintPacked))
            {
                AddDiagnostic(AnalysisSeverity.Warning, "UNSUPPORTED_ENCODING",
                    $"Tensor encoding '{slice.Encoding}' cannot be decoded for statistics yet (compressed or block-quantized payload).");
                return;
            }

            if (!TensorElementDecoder.TryGetKind(slice.DataType, out TensorElementKind kind))
            {
                AddDiagnostic(AnalysisSeverity.Warning, "UNSUPPORTED_DTYPE", $"Element type '{slice.DataType}' is not supported for statistics.");
                return;
            }

            Slice = slice;
            Kind = kind;
            IsVarint = slice.Encoding == TensorDataEncoding.VarintPacked;
            int bits = TensorElementDecoder.GetBitsPerElement(kind);
            long? shapeCount = TensorElementDecoder.TryGetStaticElementCount(_tensor.Descriptor.Shape);

            int elementBytes = Math.Max(1, bits / 8);
            BlockBytes = Math.Max(elementBytes, options.ChunkBytes / elementBytes * elementBytes);

            if (IsVarint)
            {
                TotalElements = shapeCount ?? -1;
                PayloadBytes = slice.ByteLength;
                BlockBytes = options.ChunkBytes;
                MaxElementsPerBlock = kind is TensorElementKind.Int4 or TensorElementKind.UInt4
                    ? BlockBytes * 2
                    : BlockBytes;
                ElementsPerBlock = MaxElementsPerBlock;
                BytesToRead = slice.ByteLength;
                if (options.SampleBudgetElements is not null)
                {
                    AddDiagnostic(AnalysisSeverity.Info, "SAMPLING_UNSUPPORTED", "Varint-packed tensors cannot be sampled; all elements were read.");
                }
            }
            else
            {
                long fromBytes = bits == 4 ? slice.ByteLength * 2 : slice.ByteLength / elementBytes;
                long total = fromBytes;
                if (shapeCount is { } sc)
                {
                    if (sc <= fromBytes)
                    {
                        total = sc;
                    }
                    else
                    {
                        AddDiagnostic(AnalysisSeverity.Warning, "SHAPE_MISMATCH",
                            $"The shape holds {sc:N0} elements but the payload only has {fromBytes:N0}.");
                    }
                }

                TotalElements = total;
                PayloadBytes = bits == 4 ? (total + 1) / 2 : total * elementBytes;
                ElementsPerBlock = bits == 4 ? BlockBytes * 2 : BlockBytes / elementBytes;
                MaxElementsPerBlock = ElementsPerBlock;
                _blockCount = PayloadBytes == 0 ? 0 : (PayloadBytes + BlockBytes - 1) / BlockBytes;
                SelectedBlocks = _blockCount;
                if (options.SampleBudgetElements is { } budget && total > budget)
                {
                    SelectedBlocks = Math.Clamp(budget / ElementsPerBlock, 1, _blockCount);
                    IsSampled = SelectedBlocks < _blockCount;
                }

                BytesToRead = 0;
                for (long j = 0; j < SelectedBlocks; j++)
                {
                    long index = GetBlockIndex(j);
                    BytesToRead += Math.Min(BlockBytes, PayloadBytes - (index * BlockBytes));
                }
            }

            ConfigureChannels(options, shapeCount);
            CanCompute = true;
        }

        private void ConfigureChannels(WeightStatisticsOptions options, long? shapeCount)
        {
            TensorShape? shape = _tensor.Descriptor.Shape;
            if (shape is null || shape.Rank < 2 || shapeCount is null || options.ChannelAxis < 0 || options.ChannelAxis >= shape.Rank)
            {
                return;
            }

            if (!IsVarint && shapeCount != TotalElements)
            {
                return;
            }

            long channels = ((TensorDimension.Fixed)shape.Dimensions[options.ChannelAxis]).Value;
            if (channels < 2 || channels > int.MaxValue)
            {
                return;
            }

            long inner = 1;
            for (int d = options.ChannelAxis + 1; d < shape.Rank; d++)
            {
                inner *= ((TensorDimension.Fixed)shape.Dimensions[d]).Value;
            }

            ChannelCount = (int)channels;
            ChannelInner = inner;
            ChannelAxis = options.ChannelAxis;
        }

        private void AddDiagnostic(AnalysisSeverity severity, string code, string message) =>
            _diagnostics.Add(new AnalysisDiagnostic(severity, code, message, _tensor.Name));

        private static long? TryGetStaticElementCount(TensorShape? shape) =>
            TensorElementDecoder.TryGetStaticElementCount(shape);
    }
}
