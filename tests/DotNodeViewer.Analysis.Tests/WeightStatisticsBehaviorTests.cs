using System.Buffers.Binary;
using System.Text.Json;
using DotNodeViewer.Analysis.Serialization;
using DotNodeViewer.Analysis.Weights;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Tests;

/// <summary>
/// Verifies streaming memory bounds, chunk-size invariance, sampling, diagnostics, cancellation, progress,
/// metric providers, and AOT-safe JSON serialization of <see cref="WeightStatisticsAnalyzer"/>.
/// </summary>
public sealed class WeightStatisticsBehaviorTests
{
    [Test]
    public async Task AnalyzeAsync_LargeTensor_AllocatesOChunkNotOTensor()
    {
        // 8 MiB synthetic FP32 tensor (2,097,152 elements)
        const int elementCount = 2 * 1024 * 1024;
        byte[] payload = new byte[elementCount * 4];
        for (int i = 0; i < elementCount; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(i * 4, 4), (i % 17) - 8.0f);
        }

        ModelGraph graph = CreateSingleTensorGraph("big_w", DataType.Float32, [elementCount], new TensorDataSlice(0, payload.Length, DataType.Float32));
        ModelSource source = ModelSource.FromStreamFactory("big.bin", () => new MemoryStream(payload, writable: false));
        WeightStatisticsOptions options = new() { ChunkBytes = 64 * 1024, MaxDegreeOfParallelism = 1, Detail = StatisticsDetail.Full };

        // Warm up ArrayPool & JIT
        _ = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(graph, source, options);

        long before = GC.GetAllocatedBytesForCurrentThread();
        ModelWeightReport report = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(graph, source, options);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        await Assert.That(report.Tensors[0].ElementCount).IsEqualTo(elementCount);
        // Must be far smaller than the 8 MiB payload (O(chunk), not O(tensor)).
        await Assert.That(allocated).IsLessThan(512 * 1024);
    }

    [Test]
    public async Task AnalyzeAsync_DifferentChunkSizes_ProduceIdenticalMoments()
    {
        const int elementCount = 4096;
        byte[] payload = new byte[elementCount * 4];
        Random rng = new(42);
        for (int i = 0; i < elementCount; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(i * 4, 4), (float)(rng.NextDouble() * 10.0 - 5.0));
        }

        ModelGraph graph = CreateSingleTensorGraph("w", DataType.Float32, [elementCount], new TensorDataSlice(0, payload.Length, DataType.Float32));
        ModelSource source = ModelSource.FromStreamFactory("m.bin", () => new MemoryStream(payload, writable: false));

        ModelWeightReport small = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(graph, source, new WeightStatisticsOptions { ChunkBytes = 128, MaxDegreeOfParallelism = 1 });
        ModelWeightReport large = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(graph, source, new WeightStatisticsOptions { ChunkBytes = 64 * 1024, MaxDegreeOfParallelism = 1 });

        TensorStatistics a = small.Tensors[0];
        TensorStatistics b = large.Tensors[0];
        await Assert.That(a.Min).IsEqualTo(b.Min);
        await Assert.That(a.Max).IsEqualTo(b.Max);
        await Assert.That(Math.Abs(a.Mean!.Value - b.Mean!.Value)).IsLessThan(1e-12);
        await Assert.That(Math.Abs(a.StdDev!.Value - b.StdDev!.Value)).IsLessThan(1e-12);
        await Assert.That(Math.Abs(a.ExcessKurtosis!.Value - b.ExcessKurtosis!.Value)).IsLessThan(1e-9);
    }

    [Test]
    public async Task AnalyzeAsync_SampleBudget_FlagsInexactAndEmitsDiagnostic()
    {
        const int elementCount = 16_384;
        byte[] payload = new byte[elementCount * 4];
        for (int i = 0; i < elementCount; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(i * 4, 4), i * 0.001f);
        }

        ModelGraph graph = CreateSingleTensorGraph("w", DataType.Float32, [elementCount], new TensorDataSlice(0, payload.Length, DataType.Float32));
        ModelSource source = ModelSource.FromStreamFactory("m.bin", () => new MemoryStream(payload, writable: false));

        ModelWeightReport report = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(
            graph,
            source,
            new WeightStatisticsOptions { ChunkBytes = 1024, SampleBudgetElements = 1024, MaxDegreeOfParallelism = 1 });

        TensorStatistics stats = report.Tensors[0];
        await Assert.That(report.IsExact).IsFalse();
        await Assert.That(stats.IsExact).IsFalse();
        await Assert.That(stats.SampledCount).IsLessThan(elementCount);
        await Assert.That(stats.Diagnostics.Any(d => d.Code == "SAMPLED")).IsTrue();
    }

    [Test]
    public async Task AnalyzeAsync_UnsupportedInputs_ReportDiagnosticsWithoutThrowing()
    {
        TensorEdge[] tensors =
        [
            new("t_complex", new TensorDescriptor(DataType.Complex64, new TensorShape([new TensorDimension.Fixed(4)])), TensorKind.Initializer, new TensorDataSlice(0, 32, DataType.Complex64)),
            new("t_ggml", new TensorDescriptor(DataType.Int8, new TensorShape([new TensorDimension.Fixed(32)])), TensorKind.Initializer, new TensorDataSlice(0, 18, DataType.Int8, TensorDataEncoding.GgmlQuantizedBlock)),
            new("t_ext", new TensorDescriptor(DataType.Float32, new TensorShape([new TensorDimension.Fixed(8)])), TensorKind.Initializer, new ExternalTensorDataReference("weights.bin", 0, 32, DataType.Float32)),
        ];
        Subgraph sub = new("main", [], tensors, [], []);
        ModelGraph graph = new(new ModelFormatInfo(ModelFormatId.Onnx, "ONNX"), null, [sub], new Dictionary<string, string>(), []);
        ModelSource source = ModelSource.FromStreamFactory("u.bin", () => new MemoryStream(new byte[64], writable: false));

        ModelWeightReport report = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(graph, source, new WeightStatisticsOptions());

        await Assert.That(report.Tensors.Count).IsEqualTo(3);
        await Assert.That(report.Tensors.All(t => !t.IsComputed)).IsTrue();
        await Assert.That(report.Diagnostics.Any(d => d.Code == "UNSUPPORTED_DTYPE")).IsTrue();
        await Assert.That(report.Diagnostics.Any(d => d.Code == "UNSUPPORTED_ENCODING")).IsTrue();
        await Assert.That(report.Diagnostics.Any(d => d.Code == "EXTERNAL_DATA_NOT_LOADED")).IsTrue();
    }

    [Test]
    public async Task AnalyzeAsync_CancellationAndProgress_BehaveDeterministically()
    {
        byte[] payload = new byte[4096];
        ModelGraph graph = CreateSingleTensorGraph("w", DataType.Float32, [1024], new TensorDataSlice(0, payload.Length, DataType.Float32));
        ModelSource source = ModelSource.FromStreamFactory("p.bin", () => new MemoryStream(payload, writable: false));

        using CancellationTokenSource canceled = new();
        canceled.Cancel();
        await Assert.That(async () => await WeightStatisticsAnalyzer.Default.AnalyzeAsync(graph, source, new WeightStatisticsOptions(), cancellationToken: canceled.Token))
            .Throws<OperationCanceledException>();

        List<AnalysisProgress> events = [];
        IProgress<AnalysisProgress> progress = new SynchronousProgress(events.Add);
        _ = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(
            graph,
            source,
            new WeightStatisticsOptions { ChunkBytes = 512, MaxDegreeOfParallelism = 1 },
            progress);

        await Assert.That(events.Count).IsGreaterThan(1);
        for (int i = 1; i < events.Count; i++)
        {
            await Assert.That(events[i].ItemsDone).IsGreaterThanOrEqualTo(events[i - 1].ItemsDone);
        }

        await Assert.That(events[^1].ItemsDone).IsEqualTo(events[^1].ItemsTotal);
    }

    [Test]
    public async Task Report_MetricProvidersAndJsonSerialization_WorkEndToEnd()
    {
        byte[] payload = new byte[16];
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(0, 4), 0.0f);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(4, 4), -4.0f);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(8, 4), 2.0f);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(12, 4), 0.0f);

        ModelGraph graph = CreateSingleTensorGraph("w", DataType.Float32, [4], new TensorDataSlice(0, payload.Length, DataType.Float32));
        ModelSource source = ModelSource.FromStreamFactory("m.onnx", () => new MemoryStream(payload, writable: false));

        ModelWeightReport report = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(graph, source, new WeightStatisticsOptions());
        IReadOnlyList<IMetricProvider> providers = report.CreateMetricProviders(graph);
        await Assert.That(providers.Count).IsEqualTo(5);

        GraphNode node = graph.Subgraphs[0].Nodes[0];
        IMetricProvider absMax = providers.Single(p => p.Descriptor.Id == ModelWeightReport.AbsMaxMetricId);
        await Assert.That(absMax.TryGetNodeValue(node, out double absMaxVal)).IsTrue();
        await Assert.That(absMaxVal).IsEqualTo(4.0);

        IMetricProvider sparsity = providers.Single(p => p.Descriptor.Id == ModelWeightReport.SparsityMetricId);
        await Assert.That(sparsity.TryGetNodeValue(node, out double spVal)).IsTrue();
        await Assert.That(spVal).IsEqualTo(0.5);

        string json = AnalysisJsonContext.Serialize(report);
        using JsonDocument doc = JsonDocument.Parse(json);
        await Assert.That(doc.RootElement.GetProperty("modelName").GetString()).IsEqualTo("m.onnx");
        await Assert.That(doc.RootElement.GetProperty("parameterCount").GetInt64()).IsEqualTo(4);
    }

    private static ModelGraph CreateSingleTensorGraph(string name, DataType dtype, long[] dims, TensorDataSource data)
    {
        TensorShape shape = new(dims.Select(d => (TensorDimension)new TensorDimension.Fixed(d)).ToArray());
        TensorEdge edge = new(name, new TensorDescriptor(dtype, shape), TensorKind.Initializer, data);
        GraphNode node = new("n0", new OperatorInfo("Gemm", OperatorCategory.Layer, "ai.onnx"), [new NodePort("W", [edge])], [], []);
        Subgraph sub = new("main", [node], [edge], [], []);
        return new ModelGraph(new ModelFormatInfo(ModelFormatId.Onnx, "ONNX"), "test", [sub], new Dictionary<string, string>(), []);
    }

    private sealed class SynchronousProgress(Action<AnalysisProgress> onReport) : IProgress<AnalysisProgress>
    {
        public void Report(AnalysisProgress value) => onReport(value);
    }
}
