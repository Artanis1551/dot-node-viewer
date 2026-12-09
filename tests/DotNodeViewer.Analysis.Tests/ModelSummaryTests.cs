using System.Text.Json;
using DotNodeViewer.Analysis.Serialization;
using DotNodeViewer.Analysis.Summary;
using DotNodeViewer.Analysis.Weights;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis.Tests;

/// <summary>
/// Unit and fixture tests for <see cref="ModelSummary"/> and <see cref="SubgraphSummary"/> verifying
/// zero-I/O structural summaries, consistency with <see cref="ModelWeightReport"/>, and AOT JSON serialization.
/// </summary>
public sealed class ModelSummaryTests
{
    [Test]
    [Arguments("onnx/if_subgraph.onnx")]
    [Arguments("onnx/tiny_cnn_dynamic_batch.onnx")]
    [Arguments("tflite/tiny_cnn_int8.tflite")]
    [Arguments("gguf/tiny_llm.gguf")]
    public async Task Compute_CommittedFixtures_MatchesWeightReportParameterAndByteTotals(string relativeFixture)
    {
        string path = ResolveFixturePath(relativeFixture);
        await using FileStream stream = File.OpenRead(path);
        ModelGraph graph = await ModelFormatRegistry.Default.ReadAsync(stream, new ModelReadOptions { FileName = Path.GetFileName(path) });

        ModelSummary summary = ModelSummary.Compute(graph);
        ModelWeightReport report = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(
            graph,
            ModelSource.FromFile(path),
            new WeightStatisticsOptions { Detail = StatisticsDetail.Summary, MaxDegreeOfParallelism = 1 });

        await Assert.That(summary.SubgraphCount).IsEqualTo(graph.Subgraphs.Count);
        await Assert.That(summary.Subgraphs.Count).IsEqualTo(graph.Subgraphs.Count);
        await Assert.That(summary.ParameterCount).IsEqualTo(report.ParameterCount);
        await Assert.That(summary.TotalWeightBytes).IsEqualTo(report.TotalWeightBytes);
        await Assert.That(summary.BytesByDataType.Count).IsEqualTo(report.BytesByDataType.Count);

        foreach ((string dtype, long bytes) in report.BytesByDataType)
        {
            await Assert.That(summary.BytesByDataType.TryGetValue(dtype, out long summaryBytes)).IsTrue();
            await Assert.That(summaryBytes).IsEqualTo(bytes);
        }

        string json = AnalysisJsonContext.Serialize(summary);
        using JsonDocument doc = JsonDocument.Parse(json);
        await Assert.That(doc.RootElement.GetProperty("formatId").GetString()).IsEqualTo(graph.Format.Id.Value);
        await Assert.That(doc.RootElement.GetProperty("parameterCount").GetInt64()).IsEqualTo(summary.ParameterCount);
        await Assert.That(doc.RootElement.GetProperty("totalWeightBytes").GetInt64()).IsEqualTo(summary.TotalWeightBytes);
    }

    [Test]
    public async Task Compute_QuantizedDynamicAndDelegateModels_ReportsFlagsAndBreakdown()
    {
        // 1. Dynamic batch ONNX
        string dynamicPath = ResolveFixturePath("onnx/tiny_cnn_dynamic_batch.onnx");
        await using (FileStream fs = File.OpenRead(dynamicPath))
        {
            ModelGraph dynamicGraph = await ModelFormatRegistry.Default.ReadAsync(fs, new ModelReadOptions { FileName = "tiny_cnn_dynamic_batch.onnx" });
            ModelSummary dynamicSummary = ModelSummary.Compute(dynamicGraph);
            await Assert.That(dynamicSummary.HasDynamicShapes).IsTrue();
            await Assert.That(dynamicSummary.TotalNodeCount).IsGreaterThan(0);
            await Assert.That(dynamicSummary.OperatorCategoryCounts.Count).IsGreaterThan(0);
        }

        // 2. Quantized TFLite
        string tflitePath = ResolveFixturePath("tflite/tiny_cnn_int8.tflite");
        await using (FileStream fs = File.OpenRead(tflitePath))
        {
            ModelGraph tfliteGraph = await ModelFormatRegistry.Default.ReadAsync(fs, new ModelReadOptions { FileName = "tiny_cnn_int8.tflite" });
            ModelSummary tfliteSummary = ModelSummary.Compute(tfliteGraph);
            await Assert.That(tfliteSummary.IsQuantized).IsTrue();
            await Assert.That(tfliteSummary.QuantizedTensorCount).IsGreaterThan(0);
            await Assert.That(tfliteSummary.HasBlockQuantization).IsFalse();
        }

        // 3. Block-quantized GGUF
        string ggufPath = ResolveFixturePath("gguf/tiny_llm.gguf");
        await using (FileStream fs = File.OpenRead(ggufPath))
        {
            ModelGraph ggufGraph = await ModelFormatRegistry.Default.ReadAsync(fs, new ModelReadOptions { FileName = "tiny_llm.gguf" });
            ModelSummary ggufSummary = ModelSummary.Compute(ggufGraph);
            await Assert.That(ggufSummary.IsQuantized).IsTrue();
            await Assert.That(ggufSummary.HasBlockQuantization).IsTrue();
            await Assert.That(ggufSummary.BlockQuantizedTensorCount).IsGreaterThan(0);
        }

        // 4. Delegate ExecuTorch XNNPACK
        string ptePath = ResolveFixturePath("executorch/tiny_cnn_xnnpack.pte");
        await using (FileStream fs = File.OpenRead(ptePath))
        {
            ModelGraph pteGraph = await ModelFormatRegistry.Default.ReadAsync(fs, new ModelReadOptions { FileName = "tiny_cnn_xnnpack.pte" });
            ModelSummary pteSummary = ModelSummary.Compute(pteGraph);
            await Assert.That(pteSummary.DetectedDelegates).Contains("XNNPACK");
        }
    }

    [Test]
    public async Task SerializeSubgraphSummary_ProducesValidAotJson()
    {
        Subgraph sub = new("main", [], [], [], []);
        SubgraphSummary summary = SubgraphSummary.Compute(sub);

        string json = AnalysisJsonContext.Serialize(summary);
        using JsonDocument doc = JsonDocument.Parse(json);
        await Assert.That(doc.RootElement.GetProperty("subgraphName").GetString()).IsEqualTo("main");
        await Assert.That(doc.RootElement.GetProperty("nodeCount").GetInt32()).IsEqualTo(0);
    }

    private static string ResolveFixturePath(string relative)
    {
        string? dir = AppContext.BaseDirectory;
        while (!string.IsNullOrEmpty(dir) && !File.Exists(Path.Combine(dir, "dot-node-viewer.sln")))
        {
            dir = Path.GetDirectoryName(dir);
        }

        if (string.IsNullOrEmpty(dir))
        {
            throw new DirectoryNotFoundException("Could not locate repository root containing dot-node-viewer.sln.");
        }

        return Path.Combine(dir, "tests", "DotNodeViewer.Core.Tests", "Fixtures", relative);
    }
}
