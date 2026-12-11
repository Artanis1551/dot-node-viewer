using System.IO.Compression;
using System.Text.Json;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Formats.Keras;
using DotNodeViewer.Core.Ir;
using DotNodeViewer.Core.Tests.Harness;

namespace DotNodeViewer.Core.Tests.Formats;

/// <summary>
/// Verifies Keras activation shape inference against shapes reported by Keras itself
/// (<c>layerOutputShapes</c> in each <c>*.truth.json</c>, produced by <c>tools/model-gen/tf/gen_keras_shapes.py</c>),
/// plus edge cases that need hand-built configurations.
/// </summary>
public sealed class KerasShapeInferenceTests
{
    private const string UnsupportedCode = "DNV_KERAS_SHAPE_UNSUPPORTED";

    private static string FixturePath(string fileName) =>
        Path.Combine(ModelFixtureLoader.TestProjectDirectory, "Fixtures", "keras", fileName);

    private static string Display(JsonElement shape) =>
        "[" + string.Join(", ", shape.EnumerateArray().Select(d => d.ValueKind == JsonValueKind.String ? d.GetString() : d.GetInt64().ToString(System.Globalization.CultureInfo.InvariantCulture))) + "]";

    [Test]
    [Arguments("tiny_sequential", "keras")]
    [Arguments("tiny_functional_residual", "keras")]
    [Arguments("tiny_cnn_legacy", "h5")]
    [Arguments("shape_zoo_cnn", "keras")]
    [Arguments("shape_zoo_dynamic", "keras")]
    [Arguments("shape_zoo_sequence", "keras")]
    public async Task ReadAsync_EveryLayerOutputShape_MatchesKerasGroundTruth(string name, string extension)
    {
        await using FileStream stream = File.OpenRead(FixturePath($"{name}.{extension}"));
        ModelGraph graph = await KerasFormatReader.Instance.ReadAsync(stream);
        Subgraph subgraph = graph.PrimarySubgraph!;

        using JsonDocument truth = JsonDocument.Parse(await File.ReadAllTextAsync(FixturePath($"{name}.truth.json")));
        JsonElement primary = truth.RootElement.GetProperty("primarySubgraph");
        HashSet<string> unsupported = truth.RootElement.TryGetProperty("unsupportedShapeLayerClasses", out JsonElement list)
            ? [.. list.EnumerateArray().Select(e => e.GetString()!)]
            : [];

        Dictionary<string, string> classByLayer = subgraph.Nodes.ToDictionary(n => n.Name, n => n.Operator.Name, StringComparer.Ordinal);
        Dictionary<string, TensorEdge> tensors = subgraph.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);

        int checkedLayers = 0;
        foreach (JsonProperty layer in primary.GetProperty("layerOutputShapes").EnumerateObject())
        {
            await Assert.That(tensors.TryGetValue($"{layer.Name}:0", out TensorEdge? edge)).IsTrue();

            bool isUnsupported = classByLayer.TryGetValue(layer.Name, out string? layerClass) && unsupported.Contains(layerClass);
            if (isUnsupported)
            {
                await Assert.That(edge!.Descriptor.Shape).IsNull();
            }
            else
            {
                await Assert.That(edge!.Descriptor.Shape?.ToDisplayString()).IsEqualTo(Display(layer.Value));
            }

            checkedLayers++;
        }

        await Assert.That(checkedLayers).IsEqualTo(primary.GetProperty("layerOutputShapes").EnumerateObject().Count());
        await Assert.That(checkedLayers).IsGreaterThan(1);
    }

    [Test]
    public async Task ReadAsync_UnsupportedLayerClass_ReportsOneInfoDiagnosticAndKeepsShapeUnknown()
    {
        await using FileStream stream = File.OpenRead(FixturePath("shape_zoo_sequence.keras"));
        ModelGraph graph = await KerasFormatReader.Instance.ReadAsync(stream);

        ParseDiagnostic[] diagnostics = [.. graph.Diagnostics.Where(d => d.Code == UnsupportedCode)];
        await Assert.That(diagnostics.Length).IsEqualTo(1);
        await Assert.That(diagnostics[0].Severity).IsEqualTo(DiagnosticSeverity.Info);
        await Assert.That(diagnostics[0].Message).Contains("Cropping1D");

        TensorEdge crop = graph.PrimarySubgraph!.Tensors.First(t => t.Name == "crop1d:0");
        await Assert.That(crop.Descriptor.Shape).IsNull();

        await using FileStream supported = File.OpenRead(FixturePath("shape_zoo_dynamic.keras"));
        ModelGraph dynamicGraph = await KerasFormatReader.Instance.ReadAsync(supported);
        await Assert.That(dynamicGraph.Diagnostics.Any(d => d.Code == UnsupportedCode)).IsFalse();
    }

    [Test]
    public async Task ReadAsync_DynamicSpatialDimensions_PropagateAsUnknownNotAsScalar()
    {
        await using FileStream stream = File.OpenRead(FixturePath("shape_zoo_dynamic.keras"));
        ModelGraph graph = await KerasFormatReader.Instance.ReadAsync(stream);
        Dictionary<string, TensorEdge> tensors = graph.PrimarySubgraph!.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);

        await Assert.That(tensors["conv_same:0"].Descriptor.Shape!.ToDisplayString()).IsEqualTo("[?, ?, ?, 4]");
        await Assert.That(tensors["gap:0"].Descriptor.Shape!.ToDisplayString()).IsEqualTo("[?, 4]");
        await Assert.That(tensors["head:0"].Descriptor.Shape!.IsScalar).IsFalse();
    }

    [Test]
    public async Task ReadAsync_LegacyFirstLayerBatchInputShape_SeedsInferenceWithoutInputLayer()
    {
        const string config = """
            {
              "class_name": "Sequential",
              "config": {
                "name": "legacy",
                "layers": [
                  { "class_name": "Dense", "config": { "name": "dense_a", "units": 5, "batch_input_shape": [null, 7] } },
                  { "class_name": "Dense", "config": { "name": "dense_b", "units": 3 } }
                ]
              }
            }
            """;

        ModelGraph graph = await ReadConfigAsync(config);
        Dictionary<string, TensorEdge> tensors = graph.PrimarySubgraph!.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);

        await Assert.That(tensors["dense_a:0"].Descriptor.Shape!.ToDisplayString()).IsEqualTo("[?, 5]");
        await Assert.That(tensors["dense_b:0"].Descriptor.Shape!.ToDisplayString()).IsEqualTo("[?, 3]");
    }

    [Test]
    public async Task ReadAsync_UnknownUpstreamShape_StaysNullUntilLayerRecordsItsOwnInputShape()
    {
        const string config = """
            {
              "class_name": "Sequential",
              "config": {
                "name": "recovering",
                "layers": [
                  { "class_name": "InputLayer", "config": { "name": "in", "batch_shape": [null, 4] } },
                  { "class_name": "MyCustomLayer", "config": { "name": "custom" } },
                  { "class_name": "Dense", "config": { "name": "dense_blind", "units": 6 } },
                  { "class_name": "Dense", "config": { "name": "dense_recorded", "units": 3 }, "build_config": { "input_shape": [null, 6] } }
                ]
              }
            }
            """;

        ModelGraph graph = await ReadConfigAsync(config);
        Dictionary<string, TensorEdge> tensors = graph.PrimarySubgraph!.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);

        await Assert.That(tensors["custom:0"].Descriptor.Shape).IsNull();
        await Assert.That(tensors["dense_blind:0"].Descriptor.Shape).IsNull();
        await Assert.That(tensors["dense_recorded:0"].Descriptor.Shape!.ToDisplayString()).IsEqualTo("[?, 3]");
        await Assert.That(graph.Diagnostics.Count(d => d.Code == UnsupportedCode)).IsEqualTo(1);
    }

    private static async Task<ModelGraph> ReadConfigAsync(string configJson)
    {
        using MemoryStream ms = new();
        using (ZipArchive archive = new(ms, ZipArchiveMode.Create, leaveOpen: true))
        {
            WriteEntry(archive, "metadata.json", "{\"keras_version\": \"3.8.0\"}");
            WriteEntry(archive, "config.json", configJson);
        }

        ms.Position = 0;
        return await KerasFormatReader.Instance.ReadAsync(ms);
    }

    private static void WriteEntry(ZipArchive archive, string name, string content)
    {
        ZipArchiveEntry entry = archive.CreateEntry(name, CompressionLevel.NoCompression);
        using Stream s = entry.Open();
        s.Write(System.Text.Encoding.UTF8.GetBytes(content));
    }
}
