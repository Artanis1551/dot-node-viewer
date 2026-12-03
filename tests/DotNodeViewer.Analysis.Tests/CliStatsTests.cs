using System.Text.Json;
using DotNodeViewer.Cli;

namespace DotNodeViewer.Analysis.Tests;

/// <summary>
/// Integration tests for the <c>stats</c> CLI command (issue #36).
/// </summary>
public sealed class CliStatsTests
{
    private static string StatsFixturePath => Path.Combine(AppContext.BaseDirectory, "Fixtures", "stats_suite.onnx");

    [Test]
    public async Task CliStats_DefaultTableOutput_SucceedsAndIncludesSummaryAndFlags()
    {
        using StringWriter stdout = new();
        using StringWriter stderr = new();

        int exit = await Program.RunAsync(["stats", StatsFixturePath, "--sort", "absmax", "--top", "3", "--no-progress"], stdout, stderr);

        await Assert.That(exit).IsEqualTo(0);
        string output = stdout.ToString();
        await Assert.That(output).Contains("Model: stats_suite.onnx");
        await Assert.That(output).Contains("w_heavy_tail_f32");
        await Assert.That(output).Contains("HeavyTailed");
    }

    [Test]
    public async Task CliStats_JsonOutputWithTensorFilter_ProducesValidSchema()
    {
        using StringWriter stdout = new();
        using StringWriter stderr = new();

        int exit = await Program.RunAsync(["stats", StatsFixturePath, "--tensor", "*nan*", "--json", "--no-progress"], stdout, stderr);

        await Assert.That(exit).IsEqualTo(0);
        using JsonDocument doc = JsonDocument.Parse(stdout.ToString());
        JsonElement tensors = doc.RootElement.GetProperty("tensors");
        await Assert.That(tensors.GetArrayLength()).IsEqualTo(1);
        await Assert.That(tensors[0].GetProperty("tensorName").GetString()).IsEqualTo("w_nan_inf_f32");
        await Assert.That(tensors[0].GetProperty("nanCount").GetInt64()).IsEqualTo(2);
    }

    [Test]
    public async Task CliStats_CsvOutput_HasExpectedHeaderAndRows()
    {
        using StringWriter stdout = new();
        using StringWriter stderr = new();

        int exit = await Program.RunAsync(["stats", StatsFixturePath, "--csv", "--sort", "name", "--no-progress"], stdout, stderr);

        await Assert.That(exit).IsEqualTo(0);
        string[] lines = stdout.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        await Assert.That(lines[0]).StartsWith("subgraph,tensor,dtype,shape,elements,bytes,is_exact,");
        await Assert.That(lines.Length).IsEqualTo(12); // header + 11 tensors
    }

    [Test]
    public async Task CliStats_InvalidOptions_ReturnNonZero()
    {
        using StringWriter stdout = new();
        using StringWriter stderr = new();

        int exitBoth = await Program.RunAsync(["stats", StatsFixturePath, "--json", "--csv"], stdout, stderr);
        await Assert.That(exitBoth).IsEqualTo(1);

        int exitBadSort = await Program.RunAsync(["stats", StatsFixturePath, "--sort", "bogus"], stdout, stderr);
        await Assert.That(exitBadSort).IsEqualTo(1);
    }
}
