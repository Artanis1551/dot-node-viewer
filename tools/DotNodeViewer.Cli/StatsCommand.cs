using System.Globalization;
using System.Text;
using DotNodeViewer.Analysis;
using DotNodeViewer.Analysis.Serialization;
using DotNodeViewer.Analysis.Weights;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Cli;

/// <summary>
/// Implements the <c>stats</c> CLI command exposing <see cref="WeightStatisticsAnalyzer"/> as table, JSON, or CSV.
/// </summary>
internal static class StatsCommand
{
    public static async Task<int> ExecuteAsync(
        string filePath,
        string[] args,
        TextWriter stdout,
        TextWriter stderr,
        ModelFormatRegistry registry,
        CancellationToken cancellationToken)
    {
        string? tensorGlob = null;
        string? sortBy = null;
        int? top = null;
        long? sampleBudget = null;
        bool jsonOutput = false;
        bool csvOutput = false;
        bool summaryOnly = false;
        bool noProgress = false;

        for (int i = 2; i < args.Length; i++)
        {
            string arg = args[i];
            if (string.Equals(arg, "--json", StringComparison.OrdinalIgnoreCase))
            {
                jsonOutput = true;
            }
            else if (string.Equals(arg, "--csv", StringComparison.OrdinalIgnoreCase))
            {
                csvOutput = true;
            }
            else if (string.Equals(arg, "--summary", StringComparison.OrdinalIgnoreCase))
            {
                summaryOnly = true;
            }
            else if (string.Equals(arg, "--no-progress", StringComparison.OrdinalIgnoreCase))
            {
                noProgress = true;
            }
            else if (string.Equals(arg, "--tensor", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                tensorGlob = args[++i];
            }
            else if (string.Equals(arg, "--sort", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                sortBy = args[++i];
            }
            else if (string.Equals(arg, "--top", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                if (!int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsedTop) || parsedTop < 1)
                {
                    await stderr.WriteLineAsync("Error: --top must be a positive integer.").ConfigureAwait(false);
                    return 1;
                }

                top = parsedTop;
            }
            else if (string.Equals(arg, "--sample", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                if (!long.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out long parsedSample) || parsedSample < 1)
                {
                    await stderr.WriteLineAsync("Error: --sample must be a positive integer.").ConfigureAwait(false);
                    return 1;
                }

                sampleBudget = parsedSample;
            }
            else
            {
                await stderr.WriteLineAsync($"Error: Unknown or incomplete option '{arg}' for 'stats'.").ConfigureAwait(false);
                return 1;
            }
        }

        if (jsonOutput && csvOutput)
        {
            await stderr.WriteLineAsync("Error: Specify at most one of --json or --csv.").ConfigureAwait(false);
            return 1;
        }

        if (sortBy is not null && !IsSupportedSortKey(sortBy))
        {
            await stderr.WriteLineAsync(
                $"Error: Unknown --sort metric '{sortBy}'. Expected one of: name, elements, bytes, absmax, std, sparsity, kurtosis, outliers, nan.")
                .ConfigureAwait(false);
            return 1;
        }

        ModelGraph graph;
        await using (FileStream stream = new(filePath, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            graph = await registry.ReadAsync(
                stream,
                new ModelReadOptions { FileName = Path.GetFileName(filePath) },
                cancellationToken).ConfigureAwait(false);
        }

        WeightStatisticsOptions options = new()
        {
            TensorFilter = tensorGlob is null ? null : name => MatchesGlob(name, tensorGlob),
            SampleBudgetElements = sampleBudget,
            Detail = summaryOnly ? StatisticsDetail.Summary : StatisticsDetail.Full,
        };

        int lastPercent = -1;
        IProgress<AnalysisProgress>? progress = noProgress
            ? null
            : new ProgressCallback(p =>
            {
                int pct = (int)(p.Fraction * 100.0);
                if (pct >= lastPercent + 10 || (pct == 100 && lastPercent != 100))
                {
                    lastPercent = pct;
                    stderr.WriteLine($"[stats] {pct,3}% ({p.ItemsDone:N0}/{p.ItemsTotal:N0} bytes)");
                }
            });

        ModelWeightReport report = await WeightStatisticsAnalyzer.Default
            .AnalyzeAsync(graph, ModelSource.FromFile(filePath), options, progress, cancellationToken)
            .ConfigureAwait(false);

        IReadOnlyList<TensorStatistics> selected = ApplySortAndTop(report.Tensors, sortBy, top);

        if (jsonOutput)
        {
            ModelWeightReport outputReport = ReferenceEquals(selected, report.Tensors)
                ? report
                : report with { Tensors = selected };
            await stdout.WriteLineAsync(AnalysisJsonContext.Serialize(outputReport)).ConfigureAwait(false);
            return 0;
        }

        if (csvOutput)
        {
            await WriteCsvAsync(stdout, selected).ConfigureAwait(false);
            return 0;
        }

        await WriteTableAsync(stdout, report, selected).ConfigureAwait(false);
        return 0;
    }

    private static bool IsSupportedSortKey(string key) =>
        key.ToLowerInvariant() is "name" or "elements" or "bytes" or "absmax" or "std" or "sparsity" or "kurtosis" or "outliers" or "nan";

    private static IReadOnlyList<TensorStatistics> ApplySortAndTop(
        IReadOnlyList<TensorStatistics> tensors,
        string? sortBy,
        int? top)
    {
        IEnumerable<TensorStatistics> query = tensors;
        if (sortBy is not null)
        {
            query = sortBy.ToLowerInvariant() switch
            {
                "name" => query.OrderBy(t => t.TensorName, StringComparer.Ordinal),
                "elements" => query.OrderByDescending(t => t.ElementCount),
                "bytes" => query.OrderByDescending(t => t.ByteLength),
                "absmax" => query.OrderByDescending(t => t.AbsMax ?? double.NegativeInfinity),
                "std" => query.OrderByDescending(t => t.StdDev ?? double.NegativeInfinity),
                "sparsity" => query.OrderByDescending(t => t.Sparsity),
                "kurtosis" => query.OrderByDescending(t => t.ExcessKurtosis ?? double.NegativeInfinity),
                "outliers" => query.OrderByDescending(t => t.OutlierRatio ?? double.NegativeInfinity),
                "nan" => query.OrderByDescending(t => t.NaNCount + t.PositiveInfinityCount + t.NegativeInfinityCount),
                _ => query,
            };
        }

        if (top is { } limit)
        {
            query = query.Take(limit);
        }

        return sortBy is null && top is null ? tensors : query.ToArray();
    }

    private static async Task WriteTableAsync(
        TextWriter stdout,
        ModelWeightReport report,
        IReadOnlyList<TensorStatistics> rows)
    {
        await stdout.WriteLineAsync(
            $"Model: {report.ModelName} | Tensors: {report.Tensors.Count} | Parameters: {report.ParameterCount:N0} | Bytes: {report.TotalWeightBytes:N0} | Exact: {report.IsExact}")
            .ConfigureAwait(false);
        await stdout.WriteLineAsync().ConfigureAwait(false);

        await stdout.WriteLineAsync(string.Format(
            CultureInfo.InvariantCulture,
            "{0,-28} {1,-8} {2,-12} {3,10} {4,11} {5,11} {6,9} {7,8} {8}",
            "Tensor", "DType", "Shape", "Elements", "Mean", "Std", "AbsMax", "Sparse", "Flags"))
            .ConfigureAwait(false);
        await stdout.WriteLineAsync(new string('-', 114)).ConfigureAwait(false);

        foreach (TensorStatistics t in rows)
        {
            string name = t.TensorName.Length > 28 ? string.Concat(t.TensorName.AsSpan(0, 25), "...") : t.TensorName;
            string flags = t.Flags.Count == 0 ? "-" : string.Join(",", t.Flags);
            string mean = FormatMetric(t.Mean);
            string std = FormatMetric(t.StdDev);
            string absMax = FormatMetric(t.AbsMax);
            string sparse = t.IsComputed ? string.Create(CultureInfo.InvariantCulture, $"{t.Sparsity * 100.0:F1}%") : "n/a";

            await stdout.WriteLineAsync(string.Format(
                CultureInfo.InvariantCulture,
                "{0,-28} {1,-8} {2,-12} {3,10} {4,11} {5,11} {6,9} {7,8} {8}",
                name,
                t.DataType,
                t.Shape,
                t.ElementCount,
                mean,
                std,
                absMax,
                sparse,
                flags)).ConfigureAwait(false);
        }

        if (report.Diagnostics.Count > 0)
        {
            await stdout.WriteLineAsync().ConfigureAwait(false);
            await stdout.WriteLineAsync($"Diagnostics ({report.Diagnostics.Count}):").ConfigureAwait(false);
            foreach (AnalysisDiagnostic d in report.Diagnostics)
            {
                await stdout.WriteLineAsync($"  [{d.Severity}] {d.Code} ({d.TensorName ?? "model"}): {d.Message}").ConfigureAwait(false);
            }
        }
    }

    private static async Task WriteCsvAsync(TextWriter stdout, IReadOnlyList<TensorStatistics> rows)
    {
        await stdout.WriteLineAsync(
            "subgraph,tensor,dtype,shape,elements,bytes,is_exact,min,max,mean,std,absmax,sparsity,excess_kurtosis,outlier_ratio,nan,inf,distinct,effective_bits,flags")
            .ConfigureAwait(false);

        foreach (TensorStatistics t in rows)
        {
            string line = string.Join(
                ',',
                EscapeCsv(t.SubgraphName),
                EscapeCsv(t.TensorName),
                t.DataType.ToString(),
                EscapeCsv(t.Shape),
                t.ElementCount.ToString(CultureInfo.InvariantCulture),
                t.ByteLength.ToString(CultureInfo.InvariantCulture),
                t.IsExact ? "true" : "false",
                FormatCsvDouble(t.Min),
                FormatCsvDouble(t.Max),
                FormatCsvDouble(t.Mean),
                FormatCsvDouble(t.StdDev),
                FormatCsvDouble(t.AbsMax),
                t.Sparsity.ToString("G9", CultureInfo.InvariantCulture),
                FormatCsvDouble(t.ExcessKurtosis),
                FormatCsvDouble(t.OutlierRatio),
                t.NaNCount.ToString(CultureInfo.InvariantCulture),
                (t.PositiveInfinityCount + t.NegativeInfinityCount).ToString(CultureInfo.InvariantCulture),
                t.DistinctValueCount.ToString(CultureInfo.InvariantCulture),
                t.EffectiveBitWidth?.ToString(CultureInfo.InvariantCulture) ?? string.Empty,
                EscapeCsv(string.Join(';', t.Flags)));
            await stdout.WriteLineAsync(line).ConfigureAwait(false);
        }
    }

    private static string FormatMetric(double? value) =>
        value is { } v ? v.ToString("G4", CultureInfo.InvariantCulture) : "n/a";

    private static string FormatCsvDouble(double? value) =>
        value is { } v ? v.ToString("G9", CultureInfo.InvariantCulture) : string.Empty;

    private static string EscapeCsv(string value)
    {
        if (!value.Contains(',', StringComparison.Ordinal)
            && !value.Contains('"', StringComparison.Ordinal)
            && !value.Contains('\n', StringComparison.Ordinal)
            && !value.Contains('\r', StringComparison.Ordinal))
        {
            return value;
        }

        StringBuilder sb = new(value.Length + 4);
        sb.Append('"');
        foreach (char c in value)
        {
            if (c == '"')
            {
                sb.Append("\"\"");
            }
            else
            {
                sb.Append(c);
            }
        }

        sb.Append('"');
        return sb.ToString();
    }

    internal static bool MatchesGlob(string text, string pattern)
    {
        int ti = 0;
        int pi = 0;
        int starPi = -1;
        int starTi = 0;

        while (ti < text.Length)
        {
            if (pi < pattern.Length && (pattern[pi] == '?' || char.ToUpperInvariant(pattern[pi]) == char.ToUpperInvariant(text[ti])))
            {
                ti++;
                pi++;
            }
            else if (pi < pattern.Length && pattern[pi] == '*')
            {
                starPi = pi++;
                starTi = ti;
            }
            else if (starPi >= 0)
            {
                pi = starPi + 1;
                ti = ++starTi;
            }
            else
            {
                return false;
            }
        }

        while (pi < pattern.Length && pattern[pi] == '*')
        {
            pi++;
        }

        return pi == pattern.Length;
    }

    private sealed class ProgressCallback(Action<AnalysisProgress> onReport) : IProgress<AnalysisProgress>
    {
        public void Report(AnalysisProgress value) => onReport(value);
    }
}
