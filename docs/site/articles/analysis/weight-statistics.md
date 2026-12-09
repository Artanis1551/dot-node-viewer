# Weight Statistics (`DotNodeViewer.Analysis`)

`DotNodeViewer.Analysis` is a UI-free, NativeAOT-compatible library built directly on `DotNodeViewer.Core` (**ADR 0010**). It computes per-tensor weight statistics by streaming raw payloads through `TensorDataLoader` in bounded chunks—without loading full tensors into memory.

---

## How-To: Inspect Weight Health from C#

```csharp
using DotNodeViewer.Analysis;
using DotNodeViewer.Analysis.Serialization;
using DotNodeViewer.Analysis.Weights;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

string path = "model.onnx";
ModelGraph graph;
await using (FileStream fs = File.OpenRead(path))
{
    graph = await ModelFormatRegistry.Default.ReadAsync(fs, new ModelReadOptions { FileName = Path.GetFileName(path) });
}

ModelWeightReport report = await WeightStatisticsAnalyzer.Default.AnalyzeAsync(
    graph,
    ModelSource.FromFile(path),
    new WeightStatisticsOptions
    {
        Detail = StatisticsDetail.Full,
        SampleBudgetElements = 1_000_000, // optional for multi-GB checkpoints
    });

foreach (TensorStatistics t in report.Tensors)
{
    Console.WriteLine($"{t.TensorName}: mean={t.Mean:G4}, std={t.StdDev:G4}, absmax={t.AbsMax:G4}, flags=[{string.Join(',', t.Flags)}]");
}

string json = AnalysisJsonContext.Serialize(report);
```

---

## How-To: Inspect Weight Health from the CLI

```bash
# Sorted table of heaviest outlier layers
dot-node-viewer stats model.onnx --sort absmax --top 15

# Filter tensors and emit JSON for CI scripts
dot-node-viewer stats model.onnx --tensor "*weight*" --json --no-progress

# Export CSV for notebooks / pandas
dot-node-viewer stats model.onnx --csv --sort sparsity > weights.csv

# Fast sampled pass for large checkpoints
dot-node-viewer stats large.onnx --sample 500000 --summary
```

---

## Reference: Metrics, Flags & Diagnostics

### Per-Tensor Metrics (`TensorStatistics`)

| Field | Description |
|---|---|
| `Min`, `Max`, `AbsMax` | Exact range of finite elements. |
| `Mean`, `StdDev` | Population mean and standard deviation (Pébay pairwise merge). |
| `ZeroCount`, `Sparsity` | Exact count and fraction of zero elements. |
| `NaNCount`, `PositiveInfinityCount`, `NegativeInfinityCount` | Non-finite element counts. |
| `ExcessKurtosis` | Population excess kurtosis (`0` for a normal distribution). |
| `OutlierRatio` | Fraction of finite values with `|x - mean| > OutlierSigma * std` (default `6σ`, `StatisticsDetail.Full` only). |
| `DistinctValueCount`, `EffectiveBitWidth` | Distinct finite count (capped at `DistinctValueCap`, default `4096`) and `ceil(log2(distinct))`. |
| `Histogram` | 256-bin linear histogram matching `numpy.histogram` (`StatisticsDetail.Full` only). |
| `MagnitudeHistogram` | 64-bin `floor(log2(|x|))` histogram starting at exponent `-40`. |
| `Percentiles` | Approximate `p0.1, p1, p5, p25, p50, p75, p95, p99, p99.9` (relative error `<= 2^-7 ≈ 0.8%`). |
| `PerChannel` | Per-channel `Min`, `Max`, and `AbsMax` along `ChannelAxis` (default axis `0`) for rank `>= 2` tensors. |

### Health Indicators (`WeightHealthIndicator`)

| Indicator | Condition |
|---|---|
| `AllZero` | Every sampled element is `0`. |
| `HasNaN` | At least one `NaN` element. |
| `HasInfinity` | At least one `+Inf` or `-Inf` element. |
| `HighSparsity` | `Sparsity >= HighSparsityThreshold` (default `0.5`). |
| `HeavyTailed` | `ExcessKurtosis > HeavyTailKurtosisThreshold` (default `10.0`). |
| `ConstantValue` | All finite elements are identical (`FiniteCount > 1`). |
| `QuantizedLooking` | Floating-point tensor with `2..256` distinct values over `> 256` elements. |

### Unsupported Inputs (`AnalysisDiagnostic`)

- **Single-tensor helper:** `WeightStatisticsAnalyzer.AnalyzeTensorAsync(tensor, stream, options)` streams a single `TensorEdge` from an already-open seekable `Stream` without disposing it, powered by the shared `DotNodeViewer.Core.Abstractions.TensorElementDecoder`.
- **Unsupported inputs:** Unsupported data types (`Complex64`, `Complex128`, `String`, `Resource`, `Variant`), compressed/block-quantized encodings (`EthosUCompressedWeights`, `GgmlQuantizedBlock`), and `ExternalTensorDataReference` shards do **not** throw. They produce `IsComputed = false` with an `AnalysisDiagnostic` (`UNSUPPORTED_DTYPE`, `UNSUPPORTED_ENCODING`, or `EXTERNAL_DATA_NOT_LOADED`).

### Node Metric Providers (`IMetricProvider`)

Call `report.CreateMetricProviders(graph)` to obtain UI-agnostic node metrics:
`weights.absmax`, `weights.std`, `weights.sparsity`, `weights.nonfinite_count`, and `weights.bytes`.

---

## Explanation: Streaming, Accuracy & Sampling

- **Bounded memory (`O(chunk)`):** Payloads are read in pooled `ChunkBytes` blocks (default `256 KiB`) from `ArrayPool<byte>.Shared` and decoded into pooled `double[]` spans. No full-tensor buffer is allocated.
- **Exact, chunk-invariant moments:** Each chunk computes local central moments and merges them using Pébay's (2008) associative pairwise update formulas, producing the same mean, standard deviation, and kurtosis regardless of chunk size.
- **Two-pass vs single-pass:** `StatisticsDetail.Summary` performs one pass (moments, counts, percentiles, log2 magnitude histogram, distinct values, per-channel ranges). `StatisticsDetail.Full` adds a second pass using the finalized range and moments to populate the exact 256-bin linear histogram and outlier ratio.
- **Block sampling:** When `SampleBudgetElements` is smaller than the tensor, evenly spaced blocks are read so disk I/O remains sequential-friendly; `IsExact` is set to `false` and a `SAMPLED` warning diagnostic is recorded.
