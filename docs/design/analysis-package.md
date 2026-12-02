# Design: `DotNodeViewer.Analysis`

- **Status:** Accepted (see [ADR 0010](../adr/0010-analysis-package.md))
- **Epic:** [#34](https://github.com/Artanis1551/dot-node-viewer/issues/34)
- **First stage:** [S14](../roadmap/stages/S14-analysis-foundation-and-weight-statistics.md)

## 1. Purpose

Give ML engineers answers that a topology viewer cannot: *Are these weights healthy? What does this model cost? What changed between two files? Where will quantization hurt?* The package is UI-free so the same engine serves the CLI, CI, the Avalonia app and third-party tools.

## 2. Position in the solution

```mermaid
flowchart LR
  Core["DotNodeViewer.Core\n(IR + readers)"]
  Layout["DotNodeViewer.Layout"]
  Analysis["DotNodeViewer.Analysis\n(stats, cost, diff, lint)"]
  App["DotNodeViewer.App"]
  Cli["DotNodeViewer.Cli"]
  Core --> Layout --> App
  Core --> Analysis
  Analysis --> App
  Analysis --> Cli
  Core --> Cli
```

`Analysis` and `Layout` never reference each other. Features that combine them (heatmap coloring) live in `App`.

## 3. Core abstractions

```csharp
public interface IModelAnalyzer<TOptions, TResult>
{
    ValueTask<TResult> AnalyzeAsync(ModelGraph graph, ModelSource source, TOptions options,
        IProgress<AnalysisProgress>? progress, CancellationToken cancellationToken);
}

public interface IMetricProvider            // lets the UI color nodes/edges generically
{
    string Id { get; }                      // "weights.absmax", "cost.flops", ...
    MetricDescriptor Descriptor { get; }    // unit, scale hint (linear/log), higher-is-worse flag
    bool TryGetNodeValue(NodeId node, out double value);
}

public sealed record AnalysisProgress(string Stage, long ItemsDone, long ItemsTotal);
public sealed record AnalysisDiagnostic(DiagnosticSeverity Severity, string Code, string Message, string? TensorName);
```

`ModelSource` wraps how to re-open the model stream (file path, or a stream factory) so analyzers can seek to `TensorDataSlice` ranges and, once W09 lands, external shards via the same resolver used by Core.

Namespaces: `DotNodeViewer.Analysis` (abstractions), `.Weights`, `.Cost`, `.Diff`, `.Quantization`, `.Lint`, `.Serialization` (source-generated JSON context).

## 4. Weight statistics (first feature)

### 4.1 Result model

```csharp
public sealed record TensorStatistics(
    string TensorName, DataType DataType, TensorShape Shape,
    long ElementCount, long SampledCount, bool IsExact,
    double Min, double Max, double Mean, double StdDev, double AbsMax,
    long ZeroCount, long NaNCount, long PositiveInfCount, long NegativeInfCount,
    double Sparsity,                       // ZeroCount / finite count
    double Kurtosis, double OutlierRatio,  // |x - mean| > 6σ
    long DistinctValueCount,               // capped; flags quantized-looking data
    double EffectiveBitWidth,              // ceil(log2(distinct)) when distinct <= cap
    Histogram Histogram,                   // 256 bins linear + 64 bins log2(|x|)
    PercentileSketch Percentiles,          // p0.1 p1 p5 p25 p50 p75 p95 p99 p99.9
    ChannelRanges? PerChannel,             // min/max/absmax per axis for 2D+ tensors
    IReadOnlyList<HealthFlag> Flags,       // AllZero, HasNaN, HasInf, HighSparsity, HeavyTailed, ConstantValue, QuantizedLooking
    IReadOnlyList<AnalysisDiagnostic> Diagnostics);
```

### 4.2 Algorithm

- **Single streaming pass** per tensor: chunks of 64 KiB–1 MiB from `ArrayPool<byte>`; decode to `double` in a pooled scratch span via `ElementDecoder` (one decoder per `DataType` + `TensorDataEncoding`; FP16/BF16/FP8/INT4 decoded manually; packed/varint decoded incrementally).
- **Moments**: Welford/Chan parallel-combine for mean/variance; running 3rd/4th central moments for kurtosis. Exact by construction, mergeable across chunks and threads.
- **Histogram**: range is unknown until the pass ends. Pass 1 collects min/max with a coarse log2 histogram; a second bounded pass (only if the tensor ≤ configurable limit or user requests exactness) fills the linear histogram. For huge tensors, a fixed-range-adaptive histogram (rebinning when range grows) is used in one pass.
- **Percentiles**: mergeable quantile sketch (t-digest-style, small fixed memory). Reported as approximate with a documented error bound.
- **Distinct values**: bounded `HashSet`-like open-addressing table (cap, default 4096). Exceeding the cap sets `DistinctValueCount = cap+`, clearing `QuantizedLooking`.
- **Per-channel** ranges: computed when the shape is ≥ 2D and a channel axis is known/selectable (default axis 0; Conv: output channel; Gemm: configurable). Memory O(channels).
- **Sampling**: if `ElementCount > SampleThreshold` and `Mode == Auto`, read evenly strided blocks (not elements) to keep I/O sequential-friendly. `IsExact = false`, `SampledCount` recorded.
- **Parallelism**: tensors are independent; analyzer processes up to `MaxDegreeOfParallelism` tensors concurrently (default `min(4, cores)`; 1 on WASM). Each tensor opens its own read-only stream.
- **Unsupported**: `Complex*`, `String`, `Resource`, `Variant`, `EthosUCompressedWeights` and block-quantized encodings not yet decodable yield a diagnostic and no stats (block-quant decoding comes with the quantization audit issue [#41](https://github.com/Artanis1551/dot-node-viewer/issues/41)).

### 4.3 Whole-model result

`ModelWeightReport` contains `IReadOnlyList<TensorStatistics>`, aggregate totals (parameter count, bytes by dtype, global flag counts) and implements `IMetricProvider` for several metrics (`weights.absmax`, `weights.sparsity`, `weights.std`, `weights.nan_count`, `weights.bytes`). Tensors are mapped to nodes through `TensorEdge`/node initializer relationships already present in the IR.

### 4.4 Performance budget

- Throughput target: ≥ 1 GB/s for FP32/FP16 raw on a desktop SSD (decode-bound, vectorized with `System.Numerics.Vector<T>` / `Half` intrinsics where available).
- Memory: O(chunk size + histogram + sketch + channels) per tensor concurrent worker; never O(tensor).
- Cancellation checked per chunk.

## 5. Planned later features (design constraints only)

| Feature | Issue | Constraint it places on the design |
|---|---|---|
| Cost/memory profile | [#39](https://github.com/Artanis1551/dot-node-viewer/issues/39) | Needs shape inference; user-supplied symbolic bindings; coverage report |
| Model diff | [#40](https://github.com/Artanis1551/dot-node-viewer/issues/40) | Reuses `ElementDecoder` for paired streaming reads of two models |
| Quantization audit | [#41](https://github.com/Artanis1551/dot-node-viewer/issues/41) | Adds per-format dequantizers to `ElementDecoder` registry |
| Lint | [#42](https://github.com/Artanis1551/dot-node-viewer/issues/42) | `ILintRule` registered explicitly (no reflection) |
| Heatmap | [#38](https://github.com/Artanis1551/dot-node-viewer/issues/38) | Consumes `IMetricProvider` only |
| Activations | [#46](https://github.com/Artanis1551/dot-node-viewer/issues/46) | Separate package + ADR (runtime dependency) |

## 6. Testing strategy

- **Ground truth:** `tools/model-gen/stats/gen_stats_truth.py` (NumPy, pinned requirements) generates deterministic tensors across dtypes and distributions (normal, heavy-tailed, sparse, constant, NaN/Inf-laced, INT8-quantized) into small committed ONNX/safetensors-like fixtures plus `*.truth.json`. Tests compare with tolerances (exact for counts/min/max, 1e-9 relative for moments in float64, documented error bound for percentiles).
- **Unit:** decoders (every supported dtype, endianness, boundary values, FP16 subnormals), Welford merge associativity, sketch accuracy, histogram rebinning.
- **Allocation test:** run the analyzer over a large synthetic tensor and assert allocated bytes stay below a small constant (via `GC.GetAllocatedBytesForCurrentThread`).
- **Cancellation/progress tests**, **AOT publish** of Cli with Analysis, **JSON golden** for CLI output.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Multi-GB tensors on WASM | Sampling mode default in Browser, concurrency 1, explicit memory cap option |
| Block-quantized formats (GGUF) | Diagnostics now; dequantizers in the quantization issue |
| Percentile/histogram correctness | Independent NumPy truth, documented bounds |
| Scope creep into UI | UI is a separate stage ([#37](https://github.com/Artanis1551/dot-node-viewer/issues/37)); Analysis stays UI-free |
