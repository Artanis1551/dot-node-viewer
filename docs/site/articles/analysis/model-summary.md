# Structural Model & Subgraph Summary (`DotNodeViewer.Analysis.Summary`)

`ModelSummary` and `SubgraphSummary` provide instant, **zero-I/O** structural summaries computed directly from a `ModelGraph` or `Subgraph` in memory—without opening weight streams or allocating tensor buffers (**ADR 0010**). Parameter counts and stored weight-byte totals use the same counting rules as [`WeightStatisticsAnalyzer`](weight-statistics.md) (`ModelWeightReport`).

---

## How-To: Compute Instant Model & Subgraph Summaries

```csharp
using DotNodeViewer.Analysis.Serialization;
using DotNodeViewer.Analysis.Summary;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

await using FileStream fs = File.OpenRead("model.onnx");
ModelGraph graph = await ModelFormatRegistry.Default.ReadAsync(
    fs,
    new ModelReadOptions { FileName = "model.onnx" });

// Compute model-wide and per-subgraph structural summaries with zero weight I/O:
ModelSummary summary = ModelSummary.Compute(graph);

Console.WriteLine($"Format: {summary.FormatDisplayName}");
Console.WriteLine($"Nodes: {summary.TotalNodeCount}, Parameters: {summary.ParameterCount:N0}, Weight bytes: {summary.TotalWeightBytes:N0}");
Console.WriteLine($"Quantized: {summary.IsQuantized} (block={summary.HasBlockQuantization}), Dynamic shapes: {summary.HasDynamicShapes}");

foreach ((string dtype, long bytes) in summary.BytesByDataType)
{
    Console.WriteLine($"  {dtype}: {bytes:N0} bytes");
}

// Serialize safely under NativeAOT / trimming:
string json = AnalysisJsonContext.Serialize(summary);
```

---

## Reference: `ModelSummary` & `SubgraphSummary`

### `ModelSummary` Fields

| Property | Type | Description |
|---|---|---|
| `FormatId`, `FormatDisplayName`, `Producer` | `string` / `string?` | Format metadata and producer framework string. |
| `SubgraphCount`, `Subgraphs` | `int`, `IReadOnlyList<SubgraphSummary>` | Per-subgraph summaries in model order. |
| `TotalNodeCount`, `TotalTensorCount` | `int` | Aggregated node and declared tensor counts across all subgraphs. |
| `WeightTensorCount`, `QuantizedTensorCount`, `BlockQuantizedTensorCount` | `int` | Distinct weight tensor count and quantization counts. |
| `ParameterCount`, `TotalWeightBytes` | `long` | Total weight/constant element count and payload byte size (consistent with `ModelWeightReport`). |
| `BytesByDataType` | `IReadOnlyDictionary<string, long>` | Weight payload bytes grouped by effective element `DataType`. |
| `OperatorCategoryCounts` | `IReadOnlyDictionary<OperatorCategory, int>` | Operator counts grouped by semantic `OperatorCategory`. |
| `HasDynamicShapes`, `IsQuantized`, `HasBlockQuantization` | `bool` | Structural indicators for dynamic/symbolic shapes and quantization. |
| `DetectedDelegates` | `IReadOnlyList<string>` | Distinct accelerator/runtime delegates detected (e.g., `XNNPACK`, `Ethos-U`). |

### `SubgraphSummary` Helpers

- `SubgraphSummary.Compute(Subgraph)` — summarizes a single `Subgraph`.
- `SubgraphSummary.IsQuantizedDataType(DataType)` — identifies integer/sub-byte quantized types (`Int4`, `UInt4`, `Int8`, `UInt8`, `QuantizedInt8`/`16`/`32`, `QuantizedUInt8`).
- `SubgraphSummary.IsQuantizedTensor(TensorDescriptor)` — returns `true` when `Quantization` metadata is attached or `IsQuantizedDataType` holds.

---

## Explanation: Relationship to `ModelWeightReport`

- **`ModelSummary` / `SubgraphSummary`:** Synchronous, topology-only (`O(nodes + tensors)`), requires no `ModelSource` or stream access, and provides subgraph breakdowns, `OperatorCategory` histograms, and quantization flags immediately upon parsing.
- **`ModelWeightReport` (`WeightStatisticsAnalyzer`):** Asynchronous, streams weight slices through `TensorDataLoader` to compute value distributions (`Min`, `Max`, `Mean`, `StdDev`, kurtosis, histograms, percentiles, and health flags).
