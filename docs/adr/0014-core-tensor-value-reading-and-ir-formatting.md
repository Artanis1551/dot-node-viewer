# ADR 0014: Bounded Tensor Value Reading and IR Formatting in `DotNodeViewer.Core`

- **Status:** Accepted
- **Date:** 2026-12-10
- **Stage:** Issues #62 and #66 (Epic #61)

## Context

Hosts that embed `DotNodeViewer.Core` (DEEPCRAFT Studio, the DEEPCRAFT Model Converter) and the demo app each need to turn weight bytes into numbers and to render IR values as text. Until now:

- Element decoding lived twice: as an `internal` `ElementDecoder` in `DotNodeViewer.Analysis` ([ADR 0010](0010-analysis-package.md)) and as a second copy inside `TensorInspectorViewModel` in `DotNodeViewer.App`. The copies had drifted (the App version capped at 64 KB rather than an element count, ignored `QuantizedDimension`, and treated Ethos-U and GGML payloads as numeric bytes).
- Attribute, shape and quantization display strings lived only in `MainWindowViewModel`.

Constraints: [ADR 0003](0003-lazy-weight-slices.md) (weights are never loaded eagerly), [ADR 0006](0006-ir-v1.md) (the v1 IR and abstractions are frozen; additive extensions are allowed), and [ADR 0010](0010-analysis-package.md) (`Core` stays a parser/IR package and does not gain statistics).

## Decision

1. **Element decoding moves to `Core`.** `DotNodeViewer.Core.Abstractions` gains `TensorElementDecoder` (span-based, zero-allocation raw and varint decoding for every numeric `DataType`, plus per-tensor and per-channel `AffineQuantization` dequantization) and `TensorValueReader` (bounded, streaming, pooled-buffer reads of at most `maxElements` elements through `TensorDataLoader`). `DotNodeViewer.Analysis` and `DotNodeViewer.App` both consume this single implementation; the duplicate decoders are deleted.
2. **Decoding is not analysis.** This amends the Core/Analysis split of ADR 0010 only for *value decoding*. Aggregated statistics (min, max, mean, standard deviation, histograms, percentiles, health flags) stay in `DotNodeViewer.Analysis` (`WeightStatisticsAnalyzer`); `Core` returns decoded values and does not compute statistics.
3. **Typed results, no error strings.** `TensorValueReader.ReadAsync` returns `TensorValues` with a `TensorValueReadStatus` (`Success`, `NoData`, `NonSeekableStream`, `ExternalDataUnresolved`, `CompressedWeights`, `BlockQuantized`, `UnsupportedEncoding`, `UnsupportedDataType`, `ReadError`). Ethos-U and GGML payloads are reported as encoded (`IsEncoded`) and never as numeric values. A successful read of a payload shorter than the declared shape carries a `DiagnosticMessage` and reports the elements actually present.
4. **External shards through a resolver.** `TensorValueReadOptions.ExternalStreamResolver` opens the shard stream for an `ExternalTensorDataReference`; the reader disposes it. Path policy (for example confining resolution to the model's directory) belongs to the host, not to `Core`.
5. **IR formatting in `Core`.** `DotNodeViewer.Core.Ir.IrFormatting` provides culture-invariant text for all `AttributeValue` cases, data types, shapes, tensor descriptors and `QuantizationInfo`; `ModelFormatInfo.ToDisplayString()` replaces host-side format switches.
6. **No changes to frozen contracts.** All additions are new types or members; no existing IR record, interface member or snapshot schema changes.
7. All new public types follow the Core guardrails: XML documentation, AOT/trim compatibility, sealed types, `Async` suffix with `CancellationToken`, and `ConfigureAwait(false)` in library code.

## Consequences

- **Positive:** One decoder and one formatter for every host; fixes such as per-channel dequantization land once; the App inspector becomes a thin view over `Core` and `Analysis`.
- **Tradeoffs:** `Core`'s public surface grows (decoder, reader and formatter types) and must be kept stable. Statistics deliberately remain outside `Core`, so hosts that want them reference `DotNodeViewer.Analysis`.
