# Stage S14 — `DotNodeViewer.Analysis` Foundation & Weight Statistics

**Tracking issue:** [#35](https://github.com/Artanis1551/dot-node-viewer/issues/35) · **Epic:** [#34](https://github.com/Artanis1551/dot-node-viewer/issues/34) · **CLI follow-up:** [#36](https://github.com/Artanis1551/dot-node-viewer/issues/36)

## Goal
Create the UI-free `DotNodeViewer.Analysis` NuGet package and deliver its first feature: a streaming, cancellable **weight statistics engine** (min/max/mean/std, NaN/Inf, sparsity, outliers, histograms, percentiles, per-channel ranges, distinct-value/bit-width detection), plus a `stats` CLI command. The UI panel is the next stage (S15, issue [#37](https://github.com/Artanis1551/dot-node-viewer/issues/37)).

## Prerequisites
- Stages **S01–S10** complete (S11 not required; S15 will depend on it).
- Read [`AGENTS.md`](../../../AGENTS.md), [`docs/roadmap/PROGRESS.md`](../PROGRESS.md), [`GLOSSARY.md`](../../../GLOSSARY.md).
- Read [ADR 0003](../../adr/0003-lazy-weight-slices.md), [ADR 0010](../../adr/0010-analysis-package.md), [ADR 0011](../../adr/0011-github-issues-for-backlog-tracking.md) and the design [`docs/design/analysis-package.md`](../../design/analysis-package.md).
- Confirm `gh auth status` works; file deferred items as issues (ADR 0011).

## Skills to Load
- `.agents/skills/csharp-async/SKILL.md`, `csharp-docs`, `csharp-tunit`
- `.agents/skills/analyzing-dotnet-performance/SKILL.md` (hot-path decoding, allocation budget)
- `.agents/skills/add-test-model/SKILL.md` (fixtures + `*.truth.json` discipline)
- `.agents/skills/documentation-writer/SKILL.md`

## Scope & Deliverables
1. **Project scaffolding**
   - `src/DotNodeViewer.Analysis/DotNodeViewer.Analysis.csproj` referencing only `DotNodeViewer.Core`; `IsAotCompatible`, `IsTrimmable`, packable; added to the solution, CI build/test/AOT checks and the NuGet publish workflow.
   - `tests/DotNodeViewer.Analysis.Tests/` (TUnit).
2. **Abstractions** (per design §3): `IModelAnalyzer<,>`, `IMetricProvider`, `AnalysisProgress`, `AnalysisDiagnostic`, `ModelSource`.
3. **Element decoding** (`internal`): `ElementDecoder` for `Float32/64/16`, `BFloat16`, `Float8E4M3/E5M2`, `Int4/UInt4`, `Int8..Int64`, `UInt8..UInt64`, `Bool`, and `TensorDataEncoding.VarintPacked`. Unsupported dtype/encoding → diagnostic.
4. **Statistics engine**: `WeightStatisticsAnalyzer` implementing design §4 (streaming chunks from `ArrayPool<byte>`, Welford/Chan moments, histogram, percentile sketch, distinct-value table, per-channel ranges, sampling mode, bounded parallelism, cancellation, progress, health flags).
5. **Whole-model report**: `ModelWeightReport` with totals and `IMetricProvider` implementation.
6. **Serialization**: source-generated `JsonSerializerContext` for all result records.
7. **CLI**: `stats <model> [--tensor <glob>] [--sort <metric>] [--top N] [--sample N] [--json|--csv] [--no-progress]` in `DotNodeViewer.Cli`, with progress to stderr and Ctrl-C cancellation.
8. **Ground truth & fixtures**: `tools/model-gen/stats/` NumPy generator + pinned requirements producing small committed fixtures (ONNX) and `*.truth.json`; cover normal, heavy-tailed, sparse, constant, NaN/Inf, quantized INT8, FP16, BF16 tensors.
9. **Docs**: root `README.md` (new package, `stats` command), `docs/site/` Analysis guide (Diátaxis: how-to "inspect weight health", reference for stats/flags/JSON schema, explanation of streaming & sampling), `toc.yml`, DocFX build clean.

## Out of Scope (file as issues, label `deferred`)
- UI panel and node badges ([#37](https://github.com/Artanis1551/dot-node-viewer/issues/37)), heatmap ([#38](https://github.com/Artanis1551/dot-node-viewer/issues/38)).
- Block-quantized (GGUF) dequantization ([#41](https://github.com/Artanis1551/dot-node-viewer/issues/41)).
- Cost, diff, lint, activations.

## Acceptance Criteria & Verification
- Project depends only on `DotNodeViewer.Core`; no Avalonia/Skia/Layout reference (add an architecture test that inspects referenced assemblies).
- All stats match `*.truth.json` within documented tolerances; no blind snapshot regeneration.
- Allocation test proves memory is O(chunk), not O(tensor).
- Cancellation test stops within one chunk; progress reports monotonic counts.
- ≥ 1 GB/s FP32 decode throughput measured on the dev machine (record in PROGRESS.md; not a CI gate).
- All public types have XML docs; sealed unless a closed hierarchy.

```bash
dotnet build dot-node-viewer.slnx -c Release
dotnet test --solution dot-node-viewer.slnx -c Release
dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true
dotnet run --project tools/DotNodeViewer.Cli -c Release -- stats <fixture> --json
dotnet pack src/DotNodeViewer.Analysis -c Release -o ./artifacts/packages
dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors
```

## Hand-off & Git Requirements
- Branch `stage/S14-analysis-foundation` (`git checkout -b stage/S14-analysis-foundation`); incremental commits prefixed `S14:` and referencing issues (`#35`, `#36`).
- Append the completion entry to `docs/roadmap/PROGRESS.md`; link the issues you closed and any `deferred` issues you filed.
- No UI changes in this stage, so the live-UI rule does not apply; if you touch the App, it does.
