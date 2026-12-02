---
name: add-analysis-feature
description: Workflow for adding an analyzer, metric or report to the UI-free DotNodeViewer.Analysis package (weight statistics, cost/FLOPs, model diff, quantization audit, lint). Covers dependency guardrails, streaming weight reads, result records, IMetricProvider, NumPy ground-truth tests, CLI exposure and docs. Use whenever implementing or extending anything under src/DotNodeViewer.Analysis.
---

# Add an Analysis Feature

Read first: [ADR 0010](../../../docs/adr/0010-analysis-package.md), [`docs/design/analysis-package.md`](../../../docs/design/analysis-package.md), `AGENTS.md` (*Analysis Guardrails*), and the feature's GitHub issue (`gh issue view <n>`; see `github-issue-tracking`).

## Steps
1. **Check the contract.** Needs a new IR field, abstraction change or Layout/UI reference? Stop: label the issue `needs-adr` and write the ADR first.
2. **Define result records** in the right namespace (`DotNodeViewer.Analysis.Weights|Cost|Diff|Quantization|Lint`): sealed immutable records, XML docs, `IsExact`/sampling flags where applicable, diagnostics list instead of exceptions for unsupported inputs. Register them in the source-generated `JsonSerializerContext`.
3. **Implement the analyzer** as `IModelAnalyzer<TOptions,TResult>`:
   - Stream weights via `TensorDataLoader` in bounded chunks from `ArrayPool<byte>.Shared`; decode through the shared `ElementDecoder` (add dtype/encoding support there, not in the analyzer).
   - Accept `CancellationToken` (check per chunk), `IProgress<AnalysisProgress>`, `.ConfigureAwait(false)`.
   - Bounded parallelism; concurrency 1 on WASM.
   - Never allocate full-tensor arrays; never reference Avalonia/Skia/Layout.
4. **Expose metrics** by implementing `IMetricProvider` (stable id like `weights.absmax`, unit, scale hint, higher-is-worse) so the UI heatmap needs no analyzer knowledge.
5. **Ground truth.** Add/extend a NumPy generator under `tools/model-gen/<feature>/` (pinned requirements, deterministic seeds) producing small committed fixtures and `*.truth.json`. Tests compare against truth with documented tolerances. Follow `add-test-model` for fixture tiers and the manifest. Never regenerate expectations from the C# output.
6. **Tests (TUnit):** unit (decoders, math, merge/associativity), truth-comparison, allocation (`GC.GetAllocatedBytesForCurrentThread`), cancellation/progress, JSON golden, architecture test that Analysis references only Core.
7. **Expose via CLI** (`tools/DotNodeViewer.Cli`) if user-facing: table + `--json`/`--csv`, stable schema, Ctrl-C cancellation; verify `dotnet publish ... -p:PublishAot=true` stays warning-free.
8. **Docs** (`documentation-writer`, Diátaxis): README, `docs/site/` how-to + reference (metrics, flags, JSON schema) + explanation (algorithm, accuracy, sampling), `toc.yml`; `docfx build --warningsAsErrors`.
9. **Close the loop:** reference/close the issue, file `deferred` issues, add the `PROGRESS.md` hand-off entry.

## Checklist
- [ ] Only `DotNodeViewer.Core` referenced
- [ ] No O(tensor) allocation; sampling flagged
- [ ] Unsupported dtype → diagnostic
- [ ] NumPy truth comparison
- [ ] AOT/trim clean, zero warnings, XML docs on all public members
- [ ] README + docs site updated; issue linked
