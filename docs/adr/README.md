# Architecture Decision Records (ADRs)

This directory contains the **Architecture Decision Records (ADRs)** for `dot-node-viewer`. Each record documents an architectural decision, its context, accepted rationale, and technical consequences.

All agents and contributors must follow the protocol outlined in [`AGENTS.md`](../../AGENTS.md) when consulting or authoring ADRs.

---

## Index of Architectural Decisions

| ADR | Title | Status | Stage | One-Sentence Brief |
|---|---|:---:|:---:|---|
| [ADR 0001](0001-hybrid-parsing-and-encapsulation.md) | Hybrid Format Parsing & Strict Schema Encapsulation | Accepted | S00 | Combines mature AOT-compatible parsing libraries with custom zero-allocation span readers while strictly encapsulating all format-specific types behind `internal` and wrapping all format errors in `ModelParseException`. |
| [ADR 0002](0002-immutable-record-ir.md) | Pure Immutable C# Record Unified Graph IR | Accepted | S00 | Defines the Unified Graph IR as pure, thread-safe, immutable C# records and closed discriminated unions in `DotNodeViewer.Core.Ir` without any secondary FlatBuffers/Protobuf IR schemas or UI layout coupling. |
| [ADR 0003](0003-lazy-weight-slices.md) | Zero-Allocation Topology Scanning & Lazy Weight Slicing | Accepted | S00 | Forbids eager byte allocations for tensor weights during stream parsing by recording lightweight `TensorDataSlice` descriptors that seek and slice payloads on demand via `TensorDataLoader`. |
| [ADR 0004](0004-tunit.md) | Adoption of TUnit as Solution-Wide Test Framework | Accepted | S00 | Adopts TUnit as the sole test framework across the solution for NativeAOT alignment, strongly typed `[MethodDataSource]` data-driven tests, and native asynchronous assertions. |
| [ADR 0005](0005-avalonia-version.md) | Pinning Avalonia 11.3.12 & Avalonia 12 Migration Boundary | Accepted | S00 | Pins Avalonia `11.3.12` for all UI development across Stages S00–S12 while enforcing forward-compatible compiled bindings and isolating platform calls ahead of the Stage S13 Avalonia 12 migration. |
| [ADR 0006](0006-ir-v1.md) | Frozen v1 Unified Graph IR & Format Abstraction Contract | Accepted | S01 | Freezes the public Unified Graph IR records, format detector/reader abstractions, and golden topology snapshot schemas as the v1 contract across all subsequent model format implementations. |
| [ADR 0007](0007-isolated-model-test-ci-jobs-and-pipeline-reporting.md) | Isolated Model Test CI Jobs and Pipeline Inspection Reporting | Accepted | S04 | Isolates explicit neural network model tests into format-specific CI jobs and generates rich pipeline inspection reports across terminal logs and GitHub Actions step summaries. |
| [ADR 0008](0008-delegate-subgraph-expansion-and-ethos-u.md) | On-Demand Delegate Subgraph Expansion & Arm Ethos-U Command Stream Decoding | Accepted | W01 | Defines on-demand delegate subgraph expansion via `IDelegateSubgraphExpander` and decodes Vela Ethos-U command streams into synthesized subgraphs with inferred dataflow edges. |
| [ADR 0009](0009-mlir-format-support-and-ir-additions.md) | MLIR Format Support & Frozen IR Additions | Accepted | W13 | Adds `ModelFormatId.Mlir` to the frozen IR, defines region-to-subgraph and CFG mapping rules, adopts `UInt128` overflow protection and single-`?` dimension inference, and defers emerging `DataType` enum additions behind diagnostics. |
| [ADR 0010](0010-analysis-package.md) | `DotNodeViewer.Analysis` — UI-Free Model Analysis Package | Accepted | S14 | Adds a Core-only, UI-free `DotNodeViewer.Analysis` package for streaming weight statistics, cost, diff, quantization and lint, consuming the frozen IR and never loading whole tensors. |
| [ADR 0011](0011-github-issues-for-backlog-tracking.md) | GitHub Issues for Backlog Tracking | Accepted | S14 | Tracks backlog, wishes and deferred items as labeled GitHub issues via `gh`, keeping ADRs, designs, stage briefs and the PROGRESS.md hand-off log in the repo. |
| [ADR 0012](0012-gguf-format-and-block-graph-synthesis.md) | GGUF Format Support, Block-Quantized Tensor Encoding, and Block-Level Graph Synthesis | Accepted | W12 | Extends `ModelFormatId` and `TensorDataEncoding` for GGUF containers, summarizes large tokenizer arrays in streaming order, and synthesizes block-level graphs with drill-down subgraphs and lazy `TensorDataSlice` weight offsets. |
| [ADR 0013](0013-model-format-file-extensions.md) | Exposing Supported File Extensions on `ModelFormatRegistry` | Accepted | #63 | Adds `IModelFormatDetector.FileExtensions` (default interface member), `RegisteredFormatDescriptor`, and `ModelFormatRegistry` extension query APIs as a non-breaking additive extension to ADR 0006. |
| [ADR 0014](0014-core-tensor-value-reading-and-ir-formatting.md) | Bounded Tensor Value Reading and IR Formatting in `DotNodeViewer.Core` | Accepted | #62, #66 | Moves element decoding into `Core` as `TensorElementDecoder` and a bounded, typed-status `TensorValueReader` (statistics stay in `Analysis`), and adds `IrFormatting`, as additive extensions to ADR 0006 that amend the decoding split in ADR 0010. |

---

## How to Author a New ADR

1. Create a new Markdown file named `NNNN-<kebab-case-slug>.md` using the next sequential 4-digit number. Before picking `NNNN`, check both `docs/adr/` on `origin/main` and open PRs (`gh pr list --state open`) / `needs-adr` issues so parallel branches do not claim the same number.
2. Structure the document with sections:
   - `# ADR NNNN: <Title>`
   - Metadata list: `- **Status:** Proposed | Accepted | Deprecated | Superseded by ADR XXXX`, `- **Date:** YYYY-MM-DD`, `- **Stage:** Sxx`
   - `## Context`: Problem statement, constraints, alternatives evaluated, and motivations.
   - `## Decision`: Concrete architectural choices, guardrails, and implementation rules.
   - `## Consequences`: Positive outcomes, operational tradeoffs, and downstream requirements.
3. Update this index table (`docs/adr/README.md`) with a concise, one-sentence brief.
4. Record the new ADR in `docs/roadmap/PROGRESS.md` under the active stage's hand-off entry.
