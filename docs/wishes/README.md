# Wishes — Post-Roadmap Feature Briefs

> [!IMPORTANT]
> **This folder is frozen** ([ADR 0011](../adr/0011-github-issues-for-backlog-tracking.md)). The backlog is now tracked in **GitHub Issues**. Do not add new `Wxx` files. Done wishes remain here as history; the status of Proposed wishes is tracked by the issue linked in the Index below (the issue is the source of truth). New ideas are filed with `gh issue create` and labeled by area (see [`AGENTS.md`](../../AGENTS.md) §8).

This folder holds **feature briefs for work we want to do after the planned roadmap (`S00`–`S13`) is finished**. Each brief uses the same structure as a stage brief in [`docs/roadmap/stages/`](../roadmap/stages/), so an agent can pick one up and run it like a stage once it is promoted.

## Conventions

- **File naming:** `Wxx-<short-slug>.md` (for example, `W01-ethos-u-command-stream-unwrapping.md`). `W` numbers only identify a wish. They do **not** set the order of work.
- **Status:** each brief starts with a `Status` line: `Proposed` → `Accepted` → `Promoted (Sxx)` → `Done`.
- **Promotion (legacy process):** when a wish is scheduled, copy it into `docs/roadmap/stages/` as the next free `Sxx-*.md` brief, set its status here to `Promoted (Sxx)`, and follow the normal Stage-Agent Protocol in [`AGENTS.md`](../../AGENTS.md) (dedicated branch, incremental commits, Definition of Done, `PROGRESS.md` hand-off).
- **Frozen contracts:** a wish that changes the public Unified Graph IR or parser abstractions must list the ADR it needs under **Open Design Questions**. That ADR must be accepted before the code is written.
- **Out-of-scope discoveries** made while working on a stage are filed as GitHub issues labeled `deferred`. When one is big enough to need its own brief, put the brief in `docs/roadmap/stages/` as a stage brief and link it from the issue.

## Index

| ID | Title | Depends on | Status |
|---|---|---|---|
| [W01](W01-ethos-u-command-stream-unwrapping.md) | Ethos-U Command Stream Unwrapping (TFLite & ExecuTorch) | S03, S07, S11 | Done |
| [W02](W02-visual-subgraph-layout-spatial-indexing.md) | Visual Subgraph Layout Spatial Partitioning, Viewport Culling & Adjacency | S04, S06 | Done |
| [W03](W03-zero-allocation-model-probe-and-zip-directory.md) | Unified Zero-Allocation Model Probe and ZIP Directory Seam | S01, S08 | Done |
| [W04](W04-scoped-model-read-context.md) | Scoped Model Read Context and Centralized Buffer Cache Lifecycle | S01, S08, S10 | Proposed — [#50](https://github.com/Artanis1551/dot-node-viewer/issues/50) |
| [W05](W05-unified-operator-classification-and-heuristics.md) | Unified Operator Classification, Normalization and Heuristic Inference | S01, S02, S03, S07, S08, S10 | Proposed — [#51](https://github.com/Artanis1551/dot-node-viewer/issues/51) |
| [W06](W06-drag-and-drop-model-loading.md) | Cross-Platform Drag-and-Drop Model Loading & Visual Drop Target UX | S05, S06, S11, S12 | Done |
| [W07](W07-github-pages-documentation-deployment.md) | Automated DocFX Documentation Deployment via GitHub Pages | S00, S01, S12 | Done |
| [W08](W08-wpf-model-viewer-control.md) | WPF Model Viewer Control (`DotNodeViewer.Wpf`) | S01, S04, S06 | Proposed — [#52](https://github.com/Artanis1551/dot-node-viewer/issues/52) |
| [W09](W09-external-tensor-shards-and-pytorch-dictionaries.md) | External Tensor Shard Loading (ONNX .bin Shards & PyTorch .pt Dictionaries) | S01, S02, S08, S11, S12 | Proposed — [#53](https://github.com/Artanis1551/dot-node-viewer/issues/53) |
| [W10](W10-nuget-package-deployment-and-tag-versioning.md) | Automated NuGet Package Deployment and Git Tag Versioning | S00, S01, S04 | Done |
| [W11](W11-executorch-xnnpack-delegate-unwrapping.md) | ExecuTorch `XnnpackBackend` Delegate Unwrapping | S07, W01, S11 | Proposed — [#54](https://github.com/Artanis1551/dot-node-viewer/issues/54) |
| [W12](W12-gguf-format-support.md) | GGUF Format Support (LLM & Audio Model Graphs) | S01, S04, S11 | Proposed — [#55](https://github.com/Artanis1551/dot-node-viewer/issues/55) |
| [W13](W13-mlir-format-support.md) | MLIR Format Support (Textual & Bytecode IR) | S01, S04, S11 | Done |
