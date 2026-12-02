# AGENTS.md — Workspace Rules for `dot-node-viewer`

This repository contains **dot-node-viewer**, a high-performance .NET 8 rewrite of Netron split into a pure C# core model-parsing library (`DotNodeViewer.Core`), a pure C# layered layout engine (`DotNodeViewer.Layout`), and a cross-platform Avalonia visualizer (`DotNodeViewer.App`, `DotNodeViewer.Desktop`, `DotNodeViewer.Browser`).

Development is organized into sequential stages (`S00` through `S13`). Every agent working in this repository MUST follow these rules.

---

## 1. Stage-Agent Protocol (Read Before Making Changes)

1. **Read First:**
   - [`AGENTS.md`](AGENTS.md) (this file)
   - [`PREREQUISITES.md`](PREREQUISITES.md) (development machine SDKs, Python venvs, and `cua-driver` / AT-SPI setup)
   - [`docs/roadmap/PROGRESS.md`](docs/roadmap/PROGRESS.md) (hand-off log from prior stage agents)
   - Your assigned stage brief in [`docs/roadmap/stages/`](docs/roadmap/stages/)
   - [`GLOSSARY.md`](GLOSSARY.md) and the Architecture Decision Records index in [`docs/adr/README.md`](docs/adr/README.md)
   - The stage's tracking issue and its epic (`gh issue view <n>`), per Section 8 and [ADR 0011](docs/adr/0011-github-issues-for-backlog-tracking.md)
2. **Work on a Dedicated Stage Branch & Commit Incrementally:**
   - Before making changes, create and switch to a dedicated branch for your stage (branched off the previous stage's completed branch or `main`), named `stage/Sxx-<short-slug>` (e.g., `git checkout -b stage/S02-onnx-parser`).
   - You are explicitly **allowed and encouraged to make git commits** throughout your stage. Split your work into logical, self-contained sub-commits where it makes sense (for example: one commit for internal I/O primitives, one for the format detector/reader, one for Python model-gen & staged fixtures, and a final commit updating `docs/roadmap/PROGRESS.md`), prefixing commit messages with `Sxx: <summary>`.
3. **Load Assigned Skills:** Read the `SKILL.md` file in `.agents/skills/<skill-name>/SKILL.md` for every skill listed in your stage brief before writing code.
4. **Frozen Contracts & Architectural Decisions (ADR Protocol):**
   - **Consult the ADR Index First:** Always read [`docs/adr/README.md`](docs/adr/README.md) before writing code or proposing design modifications. Scan the one-sentence briefs in the index table to quickly understand established architectural guardrails, framing choices, and testing contracts, and click through to individual ADRs for detailed rationale and consequences.
   - Once Stage `S01` is complete, do not break the public Unified Graph IR (`DotNodeViewer.Core.Ir`), public parser abstractions (`DotNodeViewer.Core.Abstractions`), `models.manifest.json` / `.expected.json` schemas, or established CI pipeline guardrails without recording a new ADR in `docs/adr/` (following the authoring guide in `docs/adr/README.md`, updating the index table, and recording the decision in `docs/roadmap/PROGRESS.md`).
5. **Stay in Scope:** Implement only your assigned stage. File any out-of-scope follow-up as a GitHub issue labeled `deferred` (plus area labels) per Section 8, and link it from your `PROGRESS.md` hand-off entry. Do not append backlog items to markdown files.
6. **Definition of Done (Every Stage):**
   - `dotnet build dot-node-viewer.sln -c Release` succeeds with **zero warnings** (`TreatWarningsAsErrors=true`).
   - `dotnet test dot-node-viewer.sln -c Release` is **100% green**.
   - All public types and members have XML documentation comments (`/// <summary>`).
   - Golden topology snapshots (`*.expected.json`) are cross-checked against an independent ground truth (`*.truth.json` from Python model generators or format inspection)—**never blindly regenerated**.
   - **UI Changes:** Whenever any UI change is made, you MUST follow the **Mandatory Live UI Verification & Screenshot Rule** (Section 4).
   - **Update `README.md` & Website Documentation (`docs/site/`) via `documentation-writer`:** Before a stage can be marked done:
     1. Read [`.agents/skills/documentation-writer/SKILL.md`](.agents/skills/documentation-writer/SKILL.md) and structure documentation updates following the **Diátaxis framework** (Tutorials, How-to Guides, Reference, Explanation).
     2. The repository's root [`README.md`](README.md) MUST be updated to reflect the capabilities, supported formats, CLI/UI features, or architecture added in that stage.
     3. The documentation site files in `docs/site/` (DocFX Markdown guides, format support pages, CLI/UI user guides, library API articles, and `toc.yml` table-of-contents files) MUST be updated in lockstep, and `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors` must pass cleanly.
7. **Hand-off:** Close or update the stage's GitHub issue(s). Append a structured completion entry to `docs/roadmap/PROGRESS.md` (branch name, commits made, issues closed/filed, what was built, `README.md` and `docs/site/` updates, deviations, known limitations, new ADRs, test count, screenshots taken, and exact verification commands run) and commit it on your stage branch, leaving `git status` clean.

---

## 2. Project Map & Dependency Direction

```
dot-node-viewer.sln
├── src/
│   ├── DotNodeViewer.Core/       # Pure C# Unified Graph IR + format detectors & streaming readers
│   ├── DotNodeViewer.Layout/     # Pure C# Sugiyama/dagre layered graph layout (depends ONLY on Core)
│   ├── DotNodeViewer.Analysis/   # Pure C# UI-free analysis: weight stats, cost, diff, quantization, lint (depends ONLY on Core; ADR 0010)
│   ├── DotNodeViewer.App/        # Shared Avalonia UI, ViewModels, GraphCanvas, Themes (depends on Core + Layout)
│   ├── DotNodeViewer.Desktop/    # Cross-platform desktop executable (Win / macOS / Linux)
│   └── DotNodeViewer.Browser/    # WebAssembly (net8.0, browser-wasm) head
├── tools/
│   ├── DotNodeViewer.Cli/        # CLI tool: `snapshot`, `inspect`, `detect`
│   └── model-gen/                # Deterministic Python scripts + pinned requirements (`onnx/`, `tf/`, `torch/`)
├── docs/
│   ├── site/                     # DocFX documentation website source (guides, format docs, CLI/UI manual, C# API metadata)
│   ├── adr/                      # Architecture Decision Records
│   ├── design/                   # UI design system & token specification
│   ├── screenshots/              # Stage verification screenshots (`S05/`, `S06/`, `S11/`, `S12/`)
│   └── roadmap/                  # `PROGRESS.md` and stage briefs (`stages/S00..S13-*.md`)
└── tests/
    ├── DotNodeViewer.Core.Tests/ # TUnit tests: synthetic fixtures + manifest-driven golden snapshots
    ├── DotNodeViewer.Layout.Tests/
    ├── DotNodeViewer.Analysis.Tests/
    └── DotNodeViewer.App.Tests/  # Headless Avalonia + ViewModel tests
```

**Strict Dependency Direction:**
`DotNodeViewer.Core` ← `DotNodeViewer.Layout` ← `DotNodeViewer.App` ← (`DotNodeViewer.Desktop`, `DotNodeViewer.Browser`)
`DotNodeViewer.Core` ← `DotNodeViewer.Analysis` ← (`DotNodeViewer.App`, `DotNodeViewer.Cli`)
`DotNodeViewer.Core` ← `DotNodeViewer.Cli`
`DotNodeViewer.Analysis` and `DotNodeViewer.Layout` MUST NOT reference each other; features that need both live in `DotNodeViewer.App`.

---

## 3. Non-Negotiable Architectural Guardrails (`DotNodeViewer.Core`)

1. **Zero UI or Layout Leakage in `Core`:**
   - `DotNodeViewer.Core` and `DotNodeViewer.Layout` MUST NOT reference Avalonia, SkiaSharp, or any UI/rendering packages.
   - `DotNodeViewer.Core` contains no X/Y coordinates, colors, or layout state.
2. **Pure Immutable C# Record Unified Graph IR (No Leaked Format Schemas):**
   - Output strictly maps to the public immutable records in `DotNodeViewer.Core.Ir` (`ModelGraph`, `Subgraph`, `GraphNode`, `NodePort`, `GraphPort`, `TensorEdge`, `TensorDescriptor`, `TensorShape`, `TensorDimension`, `NodeAttribute`, `AttributeValue`, `QuantizationInfo`, `TensorDataSource`).
   - Do **not** create a FlatBuffers schema for exporting our IR.
   - Format-specific deserialization types (Protobuf classes, FlatBuffers structs, HDF5 readers, Pickle VMs, JSON DTOs) MUST be marked `internal` inside `DotNodeViewer.Core`. They may use AOT/WASM-compatible libraries (`Google.Protobuf`, `Google.FlatBuffers`/`FlatSharp`, `PureHDF`, `System.IO.Compression.ZipArchive`) combined with custom span/stream readers, but MUST NEVER appear in public signatures or exceptions. Wrap all format errors in `ModelParseException` (with file offset and node/tensor context).
3. **Zero-Allocation Topology Scanning & Lazy Weight Slicing (WASM-Safe):**
   - **BANNED on model streams:** `File.ReadAllBytes`, `Stream.ToArray()` on full model files, or eagerly allocating `byte[]`/`float[]` arrays for raw tensor weights during `IModelFormatReader.ReadAsync`.
   - Record raw weights as a `TensorDataSlice(StreamOffset, ByteLength, DataType, Encoding)` and seek/skip past the payload so weights are only read on demand via `TensorDataLoader` when inspected in the UI.
   - Use `ReadOnlySpan<byte>`, `BinaryPrimitives`, and `ArrayPool<byte>.Shared` for header and metadata scanning.
4. **NativeAOT & WebAssembly Trimming Compatibility:**
   - All library code must pass `<IsAotCompatible>true</IsAotCompatible>` and `<IsTrimmable>true</IsAotCompatible>` with zero warnings.
   - Never use unbounded reflection or untyped `JsonSerializer.Deserialize`. Always use source-generated `JsonSerializerContext` or `Utf8JsonReader` / `JsonDocument`.
5. **Async & API Hygiene:**
   - Async methods use the `Async` suffix, accept `CancellationToken`, and call `.ConfigureAwait(false)` in library code (`Core` and `Layout`).
   - All public classes/records are `sealed` unless designed as a closed discriminated-union hierarchy (`abstract record` with `sealed` nested/derived records).

---

### Analysis Guardrails (`DotNodeViewer.Analysis`, [ADR 0010](docs/adr/0010-analysis-package.md))

1. References only `DotNodeViewer.Core`. No Avalonia, SkiaSharp, Layout, or other UI/rendering packages; no coordinates or colors in results.
2. Consumes the frozen IR; results are separate immutable records. No IR changes without an ADR.
3. Weight reads stream through `TensorDataLoader` in bounded chunks from `ArrayPool<byte>.Shared`. **BANNED:** allocating a full-tensor `byte[]`/`float[]`. Sampled results MUST be flagged (`IsExact = false`).
4. Async APIs take `CancellationToken`, report progress via `IProgress<T>`, use `.ConfigureAwait(false)`, and surface unsupported dtypes/encodings as diagnostics, not exceptions.
5. AOT/trim clean, source-generated JSON, explicit registration of rules/providers (no reflection discovery).
6. Numeric results are cross-checked against an independent NumPy ground truth (`*.truth.json`); never blindly regenerate snapshots.

---

## 4. Mandatory Live UI Verification & Screenshot Rule (`computer-use`)

Whenever you make **any UI changes** (in Stages `S05`, `S06`, `S11`, `S12`, `S13`, or any ad-hoc UI task), you MUST verify the live desktop application in addition to running headless tests:

1. Read [`.agents/skills/computer-use/SKILL.md`](.agents/skills/computer-use/SKILL.md) and [`.agents/skills/frontend-design/SKILL.md`](.agents/skills/frontend-design/SKILL.md).
2. Launch `DotNodeViewer.Desktop` in the background (e.g., `dotnet run --project src/DotNodeViewer.Desktop -- <path-to-fixture>`).
3. Use the `computer_use` tool (`computer_use(action="capture", mode="som", app="DotNodeViewer")` and `mode="vision"`) to capture screenshots and inspect the Linux AT-SPI accessibility tree **in the background without stealing focus** (`raise_window=false`).
4. Drive the modified controls (`click`, `scroll`, `type`, `key` with `capture_after=True`) to verify interactive behavior and capture before/after states.
5. Save the captured PNG screenshots to `docs/screenshots/<stage>/`, critique them against the design system (`docs/design/design-system.md`), and link them in `docs/roadmap/PROGRESS.md`.
6. Stop the background `DotNodeViewer.Desktop` process cleanly when verification is complete.

---

## 5. Test Fixtures & Golden Snapshots (`add-test-model`)

- **Test Framework:** **TUnit** (`[Test]`, `[Arguments]`, `[MethodDataSource]`, `await Assert.That(...)`). See [`.agents/skills/csharp-tunit/SKILL.md`](.agents/skills/csharp-tunit/SKILL.md).
- **Fixture Tiers (`256 KB` cutoff):**
  - `<= 256 KB`: committed in `tests/DotNodeViewer.Core.Tests/Fixtures/<format>/`.
  - `> 256 KB`: stored in git-ignored `tests/DotNodeViewer.Core.Tests/.model-cache/<format>/` with `sourceUrl`, lowercase `sha256`, and `byteLength` registered in `tests/DotNodeViewer.Core.Tests/Fixtures/models.manifest.json`.
- Use `.agents/skills/add-test-model/scripts/stage-model.sh` to stage models and compute SHA-256 digests.

---

## 6. Installed Repository Skills Reference

| Skill | Path | When to Use |
|---|---|---|
| `port-model-format` | `.agents/skills/port-model-format/SKILL.md` | Implementing any format detector/reader or mapping to the Unified Graph IR |
| `add-test-model` | `.agents/skills/add-test-model/SKILL.md` | Staging a test model, registering in `models.manifest.json`, and creating `.expected.json` |
| `csharp-tunit` | `.agents/skills/csharp-tunit/SKILL.md` | Writing or running unit/data-driven tests with TUnit |
| `csharp-docs` | `.agents/skills/csharp-docs/SKILL.md` | Documenting public/internal C# types with XML comments |
| `documentation-writer` | `.agents/skills/documentation-writer/SKILL.md` | Authoring and maintaining `README.md` and `docs/site/` (Diátaxis framework: Tutorials, How-to Guides, Reference, Explanation) |
| `csharp-async` | `.agents/skills/csharp-async/SKILL.md` | Writing async streaming I/O or background tasks |
| `analyzing-dotnet-performance` | `.agents/skills/analyzing-dotnet-performance/SKILL.md` | Auditing hot paths and allocation budgets |
| `frontend-design` | `.agents/skills/frontend-design/SKILL.md` | Designing or critiquing UI identity, typography, palette, and copywriting |
| `development-plugin-for-avalonia` | `.agents/skills/development-plugin-for-avalonia/SKILL.md` | All Avalonia XAML, compiled bindings, custom drawing, lifetimes, and headless testing |
| `computer-use` | `.agents/skills/computer-use/SKILL.md` | Running, driving, and screenshotting `DotNodeViewer.Desktop` in the background |
| `github-issue-tracking` | `.agents/skills/github-issue-tracking/SKILL.md` | Filing, labeling, searching, linking and closing GitHub issues with `gh` (backlog, deferred items, epics) |
| `add-analysis-feature` | `.agents/skills/add-analysis-feature/SKILL.md` | Adding an analyzer/metric to `DotNodeViewer.Analysis` (stats, cost, diff, quantization, lint) |
| `grill-with-docs` | `.agents/skills/grill-with-docs/SKILL.md` | User-invoked design/ADR interview |
| `improve-codebase-architecture` | `.agents/skills/improve-codebase-architecture/SKILL.md` | User-invoked architectural deepening review |

---

## 7. Standard Commands

```bash
# Backlog tracking (GitHub Issues; see Section 8)
gh issue list --label analysis --state open
gh issue view <number>
gh issue create --title "..." --label "core,deferred,priority:P3" --body-file <file>

# Build entire solution (Release, zero warnings allowed)
dotnet build dot-node-viewer.sln -c Release

# Run all TUnit tests
dotnet test dot-node-viewer.sln -c Release

# Run a filtered TUnit test class or method (Microsoft.Testing.Platform filter syntax)
dotnet test tests/DotNodeViewer.Core.Tests -c Release -- --treenode-filter "/*/*/ModelManifestTests/*"

# Generate or inspect a model snapshot via the CLI harness
dotnet run --project tools/DotNodeViewer.Cli -c Release -- snapshot <path-to-model> --id <model-id>
dotnet run --project tools/DotNodeViewer.Cli -c Release -- inspect <path-to-model>

# Verify NativeAOT & trimming cleanliness on Core + CLI
dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true

# Build the static documentation website (DocFX) from docs/site/ + C# XML docs
dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors
```

---

## 8. Backlog & Issue Tracking (GitHub Issues, [ADR 0011](docs/adr/0011-github-issues-for-backlog-tracking.md))

Backlog items (features, ideas, bugs, tech-debt, deferred follow-ups, epics) are tracked as **GitHub issues** via the `gh` CLI, not in markdown files. Read [`.agents/skills/github-issue-tracking/SKILL.md`](.agents/skills/github-issue-tracking/SKILL.md) before filing or updating issues.

1. **Where things live:** backlog → issues; decisions → `docs/adr/`; designs and executable stage briefs → `docs/design/` and `docs/roadmap/stages/`; completed-work hand-off log → `docs/roadmap/PROGRESS.md`. `docs/wishes/` is frozen: do not add new `Wxx` files; status of Proposed wishes is tracked by their issue.
2. **Labels (mandatory):** at least one *area* label (`core`, `layout`, `analysis`, `ui`, `cli`, `docs`, `ci`, `wasm`, `perf`, `wpf`) based on what the work touches, a *priority* label (`priority:P1|P2|P3`), and *type* labels where they apply (`epic`, `tech-debt`, `deferred`, `format`, `stage-brief`, `needs-adr`, `bug`, `enhancement`).
3. **Search first:** `gh issue list --search "<keywords>" --state all`; comment on an existing issue instead of duplicating.
4. **Link work:** reference issues in commits and PRs (`Sxx: <summary> (#123)`, `Closes #123`).
5. **Frozen-contract changes** get the `needs-adr` label; the ADR is accepted first.
6. **If `gh` is unavailable/unauthenticated** (`gh auth status`): record the item in your `PROGRESS.md` hand-off under *Deferred (to file)* and tell the user; do not silently drop it.
7. **Roadmap overview:** epic [#34](https://github.com/Artanis1551/dot-node-viewer/issues/34) tracks the `DotNodeViewer.Analysis` initiative (stages S14+).

---

## 9. Parallel Work & Merge-Conflict Avoidance

Parallel feature/stage branches collide most often on shared append-only docs, ADR numbers, and format-registration lists. Follow these rules on every branch:

1. **Reserve ADR numbers before authoring:** Check both `docs/adr/` on `origin/main` **and** open PRs (`gh pr list --state open --json number,title,headRefName`) or issues labeled `needs-adr` before choosing `NNNN`. Mention the reserved ADR number in the tracking issue so concurrent branches do not claim the same number.
2. **Do not edit `docs/wishes/README.md` in feature PRs:** Backlog and wish status live in GitHub Issues ([ADR 0011](docs/adr/0011-github-issues-for-backlog-tracking.md)). Link `Closes #<n>` in the PR body instead of editing status tables.
3. **Sync `origin/main` before touching shared index/log files:** Keep `docs/roadmap/PROGRESS.md`, `docs/adr/README.md`, `README.md`, `docs/site/articles/toc.yml`, and `docs/site/articles/formats/overview.md` edits in your **final** commit, immediately after `git fetch origin && git merge origin/main` (or rebase).
4. **Isolate shared format-registration edits:** Adding a model format touches shared lists (`ModelFormatInfo.cs`, `ModelFormatRegistry.cs`, `App.axaml.cs`, `MainWindow.axaml.cs`, `MainView.axaml`, `MainWindowViewModel.cs`, `LinuxXdndDropBridge.cs`, `models.manifest.json`, `ModelManifestTests.cs`, `.github/workflows/ci.yml`, `tools/ci/run-model-tests.sh`, `tools/ci/report-tested-models.py`, `.agents/skills/add-test-model/scripts/stage-model.sh`). Keep parser/test code self-contained under format-specific folders first, then sync `origin/main` and wire the shared lists in a final commit right before opening/updating the PR.
5. **Keep PRs scoped & short-lived:** Never bundle unrelated `.csproj` metadata, SDK (`global.json`), or CI-wide refactors into a feature/format PR—split those into their own PRs so they merge fast without blocking parallel work.
6. **Merge in queue order:** When multiple PRs are open, merge one at a time and immediately merge/rebase `origin/main` into the next PR rather than letting branches drift.
