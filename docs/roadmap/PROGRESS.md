# Sequential Agent Progress Log (`dot-node-viewer`)

Every stage agent MUST read this file before starting work and append a completion entry before committing.

## Stage Status Table

| Stage | Brief | Branch | Status | Notes |
|---|---|---|---|---|
| **S00** | [`S00-bootstrap-and-governance.md`](stages/S00-bootstrap-and-governance.md) | `stage/S00-bootstrap-and-governance` | Complete | Solution scaffolding, `Directory.Build.props`, ADRs `0001`–`0005`, DocFX site, CI |
| **S01** | [`S01-core-ir-harness-and-cli.md`](stages/S01-core-ir-harness-and-cli.md) | `stage/S01-core-ir-harness-and-cli` | Complete | Unified Graph IR records, `ModelFormatRegistry`, `ModelFixtureLoader`, `DotNodeViewer.Cli` |
| **S02** | [`S02-onnx-parser-and-model-gen.md`](stages/S02-onnx-parser-and-model-gen.md) | `stage/S02-onnx-parser` | Complete | `ProtoReader`, ONNX detector & streaming reader, `tools/model-gen/onnx`, base ONNX models |
| **S03** | [`S03-tflite-parser-and-flatbuffers.md`](stages/S03-tflite-parser-and-flatbuffers.md) | `stage/S03-tflite-parser` | Complete | FlatBuffers support, TFLite detector & reader, quantization metadata, `tools/model-gen/tf` |
| **S04** | [`S04-layout-engine.md`](stages/S04-layout-engine.md) | `stage/S04-layout-engine` | Complete | `DotNodeViewer.Layout` pure C# Sugiyama/dagre layered layout + `ModelGraphLayoutAdapter` |
| **S05** | [`S05-ui-iteration-1a-design-system-and-shell.md`](stages/S05-ui-iteration-1a-design-system-and-shell.md) | `stage/S05-ui-design-and-shell` | Complete | `frontend-design` token system, Avalonia shell, file loading, `computer-use` screenshots |
| **S06** | [`S06-ui-iteration-1b-graph-canvas-and-properties.md`](stages/S06-ui-iteration-1b-graph-canvas-and-properties.md) | `stage/S06-ui-graph-canvas` | Complete | Custom `GraphCanvas`, pan/zoom/hit-test, basic node properties sidebar, `computer-use` verification |
| **S07** | [`S07-executorch-parser.md`](stages/S07-executorch-parser.md) | `stage/S07-executorch-parser` | Complete | ExecuTorch `.pte` detector & reader, delegate payloads, `tools/model-gen/torch` |
| **S08** | [`S08-pytorch-zip-pickle-and-torchscript.md`](stages/S08-pytorch-zip-pickle-and-torchscript.md) | `stage/S08-pytorch-torchscript` | Complete | `ZipDirectory`, safe `PickleMachine`, `state_dict` & TorchScript `.pt` reader |
| **S09** | [`S09-pytorch-pt2-export.md`](stages/S09-pytorch-pt2-export.md) | `stage/S09-pytorch-pt2` | Complete | PyTorch `torch.export` `.pt2` archive & `ExportedProgram` JSON reader |
| **S10** | [`S10-keras-and-hdf5.md`](stages/S10-keras-and-hdf5.md) | `stage/S10-keras-and-hdf5` | Complete | Keras v3 `.keras` + legacy `.h5` reader |
| **S11** | [`S11-ui-iteration-2-polish-inspector-and-navigation.md`](stages/S11-ui-iteration-2-polish-inspector-and-navigation.md) | `stage/S11-ui-polish-and-inspector` | Pending | On-demand tensor weight inspector, search, subgraph drill-down, minimap, `computer-use` critique |
| **S12** | [`S12-browser-wasm-aot-and-perf-hardening.md`](stages/S12-browser-wasm-aot-and-perf-hardening.md) | `stage/S12-wasm-aot-and-perf` | Pending | `DotNodeViewer.Browser` WASM head, NativeAOT publish, perf audit, NuGet packaging |
| **S13** | [`S13-avalonia-12-migration.md`](stages/S13-avalonia-12-migration.md) | `stage/S13-avalonia-12-migration` | Optional | Migrate Avalonia `11.3.12` → `12.x` via `avalonia-12-migration` skill |
| **S14** | [`S14-analysis-foundation-and-weight-statistics.md`](stages/S14-analysis-foundation-and-weight-statistics.md) | `stage/S14-analysis-foundation` | Complete | `DotNodeViewer.Analysis` package + streaming weight statistics + `stats` CLI; issues [#35](https://github.com/Artanis1551/dot-node-viewer/issues/35), [#36](https://github.com/Artanis1551/dot-node-viewer/issues/36); epic [#34](https://github.com/Artanis1551/dot-node-viewer/issues/34) |
| **W01** | [`W01-ethos-u-command-stream-unwrapping.md`](../wishes/W01-ethos-u-command-stream-unwrapping.md) | `stage/W01-ethos-u-command-stream` | Complete | On-demand Ethos-U NPU command stream unwrapping (TFLite & ExecuTorch), zero-allocation decoder, address inference, CLI, UI drill-down & live screenshots |
| **W02** | [`W02-visual-subgraph-layout-spatial-indexing.md`](../wishes/W02-visual-subgraph-layout-spatial-indexing.md) | `refactor/visual-subgraph-layout-spatial-indexing` | Complete | Embedded zero-alloc bitset `SpatialGridIndex`, eager immutable `PositionedEdge.Bounds`, thread-safe 1-hop adjacency, `GraphCanvas` buffer reuse, tests & docs |
| **W03** | [`W03-zero-allocation-model-probe-and-zip-directory.md`](../wishes/W03-zero-allocation-model-probe-and-zip-directory.md) | `refactor/W03-zero-allocation-model-probe` | Complete | Unified `ModelProbe` and `ZipDirectory` into zero-allocation single-pass probing seam (PR #13, `0e5fbe3`) |
| **W07** | [`W07-github-pages-documentation-deployment.md`](../wishes/W07-github-pages-documentation-deployment.md) | `infra/github-pages-docs-deployment` | Complete | Automated DocFX & WebAssembly deployment via GitHub Pages (`.github/workflows/docs.yml`), `.nojekyll`, co-hosted `/demo/` |
| **W13** | [`W13-mlir-format-support.md`](../wishes/W13-mlir-format-support.md) | `feature/mlir-format-support` | Complete | MLIR Bytecode (`.mlirbc`) & Textual (`.mlir`) detection and parsing across StableHLO/VHLO, TOSA, Torch-MLIR, Triton, IREE, Linalg; `UInt128` overflow guard, single-`?` dim inference, ADR 0009, 5 committed fixtures & DocFX docs |

---

## Deferred Items (Out-of-Scope Discoveries)

> **Backlog moved to GitHub Issues ([ADR 0011](../adr/0011-github-issues-for-backlog-tracking.md)).** File out-of-scope discoveries with `gh issue create` (label `deferred` + area + priority) and link them in your hand-off entry. Do not append bullets here.

- Browse: `gh issue list --label deferred --state open`
- Analysis initiative: epic [#34](https://github.com/Artanis1551/dot-node-viewer/issues/34)
- Legacy wish briefs (frozen): [`docs/wishes/`](../wishes/README.md)

---

## Stage Completion Entries

### Planning — Analysis Package, Issue Tracking & Roadmap (2026-12-02)
- **Branch:** `docs/analysis-roadmap-and-issue-tracking`
- **What was done:** ADRs [0010](../adr/0010-analysis-package.md) (Analysis package) and [0011](../adr/0011-github-issues-for-backlog-tracking.md) (GitHub Issues tracking); design [`docs/design/analysis-package.md`](../design/analysis-package.md); stage brief [S14](stages/S14-analysis-foundation-and-weight-statistics.md); new skills `github-issue-tracking` and `add-analysis-feature`; `AGENTS.md`, roadmap/wishes READMEs and existing skills updated; labels created and issues [#34–#55](https://github.com/Artanis1551/dot-node-viewer/issues/34) filed (epic #34; Analysis features #35–#49; migrated Proposed wishes W04/W05/W08/W09/W11/W12 as #50–#55).
- **No source code changed.**

### Planning Baseline (Initial Setup)
- **Completed:**
  - Created [`AGENTS.md`](../../AGENTS.md), [`PREREQUISITES.md`](../../PREREQUISITES.md), and [`GLOSSARY.md`](../../GLOSSARY.md).
  - Copied all required skills into `.agents/skills/` (`port-model-format`, `add-test-model`, `csharp-tunit`, `csharp-docs`, `csharp-async`, `analyzing-dotnet-performance`, `frontend-design`, `development-plugin-for-avalonia`, `computer-use`, `grill-with-docs`, `improve-codebase-architecture`).
  - Updated `port-model-format` and `add-test-model` skills to use `DotNodeViewer` naming and `TUnit`.
  - Authored self-contained stage briefs `S00`–`S13` under `docs/roadmap/stages/`.
- **Next Stage:** Run **Stage S00** (`docs/roadmap/stages/S00-bootstrap-and-governance.md`).

### Stage S00 — Bootstrap, Governance & Solution Scaffolding
- **Branch:** `stage/S00-bootstrap-and-governance`
- **Commits:**
  - `3656a87` — `S00: add build props, central package management, and solution scaffolding`
  - `b32087b` — `S00: add foundational ADRs, DocFX site scaffolding, CI workflow, and README`
- **What Was Built:**
  - Created `global.json` pinning the .NET 10 SDK (`10.0.100`, `rollForward: latestFeature`) and configuring `Microsoft.Testing.Platform`.
  - Created `Directory.Build.props` enforcing `net10.0`, `LangVersion: latest`, `Nullable: enable`, `ImplicitUsings: enable`, `TreatWarningsAsErrors: true`, `AnalysisLevel: latest-recommended`, NativeAOT/trimming analyzers (`IsAotCompatible=true`, `IsTrimmable=true`, `EnableTrimAnalyzer=true`, `EnableAotAnalyzer=true`, `GenerateDocumentationFile=true`) on `DotNodeViewer.Core` and `DotNodeViewer.Layout`, and custom MSBuild target `ValidateNoUiDependenciesInCoreAndLayout` blocking any `Avalonia*` or `SkiaSharp*` references in `Core` or `Layout`.
  - Created `Directory.Packages.props` with Central Package Management (`TUnit` `1.76.0`, `Avalonia*` `11.3.12`, `CommunityToolkit.Mvvm` `8.4.0`, `Google.Protobuf` `3.29.3`, `Google.FlatBuffers` `24.3.25`, `FlatSharp.Runtime` `7.8.0`, `PureHDF` `1.0.0-beta.17`, and transitive security bump `Tmds.DBus.Protocol` `0.21.3` for `GHSA-xrw6-gwf8-vvr9`).
  - Created `dot-node-viewer.slnx` and all 9 projects (`DotNodeViewer.Core`, `DotNodeViewer.Layout`, `DotNodeViewer.App`, `DotNodeViewer.Desktop`, `DotNodeViewer.Browser`, `DotNodeViewer.Cli`, `DotNodeViewer.Core.Tests`, `DotNodeViewer.Layout.Tests`, `DotNodeViewer.App.Tests`) with XML-documented baseline types and smoke `[Test]` methods.
  - Updated `.gitignore` to ignore `.model-cache/`, `tools/model-gen/**/.venv/`, `__pycache__/`, `docs/site/_site/`, and `docs/site/api/*.yml`.
  - Added `.config/dotnet-tools.json` registering `docfx` (`2.78.3`) and `.github/workflows/ci.yml` running build, TUnit tests, and DocFX build on Ubuntu.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) with project vision, architectural highlights, solution structure, quick start commands, and documentation links.
  - Created `docs/site/docfx.json`, `docs/site/toc.yml`, `docs/site/index.md`, `docs/site/api/index.md`, `docs/site/articles/toc.yml`, and Diátaxis articles (`getting-started.md`, `library/unified-graph-ir.md`, `formats/overview.md`, `cli/reference.md`, `visualizer/user-guide.md`).
- **New ADRs Recorded:**
  - [`docs/adr/0001-hybrid-parsing-and-encapsulation.md`](../adr/0001-hybrid-parsing-and-encapsulation.md)
  - [`docs/adr/0002-immutable-record-ir.md`](../adr/0002-immutable-record-ir.md)
  - [`docs/adr/0003-lazy-weight-slices.md`](../adr/0003-lazy-weight-slices.md)
  - [`docs/adr/0004-tunit.md`](../adr/0004-tunit.md)
  - [`docs/adr/0005-avalonia-version.md`](../adr/0005-avalonia-version.md)
- **Deviations & Known Limitations:**
  - In .NET 10 SDK (`10.0.113`) with `"test": { "runner": "Microsoft.Testing.Platform" }` in `global.json`, `dotnet test` requires `--solution dot-node-viewer.slnx` when specifying a solution explicitly (`dotnet test --solution dot-node-viewer.slnx -c Release` or `dotnet test -c Release`).
  - Added `tests/TestEnvironmentInitializer.cs` (linked into all `*.Tests` projects via `Directory.Build.props`) and `DisableAvaloniaBuildTelemetry` target so builds and `Microsoft.Testing.Platform` runs remain hermetic in read-only `$HOME/.local` sandbox environments.
  - `DotNodeViewer.Browser` is stubbed as a `net10.0` library referencing `DotNodeViewer.App` and `Avalonia.Browser` until the `wasm-tools` workload and `net10.0-browser` head are activated in Stage S12.
- **Test Count:** 3 passed (`DotNodeViewer.Core.Tests`: 1, `DotNodeViewer.Layout.Tests`: 1, `DotNodeViewer.App.Tests`: 1), 0 failed, 0 skipped.
- **Screenshots Taken:** None (no UI changes in Stage S00).
- **Verification Commands Run:**
  - `dotnet tool restore`
  - `dotnet build dot-node-viewer.slnx -c Release`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
  - `grep -r "NetronNet" .agents/` (no matches)
- **Next Stage:** Run **Stage S01** (`docs/roadmap/stages/S01-core-ir-harness-and-cli.md`).

### Stage S01 — Core IR, Abstractions, Test Harness & Snapshot CLI
- **Branch:** `stage/S01-core-ir-harness-and-cli`
- **Commits:**
  - `a88de35` — `S01: add Unified Graph IR records and ADR 0006`
  - `d2f59d9` — `S01: add abstractions and RandomAccessSource`
  - `c44e958` — `S01: add ModelFixtureLoader, manifest tests, and snapshot CLI`
  - *(final commit)* — `S01: update README, DocFX site, and PROGRESS.md`
- **What Was Built:**
  - Implemented the frozen public Unified Graph IR in `src/DotNodeViewer.Core/Ir/` with complete XML documentation:
    - `ModelGraph`, `ModelFormatInfo`, `ModelFormatId`, `Subgraph`, `GraphNode`, `OperatorInfo`, `OperatorCategory`, `NodePort`, `GraphPort`
    - `TensorEdge`, `TensorKind`, `TensorDescriptor`, `DataType`, `TensorShape`, and closed union `TensorDimension` (`Fixed`, `Symbolic`, `Dynamic`)
    - Closed union `QuantizationInfo` (`AffineQuantization`, `BlockQuantization`)
    - Closed union `TensorDataSource` (`TensorDataSlice`, `ExternalTensorDataReference`) and `TensorDataEncoding` (`Raw`, `VarintPacked`)
    - `NodeAttribute` and 13-case closed union `AttributeValue` (`Int64`, `Float64`, `Bool`, `String`, `Int64List`, `Float64List`, `StringList`, `DataTypeValue`, `ShapeValue`, `Tensor`, `Graph`, `GraphList`, `Bytes`)
    - `ParseDiagnostic` and `DiagnosticSeverity`
  - Implemented public parser and inspection abstractions in `src/DotNodeViewer.Core/Abstractions/`:
    - `IModelFormatDetector`, `IModelFormatReader`, `ModelProbe` (64-byte header peek, normalized file extension, lazy ZIP central-directory entry listing, always restoring `Stream.Position`), `ModelFormatRegistry` (reflection-free registration, detection, and `ReadAsync`), `ModelReadOptions`, `ModelParseException` (with `FileOffset` and `Context`), `GraphIndex` (lazy producer/consumer and 1-hop upstream/downstream lookup), and `TensorDataLoader` (zero-allocation on-demand slice reading).
  - Implemented internal I/O primitives in `src/DotNodeViewer.Core/IO/`:
    - `RandomAccessSource`: LRU 64 KB page cache backed by `ArrayPool<byte>.Shared` over a seekable `Stream` with `GetSpan`, `ReadExactly`, and primitive readers, throwing `ModelParseException` on non-seekable or out-of-bounds reads.
    - `BinaryCursor`: bounds-checked sequential `BinaryPrimitives` span reader tracking `FileOffset`.
  - Implemented the manifest-driven TUnit test harness in `tests/DotNodeViewer.Core.Tests/`:
    - `ModelFixtureLoader`, `SnapshotBuilder`, `HarnessJsonContext` (source-generated JSON serialization for `models.manifest.json` and `*.expected.json`), `AllocationProbe` (`GC.GetAllocatedBytesForCurrentThread()`), `ModelManifestTests.ParseRegisteredModel_MatchesExpectedTopology` (`[Test]` + `[MethodDataSource]`), `PublicApiEncapsulationTests`, and unit tests for IR records, `ModelProbe`, `ModelFormatRegistry`, `GraphIndex`, `TensorDataLoader`, `RandomAccessSource`, and `BinaryCursor`.
    - Initialized `tests/DotNodeViewer.Core.Tests/Fixtures/models.manifest.json` (`{"schemaVersion": 1, "models": []}`).
  - Implemented `tools/DotNodeViewer.Cli/` (`detect <file>`, `inspect <file>`, and `snapshot <file> --id <model-id>`) with NativeAOT-compatible source-generated JSON snapshot output.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) with programmatic `DotNodeViewer.Core` usage examples, `DotNodeViewer.Cli` command reference, and NativeAOT publish instructions.
  - Expanded [`docs/site/articles/library/unified-graph-ir.md`](../site/articles/library/unified-graph-ir.md) with comprehensive reference and C# usage examples for `ModelGraph`, `Subgraph`, `GraphNode`, `TensorEdge`, `TensorShape`, `TensorDataSlice`, `ModelFormatRegistry`, `GraphIndex`, and `TensorDataLoader`.
  - Expanded [`docs/site/articles/cli/reference.md`](../site/articles/cli/reference.md) with complete `detect`, `inspect`, and `snapshot` usage and exit codes.
- **New ADRs Recorded:**
  - [`docs/adr/0006-ir-v1.md`](../adr/0006-ir-v1.md) — Frozen v1 Unified Graph IR & Format Abstraction Contract.
- **Deviations & Known Limitations:**
  - None. When `models.manifest.json` has an empty `models` array in Stage S01, `ModelManifestTests.GetRegisteredModels()` yields a single `null` sentinel so TUnit executes `ParseRegisteredModel_MatchesExpectedTopology` and validates the manifest schema; once Stage S02 registers ONNX fixtures, `GetRegisteredModels()` yields each registered `ModelManifestEntry`.
- **Test Count:** 19 passed (`DotNodeViewer.Core.Tests`: 17, `DotNodeViewer.Layout.Tests`: 1, `DotNodeViewer.App.Tests`: 1), 0 failed, 0 skipped.
- **Screenshots Taken:** None (no UI changes in Stage S01).
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true`
  - `./tools/DotNodeViewer.Cli/bin/Release/net10.0/linux-x64/publish/DotNodeViewer.Cli --help`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Run **Stage S02** (`docs/roadmap/stages/S02-onnx-parser-and-model-gen.md`).

### Stage S02 — ONNX Parser, Protobuf Streaming & Model-Generation Framework
- **Branch:** `stage/S02-onnx-parser`
- **Commits:**
  - `afaaf1c` — `S02: add streaming ProtoReader`
  - `98d13f8` — `S02: implement ONNX detector, reader, and operator catalog`
  - `560fa7e` — `S02: add ONNX model-gen, fixtures, and golden snapshots`
  - *(final commit)* — `S02: update README, DocFX site, and PROGRESS.md`
- **What Was Built:**
  - Implemented `ProtoReader` (`src/DotNodeViewer.Core/IO/ProtoReader.cs`, `internal`) over `RandomAccessSource` with nested message limit tracking (`PushMessageLimit` / `PushLimit` / `PopLimit`), varint and fixed-width primitive decoding, packed/unpacked repeated field readers, `SkipField`, and zero-allocation `CaptureLengthDelimitedRange` / `CaptureLengthDelimitedSlice` so raw tensor payloads are recorded by offset/length and skipped in $O(1)$ without allocating `byte[]` buffers.
  - Implemented the ONNX format parser under `src/DotNodeViewer.Core/Formats/Onnx/` (`internal`) and registered it in `ModelFormatRegistry.Default`:
    - `OnnxFormatDetector`: non-destructive bounded Protobuf tag-walk validating `ModelProto` (`ir_version`, `graph`, `opset_import`, and header fields) while rejecting ZIP, HDF5, FlatBuffers (`TFL3`/`ET12`), and Pickle signatures and restoring `Stream.Position`.
    - `OnnxFormatReader`: streams `ModelProto`, `GraphProto`, `NodeProto`, `AttributeProto`, `TensorProto`, `SparseTensorProto`, `ValueInfoProto`, `TypeProto`, `TensorShapeProto`, and `FunctionProto` into `ModelGraph`, filtering initializers out of `GraphInput` ports for ONNX IR v3 compatibility, mapping `Fixed`/`Symbolic`/`Dynamic` dimensions and unranked/scalar shapes, capturing `raw_data` (`Raw`), packed `float_data`/`double_data` (`Raw`), packed `int32_data`/`int64_data`/`uint64_data` (`VarintPacked`), and `external_data` (`ExternalTensorDataReference`), and recursively parsing control-flow subgraphs (`If`, `Loop`, `Scan`) into `AttributeValue.Graph` / `GraphList`.
    - `OnnxOperatorCatalog`: maps standard `ai.onnx` operators to `OperatorCategory`, formal input/output port names (`X`, `W`, `B`, `Y`, `A`, `C`, etc.), and `TensorProto.DataType` codes to `DataType`.
  - Created the deterministic ONNX Python model-generation toolchain (`tools/model-gen/onnx/requirements.txt` with `onnx==1.17.0`, `numpy==1.26.4`, `protobuf==5.29.3`, and `tools/model-gen/onnx/gen_onnx.py`) emitting both `.onnx` binaries and independent `.truth.json` ground-truth metadata.
  - Staged and registered 4 committed fixtures (`tiny_mlp.onnx`, `tiny_cnn_dynamic_batch.onnx`, `if_subgraph.onnx`, `external_data.onnx` + `external_data.bin`) and 1 cached fixture (`mobilenetv2-7.onnx`, 14.2 MB from the ONNX Model Zoo) in `tests/DotNodeViewer.Core.Tests/Fixtures/models.manifest.json` with golden `.expected.json` snapshots verified against `.truth.json`.
  - Added `ProtoReaderTests`, `Synthetic/OnnxSyntheticTests` (all 4 mandatory `port-model-format` tests), and `Formats/OnnxModelTests` (control-flow subgraphs, external data references, `.truth.json` cross-checks, and `mobilenetv2-7.onnx` `< 10%` allocation budget test).
  - **Pattern Established for Subsequent Format Stages (`S03`, `S07`–`S10`):**
    1. Keep all format-specific wire readers and catalogs `internal` under `DotNodeViewer.Core.Formats.<Format>` and register in `ModelFormatRegistry.CreateDefault()`.
    2. Collect raw graph/function items during wire traversal and resolve `TensorEdge` references after reading the container so field ordering on the wire never affects port or opset resolution.
    3. Emit deterministic `<stem>.truth.json` files alongside generated fixtures in `tools/model-gen/<toolchain>/` and assert in `Formats/<Format>ModelTests.cs` that `.expected.json` snapshots match `.truth.json`.
- **`README.md` & `docs/site/` Updates:**
  - Added the Supported Model Formats table to root [`README.md`](../../README.md) highlighting ONNX support.
  - Added [`docs/site/articles/formats/onnx.md`](../site/articles/formats/onnx.md) and linked it in [`docs/site/articles/formats/overview.md`](../site/articles/formats/overview.md) and [`docs/site/articles/toc.yml`](../site/articles/toc.yml).
- **New ADRs Recorded:**
  - None (strictly followed ADRs `0001`–`0006`).
- **Deviations & Known Limitations:**
  - In `github.com/onnx/models` on `main`, `mobilenetv2-7.onnx` resides under `validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx`; registered that canonical URL in `models.manifest.json`.
- **Test Count:** 36 passed (`DotNodeViewer.Core.Tests`: 34, `DotNodeViewer.Layout.Tests`: 1, `DotNodeViewer.App.Tests`: 1), 0 failed, 0 skipped.
- **Screenshots Taken:** None (no UI changes in Stage S02).
- **Verification Commands Run:**
  - `tools/model-gen/onnx/.venv/bin/python tools/model-gen/onnx/gen_onnx.py`
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true --no-restore`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Run **Stage S03** (`docs/roadmap/stages/S03-tflite-parser-and-flatbuffers.md`).

### Stage S03 — TFLite Parser & FlatBuffers Support
- **Branch:** `stage/S03-tflite-parser`
- **Commits:**
  - `e03b969` — `S03: add FlatBuffers reading support`
  - `22c0d77` — `S03: implement TFLite detector, reader, and quantization mapping`
  - `e261c3a` — `S03: add TFLite model-gen, fixtures, and golden snapshots`
  - *(final commit)* — `S03: update README, DocFX site, and PROGRESS.md`
- **What Was Built:**
  - Implemented `FlatBufferTable` (`src/DotNodeViewer.Core/IO/FlatBuffers/FlatBufferTable.cs`, `internal`) providing bounds-checked FlatBuffers vtable/table/vector/union reading over `RandomAccessSource` and zero-allocation `CaptureByteVectorSlice` for extracting `TensorDataSlice` byte ranges without reading payload bytes onto the managed heap.
  - Implemented the TensorFlow Lite (`TFL3`) parser under `src/DotNodeViewer.Core/Formats/Tflite/` (`internal`) and registered it in `ModelFormatRegistry.Default`:
    - `TfliteFormatDetector`: validates the `TFL3` file identifier at bytes `4..8`, root table offset at `0..4`, and root vtable bounds while restoring `Stream.Position`.
    - `TfliteFormatReader`: decodes `operator_codes` (`builtin_code` vs `deprecated_builtin_code`, `version`, and `custom_code`), `buffers` (both inline `Buffer.data` byte vectors and v3c `offset`/`size` fields as lazy `TensorDataSlice` references), `subgraphs` (`tensors`, `inputs`, `outputs`, `operators`, `name`), `shape` and `shape_signature` (`-1` mapped to `TensorDimension.Dynamic`), `QuantizationParameters` (`scale`, `zero_point`, `quantized_dimension` mapped to `AffineQuantization`), `builtin_options` (including `padding`, `strides`, `dilations`, `depth_multiplier`, `filter_size`, `fused_activation_function`, `keep_dims`, `axis`, `new_shape`, etc.), `IF`/`WHILE`/`CALL_ONCE` nested `AttributeValue.Graph` attributes, and `CUSTOM` delegate operators (`custom_code` and `custom_options` as `AttributeValue.Bytes(TensorDataSlice)`).
    - `TfliteOperatorCatalog`: maps TFLite `BuiltinOperator` codes to canonical operator names, `OperatorCategory`, formal port names, and `DataType`.
  - Created `tools/model-gen/tf/requirements.txt` (`tensorflow-cpu==2.18.0`, `keras==3.8.0`, `h5py==3.12.1`, `numpy==1.26.4`) and `tools/model-gen/tf/gen_tflite.py` generating `tiny_cnn_float.tflite`, `tiny_cnn_int8.tflite`, `tiny_while.tflite` and independent `.truth.json` ground-truth metadata.
  - Staged and registered 3 committed fixtures (`tiny_cnn_float.tflite`, `tiny_cnn_int8.tflite`, `tiny_while.tflite`) and 1 cached fixture (`mobilenet_v2_1.0_224_quant.tflite`, 3.6 MB from `google-coral/test_data`) in `tests/DotNodeViewer.Core.Tests/Fixtures/models.manifest.json` with golden `.expected.json` snapshots verified against `.truth.json`.
  - Added `FlatBufferTableTests`, `Synthetic/TfliteSyntheticTests`, and `Formats/TfliteModelTests`.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) supported-formats table with TensorFlow Lite (`TFL3`).
  - Added [`docs/site/articles/formats/tflite.md`](../site/articles/formats/tflite.md) and linked it in [`docs/site/articles/formats/overview.md`](../site/articles/formats/overview.md) and [`docs/site/articles/toc.yml`](../site/articles/toc.yml).
- **New ADRs Recorded:**
  - None (strictly followed ADRs `0001`–`0006`).
- **Deviations & Known Limitations:**
  - None.
- **Test Count:** 52 passed (`DotNodeViewer.Core.Tests`: 50, `DotNodeViewer.Layout.Tests`: 1, `DotNodeViewer.App.Tests`: 1), 0 failed, 0 skipped.
- **Screenshots Taken:** None (no UI changes in Stage S03).
- **Verification Commands Run:**
  - `tools/model-gen/tf/.venv/bin/python tools/model-gen/tf/gen_tflite.py`
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true --no-restore`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Run **Stage S04** (`docs/roadmap/stages/S04-layout-engine.md`).

### Stage S04 — Layout Engine (`DotNodeViewer.Layout`)
- **Branch:** `stage/S04-layout-engine`
- **Commits:**
  - `b3be57b` — `S04: implement Sugiyama layout engine with Brandes-Kopf coordinates and edge routing`
  - `63f397e` — `S04: add ModelGraphLayoutAdapter and layout tests`
  - *(final commit)* — `S04: update README, DocFX site, and PROGRESS.md`
- **What Was Built:**
  - Implemented the pure C# Sugiyama/dagre layered graph layout engine in `src/DotNodeViewer.Layout/` (`IGraphLayoutEngine`, `SugiyamaLayoutEngine`, `SugiyamaPipeline`):
    - Input/output geometry and graph models: `LayoutDirection` (`TopToBottom`, `LeftToRight`), `LayoutPoint`, `BoundingBox` (with `Intersects` and `Contains`), `CubicBezierSegment`, `LayoutOptions`, `LayoutPort`, `LayoutNode`, `LayoutEdge`, `LayoutGraph`, `PositionedPort`, `PositionedNode`, `PositionedEdge`, and `PositionedGraph`.
    - Six-stage Sugiyama pipeline over compact integer-indexed arrays:
      1. Iterative (stack-safe) DFS feedback arc set cycle removal (`RemoveCycles`).
      2. Kahn's topological longest-path layer ranking followed by tight-tree slack refinement (`AssignLayers`).
      3. Multi-layer edge normalization inserting dummy routing vertices for `rankDelta > 1` (`NormalizeAndBuildLayers`).
      4. Alternating top-down / bottom-up port-aware barycenter crossing minimization sweeps with adjacent-exchange transpose refinement (`MinimizeCrossings`).
      5. Directional Brandes–Köpf median coordinate alignment with 1D non-overlapping block compaction (`AssignCoordinates`).
      6. Port anchor resolution, dummy-chain polyline & cubic Bézier spline routing, midpoint label anchor computation, and reversed cycle endpoint restoration (`BuildPositionedGraph`).
  - Implemented `ITextMeasurer` and `MonospaceTextMeasurer` (`src/DotNodeViewer.Layout/ITextMeasurer.cs`) providing a UI-free text measurement seam.
  - Implemented `ModelGraphLayoutAdapter` and `VisualSubgraphLayout` (`src/DotNodeViewer.Layout/ModelGraphLayoutAdapter.cs`, `VisualSubgraphLayout.cs`):
    - Collapses static `TensorKind.Initializer` and `TensorKind.Constant` inputs into `CollapsedParameterSlot` rows inside operator node cards.
    - Represents `Subgraph.Inputs` and `Subgraph.Outputs` as compact `VisualNodeKind.GraphInput` / `GraphOutput` terminal pills.
    - Surfaces fused activation attributes (`fused_activation_function` / `activation`) as `VisualNode.FusedActivationBadge`.
  - Added `SugiyamaLayoutEngineTests` (determinism, `TopToBottom` and `LeftToRight` DAG flow and non-overlap, 2-node/3-node/self-loop cycle resilience, and 5,000-node `< 1,000 ms` performance budget test) and `ModelGraphLayoutAdapterTests` (real-fixture layout verification across all committed ONNX and TFLite models).
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) with a `Layout Engine (DotNodeViewer.Layout)` overview and programmatic example.
  - Added [`docs/site/articles/library/layout-engine.md`](../site/articles/library/layout-engine.md) and linked it in [`docs/site/articles/toc.yml`](../site/articles/toc.yml).
- **New ADRs Recorded:**
  - [`docs/adr/0007-isolated-model-test-ci-jobs-and-pipeline-reporting.md`](../adr/0007-isolated-model-test-ci-jobs-and-pipeline-reporting.md) — Isolated Model Test CI Jobs and Pipeline Inspection Reporting.
- **Deviations & Known Limitations:**
  - None.
- **Test Count:** 64 passed (`DotNodeViewer.Core.Tests`: 50, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 1), 0 failed, 0 skipped.
- **Screenshots Taken:** None (no UI changes in Stage S04).
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Run **Stage S05** (`docs/roadmap/stages/S05-ui-iteration-1a-design-system-and-shell.md`).

### Stage S05 — UI Iteration 1a: Design System & Avalonia App Shell
- **Branch:** `stage/S05-ui-design-and-shell`
- **Commits:**
  - `9ad2120` — `S05: author design-system.md`
  - `ed36764` — `S05: implement Avalonia theme tokens, MainWindow shell, and headless tests`
  - `eb88d13` — `S05: add live desktop verification harness and screenshots`
  - *(final commit)* — `S05: update README, DocFX site, and PROGRESS.md`
- **What Was Built:**
  - Authored the Design System and UI identity specification in [`docs/design/design-system.md`](../design/design-system.md) following `frontend-design` and Avalonia token architecture, calibrated against common AI cliches, reviewed with user approval, and tailored for both ML and edge/embedded firmware engineers:
    - Base palette tokens: Deep Graphite (`#12151B`) / Charcoal Slate (`#1A1F29`) for Dark theme and Slate Porcelain (`#F8FAFC`) / White (`#FFFFFF`) for Light theme.
    - Colorblind-checked semantic palette for all 12 `OperatorCategory` enum values (`Layer`, `Activation`, `Normalization`, `Pooling`, `Quantization`, `Shape`, `Tensor`, `Constant`, `ControlFlow`, `Data`, `Custom`, `Unknown`).
    - Dedicated quantization scheme badges: `INT8`/`UINT8` (hardware acceleration green), `FP32` (slate), `FP16`/`BF16` (cyan), and `INT4` (purple).
    - Proportional sans-serif and tabular monospace font stacks and explicit type scale.
  - Implemented the theme token dictionaries in `src/DotNodeViewer.App/Themes/`:
    - `Tokens.axaml`: Canvas background, surface base/elevated, border, text primary/secondary, accent, and danger/warning/success brushes with `ThemeDictionaries` (`Default` for Dark and `Light`).
    - `NodePalette.axaml`: SolidColorBrush tokens for all 12 operator categories and quantization badges.
  - Implemented the Avalonia application shell (`src/DotNodeViewer.App/` and `src/DotNodeViewer.Desktop/`):
    - `App.axaml` and `App.axaml.cs`: Configures `FluentTheme`, merges theme token dictionaries, and wires desktop lifetime to `MainWindow` and `MainWindowViewModel`.
    - CLI Model Launch Argument: Passing a model file path to `DotNodeViewer.Desktop` (e.g., `dotnet run --project src/DotNodeViewer.Desktop -- <path-to-model>`) automatically streams, parses, and renders that model upon window launch.
    - `MainWindowViewModel`: Built with `CommunityToolkit.Mvvm` (`[ObservableProperty]`, `[RelayCommand]`), background model loading pipeline with `FileStream`, `ModelFormatRegistry.Default.ReadAsync`, and `ModelGraphLayoutAdapter.Default.CreateLayout`, dynamic theme toggling (`Dark` vs `Light`), error handling, recent models tracking, and subgraph switching.
    - `MainWindow.axaml` and `MainWindow.axaml.cs`: Top toolbar (brand mark, `Open Model...`, subgraph dropdown, theme toggle), drop target with drag-and-drop handling via `e.DataTransfer.TryGetFiles()`, inviting empty state with quick sample launchers, actionable error overlay with hex byte offsets, and Model Overview Card (format badge, producer, metrics grid, inputs/outputs lists with shapes and quantization badges, and operator category distribution).
    - Accessibility / AT-SPI: Assigned `AutomationProperties.Name` and `AutomationProperties.AutomationId` across interactive controls (`OpenModelButton`, `ThemeToggleButton`, `SubgraphSelector`, `ModelSummaryPanel`, `ErrorBanner`).
  - Added unit and headless integration tests in `tests/DotNodeViewer.App.Tests/MainWindowViewModelTests.cs`:
    - Verified initial empty state contract.
    - Verified opening committed ONNX models (`tiny_mlp.onnx`, `tiny_cnn_dynamic_batch.onnx`).
    - Verified opening committed quantized TFLite model (`tiny_cnn_int8.tflite`) and asserting `INT8` badges and scale/zero-point parameters.
    - Verified error state populating `ModelParseException` file offset and context cleanly.
    - Verified theme toggling (`Dark` <-> `Light`).
    - Verified subgraph selection.
  - Created `tools/desktop_harness.py` for live X11/AT-SPI window capture and automation.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) with a new Desktop Visualizer section, CLI launch arguments, visualizer feature list, and embedded shell screenshots.
  - Authored Diátaxis How-To guide in [`docs/site/articles/visualizer/user-guide.md`](../site/articles/visualizer/user-guide.md) with tutorials and screenshots for desktop launch, file loading, telemetry inspection, and theme toggling.
  - Added `resource` pattern in `docs/site/docfx.json` and mirrored screenshots to `docs/site/images/s05/`.
- **New ADRs Recorded:**
  - None (strictly followed ADRs `0001`–`0007`).
- **Deviations & Known Limitations:**
  - None.
- **Test Count:** 74 passed (`DotNodeViewer.Core.Tests`: 50, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 11), 0 failed, 0 skipped.
- **Screenshots Taken:**
  - [Empty State (Dark)](../screenshots/S05/01-empty-state-dark.png)
  - [Loaded ONNX Dynamic Batch Model (Dark)](../screenshots/S05/02-loaded-onnx-dark.png)
  - [Loaded Quantized TFLite Model (Dark)](../screenshots/S05/03-loaded-tflite-int8-dark.png)
  - [Loaded Quantized TFLite Model (Light)](../screenshots/S05/04-loaded-tflite-int8-light.png)
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `DISPLAY=:0 python3 tools/desktop_harness.py capture docs/screenshots/S05/01-empty-state-dark.png`
  - `DISPLAY=:0 python3 tools/desktop_harness.py capture docs/screenshots/S05/02-loaded-onnx-dark.png`
  - `DISPLAY=:0 python3 tools/desktop_harness.py capture docs/screenshots/S05/03-loaded-tflite-int8-dark.png`
  - `DISPLAY=:0 python3 tools/desktop_harness.py capture docs/screenshots/S05/04-loaded-tflite-int8-light.png`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Run **Stage S06** (`docs/roadmap/stages/S06-ui-iteration-1b-graph-canvas-and-properties.md`).

### Stage S06 — UI Iteration 1b: Graph Canvas & Basic Node Properties
- **Branch:** `stage/S06-ui-graph-canvas`
- **Commits:**
  - `087eae4` — `S06: implement custom GraphCanvas with pan/zoom and spatial hit-testing`
  - `7c2020b` — `S06: add PropertiesPanelView v1 and wire to MainWindow`
  - `b2fa2c7` — `S06: add headless render tests and computer-use screenshots`
  - `2deb3e8` — `S06: update README, DocFX site, and PROGRESS.md`
  - *(current commit)* — `S06: dynamic sizing of node boxes, robust parameter row layouts, touchpad pinch, scroll wheel zoom/pan, and keyboard shortcuts`
- **What Was Built:**
  - Implemented `AvaloniaTextMeasurer` (`src/DotNodeViewer.App/Rendering/AvaloniaTextMeasurer.cs`) implementing `ITextMeasurer` via Avalonia's `FormattedText` text engine with bounding cache and safe fallback, guaranteeing node widths in layout calculation match rendered font metrics on the active platform.
  - Implemented `SpatialGridIndex` (`src/DotNodeViewer.App/Rendering/SpatialGridIndex.cs`) providing $O(1)$ spatial hash lookups over `VisualNode` bounding boxes for pointer hit-testing and viewport region culling.
  - Implemented `GraphCanvas` (`src/DotNodeViewer.App/Controls/GraphCanvas.cs`):
    - Direct immediate-mode rendering via Avalonia's `DrawingContext` with zero control-per-node allocations.
    - Viewport culling skips non-visible nodes and Bézier curves.
    - Multi-tiered Level-of-Detail (LOD): degrades fine labels and subtitle strings at low zoom levels to sustain 60 fps rendering on large models (`mobilenetv2`).
    - Full interaction suite:
      - Smooth panning via left-click canvas background drag, middle/right button drag anywhere, Shift + scroll wheel, two-finger scroll gesture, and keyboard arrow keys (`Left`, `Right`, `Up`, `Down`).
      - Zoom-around-cursor via `Ctrl` + mouse wheel, unmodified mouse wheel, touchpad pinch gesture (`PinchGestureRecognizer` / `Gestures.PinchEvent` with `ScaleOrigin`), touchpad magnify (`PointerTouchPadGestureMagnifyEvent`), keyboard shortcuts (`Ctrl` + `+`/`=`, `Ctrl` + `-`, `Ctrl` + `0`), and floating HUD buttons.
    - Dynamic sizing & visual clutter fixes in `ModelGraphLayoutAdapter.cs`:
      - Dynamic node width calculation accurately measuring port name, margin, summary pill, and quantization badge to prevent line-wrapping or overlapping adjacent elements.
      - Dynamic terminal pill height: expands to 46px when subtitle/shape is present to guarantee clean vertical clearance between title and subtitle.
      - Increased layer separation to 68px for clean Bézier spline flow and edge shape callout breathing room.
      - Clean single-badge quantization rendering without duplicate suffixes.
    - Rounded operator node cards using design tokens with colorblind-checked `OperatorCategory` header bands, titles, subtitles, collapsed initializer parameter rows (`W · float32 [64, 3, 3, 3]`), and fused activation badges (`+ RELU`).
    - Cubic Bézier spline routing with directional arrowheads, tensor shape pills, and emerald green hardware acceleration indicators for quantized activations (`INT8` / `UINT8`).
    - Spatial hit-testing for hover highlights and click-to-select.
  - Implemented Basic Properties Sidebar v1 (`src/DotNodeViewer.App/Views/PropertiesPanelView.axaml` and `PropertiesPanelView.axaml.cs`):
    - **When no node is selected (Graph Overview):** Displays format badge, producer, active subgraph, primary metrics (total nodes, edges, tensors, quantized tensors), inputs and outputs lists with dimensions and quantization parameters, and category distribution.
    - **When a node is selected (Node Inspector v1):** Displays operator name, category badge, domain/version, typed attributes list (`Int64[]`, `Float64`, `String`, `TensorShape`), input connections distinguishing runtime activations from initializer weights, output tensor descriptors with affine quantization parameters, and a deselect action (`✕`).
  - Added unit, integration, and headless rendering tests in `tests/DotNodeViewer.App.Tests/`:
    - `SpatialGridIndexTests`: bounds checking, corner hits, miss detection, and region deduplication.
    - `AvaloniaTextMeasurerTests`: positive metrics, bold weight widening, null/empty safety.
    - `GraphCanvasTests`: default state, zoom commands and percent formatting, `ScreenToWorld` / `WorldToScreen` roundtrip accuracy, headless bitmap render of `tiny_mlp.onnx` and `tiny_cnn_int8.tflite` to `RenderTargetBitmap`, node selection, attributes inspection, deselect reset, and keyboard (`Ctrl`+`+`, `Ctrl`+`-`, `Ctrl`+`0`, arrows) / pointer wheel / pinch gesture navigation tests.
  - Extended live desktop verification harness (`tools/desktop_harness.py`) with `click-ratio`, `drag-ratio`, `scroll`, `key-combo`, and window navigation.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) visualizer feature list and added interactive graph canvas and properties inspector screenshots.
  - Updated [`docs/site/articles/visualizer/user-guide.md`](../site/articles/visualizer/user-guide.md) with canvas navigation instructions, semantic operator card visuals, edge callouts, and the contextual properties sidebar.
  - Authored Diátaxis How-To article [`docs/site/articles/visualizer/embedding-controls.md`](../site/articles/visualizer/embedding-controls.md) demonstrating how .NET developers can embed `GraphCanvas` in their own Avalonia apps, and linked it in `docs/site/articles/toc.yml`.
  - Mirrored live UI screenshots to `docs/site/images/s06/` and verified `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors` passes with 0 warnings.
- **New ADRs Recorded:**
  - None (strictly followed ADRs `0001`–`0007`).
- **Deviations & Known Limitations:**
  - None.
- **Test Count:** 86 passed (`DotNodeViewer.Core.Tests`: 50, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 23), 0 failed, 0 skipped.
- **Screenshots Taken:**
  - [Interactive Graph Canvas Dark (ONNX Dynamic Batch)](../screenshots/S06/01-canvas-onnx-dynamic-batch.png)
  - [Node Inspector Sidebar with Selected Node](../screenshots/S06/02-canvas-node-selected-properties.png)
  - [Quantized TFLite INT8 Graph with Quantized Callouts](../screenshots/S06/03-canvas-tflite-quantized-int8.png)
  - [Level-of-Detail (LOD) Zoomed Out Canvas](../screenshots/S06/04-canvas-lod-zoomed-out.png)
  - [Light Theme Canvas](../screenshots/S06/05-canvas-light-theme.png)
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `DISPLAY=:0 dotnet run --project src/DotNodeViewer.Desktop -c Release --no-restore -- tests/DotNodeViewer.Core.Tests/Fixtures/onnx/tiny_cnn_dynamic_batch.onnx`
  - `DISPLAY=:0 python3 tools/desktop_harness.py capture docs/screenshots/S06/01-canvas-onnx-dynamic-batch.png`
  - `DISPLAY=:0 python3 tools/desktop_harness.py click-ratio 0.35 0.35`
  - `DISPLAY=:0 python3 tools/desktop_harness.py capture docs/screenshots/S06/02-canvas-node-selected-properties.png`
  - `DISPLAY=:0 python3 tools/desktop_harness.py scroll down 0.35 0.35 10`
  - `DISPLAY=:0 python3 tools/desktop_harness.py capture docs/screenshots/S06/04-canvas-lod-zoomed-out.png`
  - `DISPLAY=:0 python3 tools/desktop_harness.py click-ratio 0.94 0.03`
  - `DISPLAY=:0 python3 tools/desktop_harness.py capture docs/screenshots/S06/05-canvas-light-theme.png`
  - `DISPLAY=:0 dotnet run --project src/DotNodeViewer.Desktop -c Release --no-restore -- tests/DotNodeViewer.Core.Tests/Fixtures/tflite/tiny_cnn_int8.tflite`
  - `DISPLAY=:0 python3 tools/desktop_harness.py capture docs/screenshots/S06/03-canvas-tflite-quantized-int8.png`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Optional checkpoint: run `.agents/skills/improve-codebase-architecture/SKILL.md` before proceeding to **Stage S07** (`docs/roadmap/stages/S07-executorch-parser.md`).

### Stage S07 — ExecuTorch Parser (`.pte`)
- **Branch:** `stage/S07-executorch-parser`
- **Commits:**
  - `S07: add ExecuTorch detector, reader, and operator catalog`
  - `S07: add torch/executorch model-gen, fixtures, and golden snapshots`
  - `S07: add synthetic and model integration tests`
  - `S07: update README, DocFX site, CI, and PROGRESS.md`
- **What Was Built:**
  - Implemented the ExecuTorch format parser under `src/DotNodeViewer.Core/Formats/ExecuTorch/` (`internal`) and registered it in `ModelFormatRegistry.Default`:
    - `ExecuTorchFormatDetector`: detects `ET12` (and `ET1x` with version diagnostic) file identifiers at bytes `4..8`, validates FlatBuffer root table and vtable offsets, and inspects optional extended headers (`eh00` at byte offset `8`) without modifying `stream.Position`.
    - `ExecuTorchFormatReader`:
      - Decodes `Program.execution_plan[]` into `Subgraph` instances.
      - Decodes `Program.values[]` (`EValue` union: `Tensor`, `Int`, `Double`, `Bool`, `String`, `IntList`, `DoubleList`, `BoolList`, `TensorList`).
      - Resolves `Tensor` metadata: scalar type mapping, static vs. dynamic/symbolic shapes (`STATIC` -> `Fixed`, `DYNAMIC_BOUND` with `-1` or `DYNAMIC_UNBOUND` -> `Dynamic`).
      - Resolves zero-allocation lazy weights into `TensorDataSlice`: inline `constant_buffer` and segmented `constant_segment` with `DataSegment` offsets rebased by `segment_base_offset`, as well as `ExternalTensorDataReference` for external data references.
      - Maps `chains[].instructions[]`: `KernelCall` (resolving out-variant formal arguments, operator inputs/outputs, and scalar hyperparameters into `NodeAttribute`s), `DelegateCall` (`OperatorCategory.Custom`, `Delegate (<backend_id>)`, with compiled delegate payloads captured as lazy `AttributeValue.Bytes(TensorDataSlice)` under `processed`), `MoveCall` (identity tensor op), `JumpFalseCall` (`OperatorCategory.ControlFlow`), and `FreeCall` (omitted from visual topology).
    - `ExecuTorchOperatorCatalog`: maps ATen operators and ExecuTorch primitives to `OperatorCategory`, scalar types to `DataType`, and computes element storage byte sizes.
  - Extended `FlatBufferTable`: added bounds-checked `ReadDouble`, `ReadDoubleVector`, and `ReadBoolVector` methods over `RandomAccessSource`.
  - Set up `tools/model-gen/torch/`: configured `requirements.txt` with `executorch==1.5.1` and `torch==2.14.1` and created deterministic generator `gen_executorch.py` emitting `.pte` models and independent ground-truth `.truth.json` metadata.
  - Staged and registered 2 committed fixtures in `tests/DotNodeViewer.Core.Tests/Fixtures/models.manifest.json`:
    - `tiny_mlp_portable.pte`: portable ATen kernels (`aten::permute_copy.out`, `aten::addmm.out`, `aten::relu.out`, `aten::add.out`) and lazy weight slices.
    - `tiny_cnn_xnnpack.pte`: lowered to `XnnpackPartitioner` delegate (`Delegate (XnnpackBackend)`) verifying delegate payload slicing.
  - Added unit, synthetic, and integration tests in `tests/DotNodeViewer.Core.Tests/`:
    - `Synthetic/ExecuTorchSyntheticTests.cs`: the 4 mandatory tests (header probing & position restoration, dynamic bound shapes and XNNPACK delegate payload slicing, zero heap allocation lazy weight slices, and corrupted/truncated stream resilience).
    - `Formats/ExecuTorchModelTests.cs`: portable ops and weight slices verification, XNNPACK delegate payload verification, and `.truth.json` parity.
    - `ModelManifestTests`: added `GetRegisteredExecuTorchModels` and `ParseRegisteredExecuTorchModel_MatchesExpectedTopology`.
    - `.github/workflows/ci.yml`: added `model-tests-executorch` job and updated synthetic test filter.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) supported-formats table with ExecuTorch (`.pte`).
  - Added Diátaxis Reference article [`docs/site/articles/formats/executorch.md`](../site/articles/formats/executorch.md) covering ExecuTorch architecture, extended headers, segmented weights, and backend delegate payloads, and linked it in `toc.yml` and `overview.md`.
  - Built DocFX metadata and site cleanly with 0 warnings.
- **New ADRs Recorded:** None (strictly followed ADRs `0001`–`0007`).
- **Deviations & Known Limitations:**
  - Upgraded PyTorch virtual environment to `executorch==1.5.1` and `torch==2.14.1` per user request and compatibility with Python 3.12.
- **Test Count:** 94 passed (`DotNodeViewer.Core.Tests`: 58, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 23), 0 failed, 0 skipped.
- **Screenshots Taken:** None (format parser stage, no UI alterations).
- **Verification Commands Run:**
  - `tools/model-gen/torch/.venv/bin/python tools/model-gen/torch/gen_executorch.py`
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true -r linux-x64`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Run **Stage S08** (`docs/roadmap/stages/S08-pytorch-zip-pickle-and-torchscript.md`).

### Stage S08 — PyTorch: ZIP Container, Safe Pickle Machine, `state_dict` & TorchScript (`.pt` / `.pth`)
- **Branch:** `stage/S08-pytorch-torchscript`
- **Commits:**
  - `S08: add ZipDirectory and safe PickleMachine`
  - `S08: implement PyTorch detector, reader, and operator catalog`
  - `S08: add PyTorch model generator, fixtures, and golden snapshots`
  - `S08: add synthetic and model integration tests`
  - `S08: update README, DocFX documentation site, and PROGRESS.md`
- **What Was Built:**
  - `ZipDirectory` & `ZipEntry` (`src/DotNodeViewer.Core/IO/Zip/`, `internal`):
    - Fast, zero-allocation random-access ZIP parser over `RandomAccessSource`.
    - Parses EOCD, ZIP64 EOCD Locator, and Central Directory headers.
    - Resolves exact stream `DataOffset` for uncompressed `Stored` entries without loading payloads.
    - Supports bounded streaming reads with `DeflateStream` for metadata and python source files.
  - Safe Pickle Virtual Machine (`PickleMachine`, `src/DotNodeViewer.Core/IO/Pickle/`, `internal`):
    - Fully sandboxed execution of Python pickle protocols 2–5 with zero reflection or process execution.
    - Handles `PyGlobal` symbolic descriptors and whitelisted reducers for `torch._utils._rebuild_tensor_v2`, `_rebuild_tensor`, `_rebuild_parameter`, `_rebuild_qtensor`, `collections.OrderedDict`, `torch.Size`, and `torch.device`.
    - Resolves persistent storage `BINPERSID` directly to ZIP storage entries (`data/<key>`) with exact `TensorDataSlice` descriptors.
  - PyTorch Detector & Streaming Reader (`src/DotNodeViewer.Core/Formats/PyTorch/`, `internal`):
    - `PyTorchFormatDetector`: validates ZIP containers with `data.pkl` and torch markers (distinguishing `.pt2` and Keras `.keras`), as well as legacy raw pickle streams.
    - `TorchScriptParser`: mini-parser for `code/__torch__/**/*.py` extracting `def forward(...)`, inlining submodule calls into `GraphNode`s (`Conv2d`, `BatchNorm2d`, `Linear`, `ReLU`, `torch.flatten`), and detecting scripted control flow (`if`/`while`).
    - `PyTorchFormatReader`: builds complete `ModelGraph` for TorchScript archives, gracefully falls back to module hierarchy with `DNV_TORCH_CONTROL_FLOW` warning on scripted if/while blocks, and groups hierarchical keys (`layer1.0.conv1.weight`) in `state_dict` checkpoints with informational `DNV_TORCH_STATE_DICT` diagnostic.
    - `PyTorchOperatorCatalog`: maps PyTorch and TorchScript operators to `OperatorCategory`, storage classes to `DataType`, and computes element byte sizes.
  - Python model generator (`tools/model-gen/torch/gen_pytorch.py`):
    - Emits `tiny_cnn_traced.pt`, `tiny_cnn_scripted_if.pt`, and `tiny_cnn_state_dict.pt` along with independent ground-truth `.truth.json` files.
  - Fixtures & Golden Snapshots:
    - Staged and registered all 3 committed fixtures in `tests/DotNodeViewer.Core.Tests/Fixtures/models.manifest.json`.
    - Generated `.expected.json` topology snapshots via `DotNodeViewer.Cli`.
  - Comprehensive Unit, Synthetic & Integration Tests:
    - `ZipDirectoryTests`: verifies offset calculation, stored and deflated entry reading, and resilience to corrupted headers.
    - `PickleMachineTests`: verifies safe opcode execution, hostile global descriptors without execution, and `_rebuild_tensor_v2` lazy slicing.
    - `Synthetic/PyTorchSyntheticTests`: the 4 mandatory tests (header probing & position restoration, topology extraction, lazy weight skipping, corrupted archive resilience).
    - `Formats/PyTorchModelTests`: validates traced model against `.truth.json`, scripted control-flow diagnostic and module fallback, and `state_dict` parameter grouping.
    - `ModelManifestTests`: added `GetRegisteredPyTorchModels` and `ParseRegisteredPyTorchModel_MatchesExpectedTopology`.
    - `.github/workflows/ci.yml`: added `model-tests-pytorch` job and updated synthetic test filters.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) supported-formats table marking PyTorch (`.pt` / `.pth`) supported in S08.
  - Added Diátaxis Reference article [`docs/site/articles/formats/pytorch.md`](../site/articles/formats/pytorch.md) and linked it in `overview.md` and `toc.yml`.
  - Built DocFX metadata and site cleanly with 0 warnings (`--warningsAsErrors`).
- **New ADRs Recorded:** None (strictly followed ADRs `0001`–`0007`).
- **Deviations & Known Limitations:** None.
- **Test Count:** 111 passed (`DotNodeViewer.Core.Tests`: 75, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 23), 0 failed, 0 skipped.
- **Screenshots Taken:** None (format parser stage, no UI alterations).
- **Verification Commands Run:**
  - `tools/model-gen/torch/.venv/bin/python tools/model-gen/torch/gen_pytorch.py`
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true -r linux-x64 --no-restore`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Run **Stage S09** (`docs/roadmap/stages/S09-pytorch-pt2-export.md`).

### Stage S09 — PyTorch `.pt2` (`torch.export` Archive)
- **Branch:** `stage/S09-pytorch-pt2`
- **Commits:**
  - `S09: implement PyTorch .pt2 ExportedProgram detector and reader`
  - `S09: add PyTorch .pt2 model generator, fixtures, and golden snapshots`
  - `S09: add synthetic and model integration tests`
  - `S09: update README, DocFX documentation site, and PROGRESS.md`
- **What Was Built:**
  - `PyTorchPt2FormatDetector` & `PyTorchPt2FormatReader` (`src/DotNodeViewer.Core/Formats/PyTorchPt2/`, `internal`):
    - Fast, non-destructive detector verifying ZIP entries for `archive_format` or `models/model.json` / `serialized_exported_program.json`.
    - Pure C# streaming reader using `JsonDocument` DOM navigation over `ZipDirectory.ReadEntryBytes` for trimming- and NativeAOT-clean parsing of `model.json`.
    - Handles both modern PyTorch 2.5/2.6+ (`input_specs`, `output_specs`) and legacy `<= 2.4` signature dictionaries (`inputs_to_parameters`, `inputs_to_buffers`, `user_inputs`, `user_outputs`).
    - Isolates parameters, buffers, and lifted tensor constants as `TensorKind.Initializer` rather than graph inputs.
    - Resolves both fixed integer dimensions and symbolic dimension expressions (`as_sym_int`, `as_expr`, `Symbol('...')`) into `TensorDimension.Symbolic` and captures `range_constraints` in `ModelGraph.Metadata`.
    - Lazily extracts stored weight slices from `data/weights/model_weights_config.json` (and `data/constants/model_constants_config.json`) and uncompressed ZIP entries into `TensorDataSlice` with 0 heap copying.
    - Maps ATen operators (`torch.ops.aten.*`) into semantic `OperatorCategory`s via `PyTorchOperatorCatalog`.
    - Registered in `ModelFormatRegistry.CreateDefault()`.
  - Deterministic Python model generator (`tools/model-gen/torch/gen_pt2.py`):
    - Emits `tiny_cnn_export.pt2` and `tiny_dynamic_batch_export.pt2` (`torch.export.Dim("batch", min=1, max=32)`) along with independent `.truth.json` ground-truth files.
  - Fixtures & Golden Snapshots:
    - Staged and registered both committed fixtures in `tests/DotNodeViewer.Core.Tests/Fixtures/models.manifest.json`.
    - Generated `.expected.json` golden snapshots via `DotNodeViewer.Cli snapshot`.
  - Comprehensive Unit, Synthetic & Integration Tests:
    - `Synthetic/PyTorchPt2SyntheticTests`: the 4 mandatory tests (header probing & position restoration, topology extraction, lazy weight skipping, corrupted archive resilience).
    - `Formats/PyTorchPt2ModelTests`: verifies `tiny_cnn_export.pt2` against `.truth.json`, parameter initializer isolation, and `tiny_dynamic_batch_export.pt2` symbolic dimensions and range constraints.
    - `ModelManifestTests`: added `GetRegisteredPyTorchPt2Models` and `ParseRegisteredPyTorchPt2Model_MatchesExpectedTopology`.
    - `.github/workflows/ci.yml`: added `model-tests-pytorch-pt2` job and updated synthetic test filters.
    - `tools/ci/report-tested-models.py`: added `pytorch-pt2` format reporting.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) supported-formats table marking PyTorch ExportedProgram (`.pt2`) supported in S09.
  - Updated [`docs/site/articles/formats/overview.md`](../site/articles/formats/overview.md) support matrix.
  - Added Sections 7 & 8 in [`docs/site/articles/formats/pytorch.md`](../site/articles/formats/pytorch.md) detailing `.pt2` archive structure, `ExportedProgram` signature analysis, `SymInt` dynamic dimensions, lazy stored weight slices, and cross-format comparison against downstream ExecuTorch (`.pte`) and TFLite (`.tflite`) conversions.
  - Built DocFX metadata and site cleanly with 0 warnings (`--warningsAsErrors`).
- **New ADRs Recorded:** None (strictly followed ADRs `0001`–`0007`).
- **Deviations & Known Limitations:** None.
- **Test Count:** 119 passed (`DotNodeViewer.Core.Tests`: 83, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 23), 0 failed, 0 skipped.
- **Screenshots Taken:** None (format parser stage, no UI alterations).
- **Verification Commands Run:**
  - `tools/model-gen/torch/.venv/bin/python tools/model-gen/torch/gen_pt2.py`
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true -r linux-x64 --no-restore`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
  - `python3 tools/ci/report-tested-models.py pytorch-pt2`
- **Next Stage:** Run **Stage S10** (`docs/roadmap/stages/S10-keras-and-hdf5.md`).

### Stage S10 — Keras v3 Archive (`.keras`) & Legacy HDF5 (`.h5`)
- **Branch:** `stage/S10-keras-and-hdf5`
- **Commits:**
  - `S10: add pure C# HDF5 reader over RandomAccessSource`
  - `S10: implement Keras .keras and .h5 format detector, reader, and operator catalog`
  - `S10: add Keras model generator, fixtures, and golden snapshots`
  - `S10: add synthetic and model integration tests`
  - `S10: update README, DocFX documentation site, and PROGRESS.md`
- **What Was Built:**
  - `Hdf5Reader` (`src/DotNodeViewer.Core/IO/Hdf5/`, `internal`):
    - Pure C# zero-allocation HDF5 reader over `RandomAccessSource`.
    - Supports Superblock versions 0, 1, 2, and 3.
    - Object Header v1 (with 8-byte message alignment and `0x0010` Object Header Continuation blocks) and v2 (`OHDR`).
    - Header message decoders: Dataspace (Message 1: simple/scalar dimensions), Datatype (Message 3: IEEE 754 float32/float64, signed/unsigned int8/16/32/64), Data Layout (Message 8: contiguous storage offset and size), Attribute (Message 12: fixed ASCII and variable-length string via Global Heap `GCOL`), and Symbol Table (Message 17: B-Tree v1 nodes `TREE`, local heap `HEAP` data segments, and symbol table nodes `SNOD`).
    - Walks group hierarchies and extracts datasets with exact uncompressed byte offsets (`DataOffset`), sizes, element types, dimensions, and parent group attributes.
  - Keras Format Detector & Streaming Reader (`src/DotNodeViewer.Core/Formats/Keras/`, `internal`):
    - `KerasFormatDetector`: detects both Keras 3 ZIP archives (`config.json` with `keras_version` / `model_config`, and `metadata.json` or `model.weights.h5`) and HDF5 containers (`\x89HDF\r\n\x1a\n` with `model_config` / `keras_version` attributes).
    - `KerasOperatorCatalog`: maps Keras layers (`Conv2D`, `Dense`, `BatchNormalization`, `Add`, `Concatenate`, `Dropout`, activations, etc.) to semantic `OperatorCategory`s and computes data types and byte sizes.
    - `KerasFormatReader`: builds full `ModelGraph` for Sequential and Functional models (handling both Keras 3 `keras_history` tuples and Keras 2 nested array `inbound_nodes`). Binds trainable and non-trainable weights as `TensorKind.Initializer` with zero-allocation lazy `TensorDataSlice` (rebased by `DataOffset` when located within stored `model.weights.h5` inside a `.keras` ZIP archive). Provides weights-only HDF5 fallback with `DNV_KERAS_WEIGHTS_ONLY` diagnostic.
    - Registered in `ModelFormatRegistry.CreateDefault()`.
  - Deterministic Python model generator (`tools/model-gen/tf/gen_keras.py`):
    - Emits `tiny_sequential.keras`, `tiny_functional_residual.keras`, `tiny_cnn_legacy.h5`, and `tiny_weights_only.weights.h5` along with independent `.truth.json` ground-truth files.
  - Fixtures & Golden Snapshots:
    - Staged and registered all 4 committed fixtures in `tests/DotNodeViewer.Core.Tests/Fixtures/models.manifest.json`.
    - Generated `.expected.json` golden snapshots via `DotNodeViewer.Cli snapshot`.
  - Comprehensive Unit, Synthetic & Integration Tests:
    - `Synthetic/KerasSyntheticTests`: the 4 mandatory tests (header probing & position restoration, topology extraction, lazy weight skipping, corrupted archive resilience).
    - `Formats/KerasModelTests`: verifies Sequential and Functional `.keras` models against `.truth.json`, residual connections, legacy `.h5` model topology and attributes, and weights-only `.weights.h5` fallback with `DNV_KERAS_WEIGHTS_ONLY` diagnostic.
    - `ModelManifestTests`: added `GetRegisteredKerasModels` and `ParseRegisteredKerasModel_MatchesExpectedTopology`.
    - `.github/workflows/ci.yml`: added `model-tests-keras` job and updated synthetic test filters.
    - `tools/ci/report-tested-models.py`: added `keras` format reporting.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) supported-formats table marking Keras (`.keras` / `.h5`) supported in S10.
  - Updated [`docs/site/articles/formats/overview.md`](../site/articles/formats/overview.md) support matrix.
  - Added Diátaxis Reference article [`docs/site/articles/formats/keras.md`](../site/articles/formats/keras.md) detailing Keras 3 ZIP container structure, legacy HDF5 layout, weight binding via `Hdf5Reader`, weights-only fallback diagnostics, and cross-format comparison with PyTorch and TFLite.
  - Updated [`docs/site/articles/toc.yml`](../site/articles/toc.yml) table of contents.
  - Built DocFX metadata and site cleanly with 0 warnings (`--warningsAsErrors`).
- **New ADRs Recorded:** None (strictly followed ADRs `0001`–`0007`).
- **Deviations & Known Limitations:**
  - Avoided external `PureHDF` dependency by implementing internal `Hdf5Reader.cs` over `RandomAccessSource`. This eliminated unmanaged/reflection risks, achieved 100% NativeAOT cleanliness, and allowed seamless offset rebasing for embedded ZIP entries.
- **Test Count:** 131 passed (`DotNodeViewer.Core.Tests`: 95, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 23), 0 failed, 0 skipped.
- **Screenshots Taken:** None (format parser stage, no UI alterations).
- **Verification Commands Run:**
  - `tools/model-gen/tf/.venv/bin/python tools/model-gen/tf/gen_keras.py`
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true -r linux-x64 --no-restore`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
  - `python3 tools/ci/report-tested-models.py keras`
- **Next Stage:** Run **Stage S11** (`docs/roadmap/stages/S11-ui-iteration-2-polish-inspector-and-navigation.md`).

---

### Stage S11 — UI Iteration 2: Polish, Inspector & Navigation
- **Branch:** `stage/S11-ui-polish-and-inspector`
- **Commits:**
  - `S11: add on-demand TensorDataSlice weight inspector with stats and dequantization preview`
  - `S11: add fast categorized search panel with keyboard navigation and camera jump`
  - `S11: add subgraph breadcrumb trail and drill-down navigation`
  - `S11: add interactive Minimap control, 1-hop neighborhood highlighting, and architecture bar`
  - `S11: extract shared MainView UserControl and capture live verification screenshots across 5 formats`
  - `S11: update README, DocFX documentation site, and PROGRESS.md`
- **What Was Built:**
  - **On-Demand `TensorDataSlice` Weight Inspector (`TensorInspectorViewModel.cs`, `internal`):**
    - Zero eager allocation on load: seeks and streams up to 64 KB of raw tensor weights on demand via `Stream` over `TensorDataSlice`.
    - Supports Float32, Float16, BFloat16, Float64, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Bool, and VarintPacked.
    - Real-time statistics: minimum, maximum, mean, percentage of zero values, and NaN / Infinity counts.
    - Affine dequantization preview: for quantized `INT8` / `UINT8` tensors, decodes and formats real-valued dequantized numbers ($q_{real} = (q_{int} - z) \times s$) alongside stored raw integer representations.
    - External tensor shard display: safely presents path references and stream bounds for sharded weights (ONNX external data, PyTorch ZIP archives).
    - Embedded sub-panel integrated into `PropertiesPanelView.axaml` with inspect triggers on inputs, weights, and overview lists.
  - **Fast Categorized Search & Filter (`SearchPanelViewModel.cs`, `internal`):**
    - Instant indexing across Node instance names, Operator types, Operator categories, and Tensor names.
    - Keyboard-accessible floating dropdown activated via `Ctrl+F` or toolbar search button.
    - Keyboard navigation (`Up`/`Down`, `Enter`, `Escape`) and smooth camera centering (`CenterOnNode`) on matched nodes.
  - **Subgraph Breadcrumb Drill-Down (`MainWindowViewModel.cs`):**
    - Hierarchical breadcrumb navigation (`Root: main > If_0: then_branch`) tracking active subgraph traversal.
    - Drill-down action buttons on graph attributes (`AttributeValue.Graph` / `AttributeValue.GraphList`).
    - Back button (`< Back`) and breadcrumb selection for ascending the hierarchy.
  - **Canvas & UX Polish (`GraphCanvas.cs`, `MinimapControl.cs`, `MainWindow.axaml`):**
    - `MinimapControl`: collapsible bottom-left silhouette overlay with draggable viewport indicator for spatial orientation.
    - 1-hop neighborhood highlighting: selecting a node highlights immediate upstream predecessors (amber `WarningBrush`) and downstream successors (emerald `SuccessBrush`) while dimming unrelated graph branches to 25% opacity.
    - Full keyboard navigation suite: `Tab` / `Shift+Tab` cycles selection in topological order; `Up` / `Down` traverses connected dataflow paths; `F` or `Ctrl+0` zooms to fit; `Escape` clears selection or closes search.
    - Architecture & Conversion Summary Bar: reports active parameter count, uncompressed weight volume, precision mix (`INT8: 92% · FP32: 8%`), and hardware delegate blocks (`XNNPACK`).
    - Diagnostics Warning Drawer: non-fatal parser warnings (`ParseDiagnostic`) surfaced via an amber warning pill that toggles an expandable diagnostics drawer with file byte offsets and node context.
  - **Cross-Platform Architecture Refactoring:**
    - Extracted shared `MainView` (`UserControl`) from `MainWindow.axaml` so the visualizer runs identically across Desktop (`MainWindow` hosting `MainView`) and WebAssembly (`ISingleViewApplicationLifetime` hosting `MainView`).
  - **Comprehensive Unit & ViewModel Tests:**
    - Added `TensorInspectorViewModelTests` (5 tests verifying exact byte bounding with `ByteCountingStream`, affine dequantization, BFloat16 decoding, external file reference safety).
    - Added `SearchPanelViewModelTests` (5 tests verifying node name, op type, and tensor name search, result selection, and keyboard navigation).
    - Added `SubgraphNavigationAndSummaryTests` (5 tests verifying breadcrumb drill-down and back navigation, TFLite INT8 precision & param calculation, ExecuTorch delegate detection, minimap collapse/expand, diagnostics binding).
  - **Mandatory Live Desktop Verification Across 5 Formats (`tools/capture_s11_screenshots.py`):**
    - Automated live background desktop verification using X11 / AT-SPI 2 automation.
    - Captured 6 full-resolution (2200x1500) screenshots across ONNX, TFLite, ExecuTorch, PyTorch `.pt2`, and Keras `.keras` under `docs/screenshots/S11/` and `docs/site/images/s11/`.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) visualizer feature list and added screenshots for inspector, neighborhood highlighting, search, and minimap.
  - Updated [`docs/site/articles/visualizer/user-guide.md`](../site/articles/visualizer/user-guide.md) with comprehensive guides for weight inspector, categorized search, breadcrumbs, minimap, and architecture bar.
  - Authored new Diátaxis How-To article [`docs/site/articles/visualizer/inspecting-edge-conversions.md`](../site/articles/visualizer/inspecting-edge-conversions.md) for validating PyTorch `.pt2` to TFLite / ExecuTorch edge conversions.
  - Updated [`docs/site/articles/toc.yml`](../site/articles/toc.yml).
  - Verified `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors` passes with 0 warnings.
- **New ADRs Recorded:** None (strictly followed ADRs `0001`–`0007`).
- **Deviations & Known Limitations:** None.
- **Test Count:** 150 passed (`DotNodeViewer.Core.Tests`: 95, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 42), 0 failed, 0 skipped.
- **Screenshots Taken:**
  - [ONNX Subgraph Drill-Down](../screenshots/S11/01-onnx-subgraph-drilldown.png)
  - [TFLite On-Demand Weight Inspector](../screenshots/S11/02-tflite-weight-inspector.png)
  - [ExecuTorch XNNPACK Delegate & Neighborhood Highlighting](../screenshots/S11/03-executorch-xnnpack-neighborhood.png)
  - [PyTorch Fast Categorized Search](../screenshots/S11/04-pytorch-search.png)
  - [Keras Functional Skip-Connection & Minimap Dark](../screenshots/S11/05-keras-residual-minimap-dark.png)
  - [Keras Functional Skip-Connection & Minimap Light](../screenshots/S11/06-keras-residual-minimap-light.png)
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `python3 tools/capture_s11_screenshots.py`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Run **Stage S12** (`docs/roadmap/stages/S12-wasm-aot-and-perf.md`).

---

### Stage S12 — WebAssembly Head, NativeAOT Publishing, Performance Audit & NuGet Packaging
- **Branch:** `stage/S12-wasm-aot-and-perf`
- **Commits:**
  - `S12: complete DotNodeViewer.Browser WebAssembly head and BrowserStreamAdapter`
  - `S12: apply performance audit optimizations to GraphCanvas rendering, string allocation, and comparisons`
  - `S12: configure NativeAOT publishing, NuGet package metadata, and record performance audit`
  - `S12: update README, DocFX documentation site, and PROGRESS.md`
  - `S12: add Ctrl+O and Cmd+O shortcut for opening models across desktop and browser`
- **What Was Built:**
  - **WebAssembly Head (`src/DotNodeViewer.Browser/`, `src/DotNodeViewer.App/`):**
    - Configured `DotNodeViewer.Browser` targeting `net10.0-browser` with Avalonia 11 WebAssembly.
    - Added `BrowserStreamAdapter` (`src/DotNodeViewer.App/IO/BrowserStreamAdapter.cs`):
      - Configurable memory limit guard (default: 512 MB) protecting browser tabs from out-of-memory aborts.
      - Asynchronous pooled chunking (`ArrayPool<byte>.Shared`) avoiding Large Object Heap (LOH) fragmentation.
      - Seekable stream adapter factory (`Func<Stream>`) enabling random-access seeking for FlatBuffers, Protobuf, and ZIP readers without eager buffer copies.
    - Updated `App.axaml.cs` supporting `ISingleViewApplicationLifetime`, mounting the shared `MainView` with unified styling and storage provider file picker integration.
    - Added comprehensive unit tests in `BrowserStreamAdapterTests.cs` (5 tests verifying seekable buffer creation, oversized stream rejection, cancellation, stream factory recreation, and zero-byte streams).
  - **NativeAOT Publishing Verification:**
    - `DotNodeViewer.Cli`: configured `PublishAot=true` and verified zero trim/AOT warnings (`dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true`), producing a ~3.8 MB standalone ELF executable.
    - `DotNodeViewer.Desktop`: configured NativeAOT compatibility with SkiaSharp and Avalonia (`dotnet publish src/DotNodeViewer.Desktop -c Release -p:PublishAot=true -r linux-x64`), producing a ~19 MB self-contained binary with zero trim warnings.
    - Live desktop verification: launched the compiled NativeAOT desktop binary and verified interactive graph loading, text measurement, and rendering using `python3 tools/desktop_harness.py capture docs/screenshots/S12/01-nativeaot-desktop-verified.png`.
  - **Comprehensive Performance Audit (`analyzing-dotnet-performance`):**
    - Scanned `DotNodeViewer.Core`, `DotNodeViewer.Layout`, and `DotNodeViewer.App`.
    - Fixed `GraphCanvas.Render`: eliminated per-frame `HashSet<string>` neighborhood allocations on the 60 fps render loop by precomputing and caching upstream/downstream ID sets on node selection changes.
    - Fixed string boxing: replaced composite `string.Format(CultureInfo.InvariantCulture, ...)` with `string.Create(CultureInfo.InvariantCulture, ...)` across `MainWindowViewModel` and `TensorInspectorViewModel`.
    - Fixed culture lookups: replaced `.ToLowerInvariant()` calls with `Contains("...", StringComparison.OrdinalIgnoreCase)` and added explicit `StringComparison.Ordinal` to format sniffers.
    - Authored comprehensive audit document `docs/perf/performance-audit.md`.
  - **NuGet Packaging:**
    - Configured metadata (`PackageId`, `Version 0.12.0`, `Authors`, `License`, `PackageReadmeFile`, `PackageTags`, `RepositoryUrl`) in `DotNodeViewer.Core.csproj` and `DotNodeViewer.Layout.csproj`.
    - Verified `dotnet pack src/DotNodeViewer.Core -c Release` -> `DotNodeViewer.Core.0.12.0.nupkg`.
    - Verified `dotnet pack src/DotNodeViewer.Layout -c Release` -> `DotNodeViewer.Layout.0.12.0.nupkg`.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) with WebAssembly visualizer instructions, NativeAOT compilation guides and screenshot, and NuGet package installation details.
  - Authored Diátaxis How-To article [`docs/site/articles/visualizer/webassembly.md`](../site/articles/visualizer/webassembly.md) detailing browser deployment, `ISingleViewApplicationLifetime`, and `BrowserStreamAdapter`.
  - Authored Diátaxis Explanation article [`docs/site/articles/architecture/performance-and-aot.md`](../site/articles/architecture/performance-and-aot.md) summarizing the performance architecture, zero-allocation design, hot-path optimizations, and NativeAOT compilation.
  - Updated [`docs/site/articles/toc.yml`](../site/articles/toc.yml).
  - Verified `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors` passes with 0 warnings.
- **New ADRs Recorded:** None.
- **Deviations & Known Limitations:** None.
- **Test Count:** 157 passed (`DotNodeViewer.Core.Tests`: 95, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 49), 0 failed, 0 skipped.
- **Screenshots Taken:**
  - [NativeAOT Desktop Verification](../screenshots/S12/01-nativeaot-desktop-verified.png)
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release`
  - `dotnet test dot-node-viewer.slnx -c Release`
  - `dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true`
  - `dotnet publish src/DotNodeViewer.Desktop -c Release -p:PublishAot=true -r linux-x64`
  - `dotnet build src/DotNodeViewer.Browser -c Release`
  - `dotnet pack src/DotNodeViewer.Core -c Release`
  - `dotnet pack src/DotNodeViewer.Layout -c Release`
  - `python3 tools/desktop_harness.py capture docs/screenshots/S12/01-nativeaot-desktop-verified.png`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
- **Next Stage:** Run **Stage S13** (`docs/roadmap/stages/S13-safetensors-gguf-and-final-hardening.md`).

---

### Wish W01 — Ethos-U Command Stream Unwrapping (TFLite `ethos-u` & ExecuTorch `EthosUBackend`)
- **Branch:** `stage/W01-ethos-u-command-stream`
- **Commits:**
  - `a04f7f1` — `W01: add ADR 0008 for on-demand delegate subgraph expansion and Ethos-U decoding`
  - `4c3daf3` — `W01: add internal Ethos-U and VelaBinStream decoders and synthetic tests`
  - `62f9858` — `W01: add delegate expander abstractions, EthosUDelegateExpander, and format reader tagging`
  - `0724b27` — `W01: add Ethos-U model generator, fixtures, golden snapshots, and integration tests`
  - `e427316` — `W01: add CLI --expand-delegates and cmdstream inspection commands`
  - `2947cdd` — `W01: add UI delegate drill-down, breadcrumb navigation, register sidebar, and live screenshots`
  - *(final commit)* — `W01: update documentation, DocFX site, and PROGRESS.md`
- **What Was Built:**
  - **Public Expander Abstractions (`DotNodeViewer.Core.Abstractions`):**
    - `IDelegateSubgraphExpander`: clean, public non-leaking contract exposing `BackendId`, `CanExpand(model, node)`, `ExpandAsync(stream, model, node, ct)`, and `DisassembleAsync(stream, model, node, ct)`.
    - `DelegateSubgraphExpanderRegistry`: thread-safe registry with `Default` pre-registered expanders, completely decoupling format readers from internal microcode decoders.
  - **Internal Ethos-U Microcode Decoders (`DotNodeViewer.Core.Delegates.EthosU`):**
    - `VelaBinStreamReader`: validates little-endian `'COP1'` binary stream framing, 32-byte header offsets, and slices command & weight streams without allocations.
    - `EthosUDriverPayloadReader`: validates ExecuTorch `'ETHU'` driver payload header and hardware configuration.
    - `EthosUCommandStreamDecoder`: zero-allocation span-based stream parser for 16-bit (`CMD0`) and 48-bit (`CMD1`) instructions, verified to achieve **0 bytes allocated per command**.
    - `EthosURegisterState`: register state machine tracking IFM/OFM shapes, addresses, strides, kernel dimensions, padding, block configs, and activation functions.
    - `EthosUSubgraphBuilder`: snapshots operations on `NPU_OP_*` triggers, reconstructs input/output ports, attaches register attributes and command disassembly, and performs last-writer-wins address interval matching to infer dataflow edges across memory regions.
    - `EthosUDelegateExpander`: internal sealed expander registered in `DelegateSubgraphExpanderRegistry`.
  - **Format Readers Tagging:**
    - `TfliteFormatReader`: detects `CUSTOM(ethos-u)`, tags `delegate.backend = "ethos-u"`, and captures `OfflineMemoryAllocation` metadata.
    - `ExecuTorchFormatReader`: detects `Delegate (EthosUBackend)`, tags `delegate.backend = "ethos-u"`.
  - **Deterministic Model Generation & Golden Snapshots:**
    - Authored `tools/model-gen/ethosu/gen_ethosu.py`, `gen_pte.py`, and `requirements.txt`.
    - Generated and staged committed test fixtures: `tiny_cnn_int8_vela_u55.tflite` (5.1 KB), `tiny_cnn_int8_vela_u65.tflite` (5.1 KB), and `tiny_cnn_ethosu55.pte` (5.9 KB).
    - Verified independent ground truth (`*.truth.json`) and golden snapshots (`*.expected.json`) registered in `models.manifest.json`.
  - **CLI Harness (`DotNodeViewer.Cli`):**
    - Added `--expand-delegates` to `inspect`, outputting synthesized node count, tensor count, DMA operations, and operator breakdown.
    - Added `cmdstream <file> [--node <name>]`, dumping linear microcode disassembly with offsets, hex payloads, and mnemonic opcodes.
    - Published and verified NativeAOT binary (`PublishAot=true`).
  - **Avalonia Visualizer (`DotNodeViewer.App` & `DotNodeViewer.Desktop`):**
    - Canvas: rendered `Ethos-U · Expandable` badge pill; double-click drills down into delegate.
    - Navigation: breadcrumbs (`Root: main > CUSTOM(ethos-u)_0 (Ethos-U55-128)`), `← Back` button, and `Escape` key return.
    - Notices: rendered inferred-subgraph notice banner `"Decoded from NPU command stream — edges inferred from memory addresses"`.
    - Sidebar: added `⚡ Unwrap Delegate Subgraph ➔` action button, hardware register attributes, and collapsible monospace "NPU Command Disassembly" panel.
- **`README.md` & `docs/site/` Updates:**
  - Authored Diátaxis Reference: [`docs/site/articles/formats/ethos-u.md`](../site/articles/formats/ethos-u.md).
  - Authored Diátaxis How-To: [`docs/site/articles/visualizer/inspecting-ethos-u-delegates.md`](../site/articles/visualizer/inspecting-ethos-u-delegates.md).
  - Updated `README.md`, `formats/tflite.md`, `formats/executorch.md`, `formats/overview.md`, `cli/reference.md`, `docs/wishes/README.md`, and `W01-ethos-u-command-stream-unwrapping.md`.
  - Verified `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors` passes with 0 warnings.
- **New ADRs Recorded:**
  - [`docs/adr/0008-on-demand-delegate-subgraph-expansion-and-ethos-u-decoding.md`](../adr/0008-on-demand-delegate-subgraph-expansion-and-ethos-u-decoding.md).
- **Deviations & Known Limitations:** None.
- **Test Count:** 179 passed (`DotNodeViewer.Core.Tests`: 116, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 50), 0 failed, 0 skipped.
- **Screenshots Taken:**
  - [Collapsed Delegate Node with Unwrap Action](../screenshots/W01/01-ethos-u-collapsed-node.png)
  - [Synthesized Ethos-U Subgraph with Inferred Edges Banner](../screenshots/W01/02-ethos-u-expanded-subgraph.png)
  - [NPU Op Register Attributes & Monospace Disassembly](../screenshots/W01/03-ethos-u-node-properties-disassembly.png)
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release`
  - `dotnet test --solution dot-node-viewer.slnx -c Release`
  - `dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
  - `DISPLAY=:0 XAUTHORITY=/home/artanis/.Xauthority python3 tools/desktop_harness.py capture docs/screenshots/W01/...`

---

### Wish W06 — Cross-Platform Drag-and-Drop Model Loading & Visual Drop Target UX
- **Branch:** `stage/W06-drag-and-drop-model-loading`
- **Commits:**
  - `W06: implement cross-platform drag-and-drop model loading and visual drop overlay`
  - `W06: add headless tests and live verification screenshots`
  - `W06: update documentation and PROGRESS.md`
  - `W06: fix Linux X11 XDND masked file drag and event bubbling`
- **What Was Built:**
  - **`MainWindowViewModel` (`src/DotNodeViewer.App/ViewModels/MainWindowViewModel.cs`):**
    - Added reactive drop state properties: `IsDropTargetActive`, `IsDropTargetValid`, `DropTargetFeedbackMessage`, `DropTargetHeadline`.
    - Added format validation and filtering: `SupportedModelExtensions` (`.onnx`, `.tflite`, `.pte`, `.pt`, `.pt2`, `.keras`, `.h5`), `CanAcceptFiles`, `IsSupportedModelExtension`.
    - Added multi-file sidecar resolution: `FindPrimaryModelItem` (prioritizes `.onnx` graph definition over companion `.onnx.data` external weights, and searches inside dropped directories).
    - Added unified drop dispatcher: `HandleDroppedFilesAsync` (supporting local file path loading on desktop, or seekable stream conversion via `BrowserStreamAdapter.CreateSeekableStreamFactoryAsync` on WebAssembly).
  - **Visual Drop Target Overlay & Empty-State Typography (`src/DotNodeViewer.App/Views/MainView.axaml`):**
    - Added `ShellDropScrimBrush` token (`#CC12151B` dark, `#E6F8FAFC` light).
    - Designed interactive `Border` drop target overlay (`AutomationId="DropTargetOverlay"`, `ZIndex="100"`, `IsHitTestVisible="False"`) with smooth opacity transitions.
    - Styled `Rectangle.drop-dashed-border` with animated dashed neon/accent stroke (`#38BDF8` when valid, `#EF4444` when invalid).
    - Added drop/warning circular icon (`Border.drop-icon-circle`), dynamic headline ("Drop Model to Visualize" vs "Unsupported Model Format"), subtitle feedback, divider, and format badges for all 5 supported formats (`.onnx`, `.tflite`, `.pte`, `.pt, .pt2`, `.keras, .h5`).
    - Refreshed welcome screen empty-state copy to `"Drop an ONNX, TensorFlow Lite, ExecuTorch, PyTorch, or Keras model file here to inspect its architecture."` and updated format pills.
    - Added `Background="Transparent"` and `DragDrop.AllowDrop="True"` on root and viewport grids to guarantee full-surface hit testing.
  - **Cross-Platform View Routing (`src/DotNodeViewer.App/Views/MainView.axaml.cs` & `MainWindow.axaml.cs`):**
    - Attached `DragEnter`, `DragOver`, `DragLeave`, `Drop`, and `KeyDown` handlers.
    - Added `_dragDepth` tracking to eliminate flicker when hovering over nested controls.
    - Added `EvaluateDragState` handling platforms (Linux X11 XDND and WebAssembly) where file metadata is masked during `DragEnter`/`DragOver`, allowing `DragDropEffects.Copy` so the desktop file manager doesn't cancel the drag operation.
    - Added fallback in `ProcessDropAsync` to extract file paths from `e.Data.GetFileNames()` (Linux X11 XDND `text/uri-list`) and load the model cleanly.
    - Implemented `Escape` key dismissal.
    - Refactored `MainWindow.axaml.cs` to delegate unhandled drag-and-drop events to `RootMainView`.
  - **Native Linux X11 XDND Protocol Bridge (`src/DotNodeViewer.App/Platform/Linux/LinuxXdndDropBridge.cs`):**
    - Implemented native X11 XDND (v5) protocol bridge resolving upstream Avalonia 11 limitation ([Avalonia Issue #6085](https://github.com/AvaloniaUI/Avalonia/issues/6085)) where Linux X11 desktop file managers (Nemo, Nautilus, Dolphin) omit drag events because `Avalonia.X11` does not export `XdndAware`.
    - Leverages the Freedesktop XDND proxy protocol (`XdndProxy`), delegating X11 client messages (`XdndEnter`, `XdndPosition`, `XdndStatus`, `XdndLeave`, `XdndDrop`, `XdndFinished`) to an isolated proxy window on a background event loop without interfering with Avalonia's X11 event dispatcher.
    - Translates `text/uri-list` selection properties into local file paths and dispatches them to `MainWindowViewModel.HandleDroppedFilesAsync`.
    - Added `MainWindowViewModel.FindPrimaryModelPath` and `HandleDroppedFilesAsync(IReadOnlyList<string>?)` string-based drop dispatchers.
  - **Unit and Headless Integration Tests (`tests/DotNodeViewer.App.Tests/DragAndDropModelLoadingTests.cs`):**
    - 21 comprehensive tests covering valid extensions, unsupported extensions, masked platform payloads (X11 XDND/WASM), `FileNames` fallback, sidecar prioritization, directory scanning, drag-enter/over/leave depth tracking, drop execution, `MainWindow` event delegation, `Escape` key dismissal, `LinuxXdndDropBridge.ParseUriList` parsing, and headless/non-X11 safety.
  - **Automated Live UI Verification & Screenshots (`docs/screenshots/W06/`):**
    - Captured 4 verified high-resolution screenshots with `tools/capture_w06_screenshots.py`:
      - [Empty State with All 5 Supported Formats](../screenshots/W06/01-empty-state-supported-formats.png)
      - [Valid Model Drag Overlay with Dashed Cyan Border and Badges](../screenshots/W06/02-visual-drop-overlay-valid.png)
      - [Unsupported Format Warning Overlay with Red Border](../screenshots/W06/03-visual-drop-overlay-invalid.png)
      - [Interactive Graph Canvas after Model Drop](../screenshots/W06/04-dropped-model-graph-canvas.png)
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) with drag-and-drop features and Figure 1 screenshot.
  - Updated Diátaxis How-To [`docs/site/articles/visualizer/user-guide.md`](../site/articles/visualizer/user-guide.md) with Section 1.3 Drag-and-Drop Model Loading and screenshots.
  - Updated [`docs/site/articles/visualizer/webassembly.md`](../site/articles/visualizer/webassembly.md) with WebAssembly Drag-and-Drop streaming details.
  - Updated [`docs/wishes/W06-drag-and-drop-model-loading.md`](../wishes/W06-drag-and-drop-model-loading.md) (status: Completed) and [`docs/wishes/README.md`](../wishes/README.md).
  - Verified `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors` passes with 0 warnings.
- **New ADRs Recorded:** None.
- **Deviations & Known Limitations:**
  - On Linux X11 under Avalonia 11 (pinned to `11.3.12`), desktop file managers require an XDND proxy bridge (`LinuxXdndDropBridge`) because native XDND drop target support was only introduced upstream in Avalonia 12.1. The bridge automatically attaches on Linux desktop without impacting Windows, macOS, or WebAssembly heads.
- **Test Count:** 200 passed (`DotNodeViewer.Core.Tests`: 116, `DotNodeViewer.Layout.Tests`: 13, `DotNodeViewer.App.Tests`: 71), 0 failed, 0 skipped.
- **Screenshots Taken:**
  - [Empty State with All 5 Supported Formats](../screenshots/W06/01-empty-state-supported-formats.png)
  - [Valid Model Drag Overlay](../screenshots/W06/02-visual-drop-overlay-valid.png)
  - [Unsupported Format Warning Overlay](../screenshots/W06/03-visual-drop-overlay-invalid.png)
  - [Interactive Graph Canvas after Model Drop](../screenshots/W06/04-dropped-model-graph-canvas.png)
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release`
  - `dotnet test dot-node-viewer.slnx -c Release`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
  - `python3 tools/capture_w06_screenshots.py`

### Wish W07 — Automated DocFX Documentation Deployment via GitHub Pages
- **Branch:** `infra/github-pages-docs-deployment`
- **Commits:**
  - `W07: add GitHub Actions workflow and metadata for DocFX GitHub Pages deployment`
- **What Was Built:**
  - **Dedicated Deployment Workflow (`.github/workflows/docs.yml`):**
    - Configured automated GitHub Actions workflow triggered on `push` to `main` (path-filtered to `docs/**`, `src/**`, `global.json`, `.config/dotnet-tools.json`, `.github/workflows/docs.yml`) and manual `workflow_dispatch`.
    - Configured deployment permissions (`contents: read`, `pages: write`, `id-token: write`) and concurrency serialization (`group: "pages"`, `cancel-in-progress: false`).
    - Enforced full Git checkout (`fetch-depth: 0`) for Git contribution timestamps, restored .NET 10 SDK via `global.json`, restored local tools, installed the `wasm-tools` workload (`sudo $(which dotnet) workload install wasm-tools`), and built solution in Release mode.
    - Added strict DocFX API metadata generation and site compilation with `--warningsAsErrors`.
    - Added `.nojekyll` touch guard in `docs/site/_site/` to disable Jekyll processing on GitHub Pages, ensuring underscore-prefixed directories and modern template assets render properly.
    - Added automated WebAssembly compilation and co-hosting: runs `dotnet publish src/DotNodeViewer.Browser -c Release -r browser-wasm` and copies client-side AppBundle directly into `docs/site/_site/demo/`.
    - Integrated standard GitHub Pages deployment actions (`actions/configure-pages@v5`, `actions/upload-pages-artifact@v3`, `actions/deploy-pages@v4`) targeting the `github-pages` environment.
  - **Site Navigation, Index & Readme Updates:**
    - Updated [`docs/site/toc.yml`](../site/toc.yml) adding top-level navbar link to `Live WebAssembly Demo` (`https://artanis1551.github.io/dot-node-viewer/demo/`).
    - Updated repository root [`README.md`](../../README.md) with GitHub Pages documentation status badge and live site links (`https://artanis1551.github.io/dot-node-viewer/` and `https://artanis1551.github.io/dot-node-viewer/demo/`).
    - Updated [`docs/site/index.md`](../site/index.md) and [`docs/site/articles/visualizer/webassembly.md`](../site/articles/visualizer/webassembly.md) highlighting continuous deployment and live demo links.
    - Updated [`docs/wishes/README.md`](../wishes/README.md) and [`docs/wishes/W07-github-pages-documentation-deployment.md`](../wishes/W07-github-pages-documentation-deployment.md) status to `Done`.
- **New ADRs Recorded:** None.
- **Deviations & Known Limitations:**
  - GitHub repository settings require one-time manual selection of `GitHub Actions` as the Pages build source (under `Settings` -> `Pages` -> `Build and deployment` -> `Source`).
- **Test Count:** 200 passed (all existing unit, layout, and UI tests remain green).
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`

---

### Wish W03 — Unified Zero-Allocation Model Probe and ZIP Directory Seam
- **Branch:** `refactor/W03-zero-allocation-model-probe` (merged to `main` via PR #13)
- **Commits:**
  - `0e5fbe3` — `refactor(core): unify ModelProbe and ZipDirectory into zero-allocation probing seam`
- **What Was Built:**
  - Replaced `System.IO.Compression.ZipArchive` inside `ModelProbe` (`src/DotNodeViewer.Core/Abstractions/ModelProbe.cs`) with `ZipDirectory.TryRead` over `RandomAccessSource`.
  - Added fast container query primitives (`HasZipEntry`, `HasZipEntryEndingWith`, `MatchesMagic`) and memoized `ZipDirectory` sharing via `ModelReadOptions` across `PyTorchFormatDetector`/`PyTorchFormatReader`, `PyTorchPt2FormatDetector`/`PyTorchPt2FormatReader`, and `KerasFormatDetector`/`KerasFormatReader`.
  - Updated `docs/wishes/W03-zero-allocation-model-probe-and-zip-directory.md` and `docs/wishes/README.md` status to `Done`.

---

### Wish W02 — Visual Subgraph Layout Spatial Partitioning, Viewport Culling & Adjacency
- **Branch:** `refactor/visual-subgraph-layout-spatial-indexing` (hardening and closure following initial `2f66035` / PR #12)
- **Commits:**
  - `2f66035` — `refactor(layout): deepen VisualSubgraphLayout with spatial indexing and adjacency` (PR #12 baseline)
  - `0bdd19f` — `W02: harden precomputed edge bounds, zero-alloc spatial grid, and thread-safe VisualSubgraphLayout`
  - `9ff3660` — `W02: use zero-allocation GetVisibleElements buffers in GraphCanvas.Render`
  - `fb7d547` — `W02: move SpatialGridIndexTests to Layout.Tests and add spatial, zero-alloc, bounds, and adjacency tests`
  - `99afe82` — `W02: add live desktop verification screenshots`
  - *(final commit)* — `W02: update documentation, DocFX site, wish statuses (W02/W03), and PROGRESS.md`
- **What Was Built:**
  - **Precomputed Edge Bounds & Inclusive Intersection (`DotNodeViewer.Layout`):**
    - Added `BoundingBox.IntersectsInclusive` in `src/DotNodeViewer.Layout/LayoutGeometry.cs` so straight vertical (`Width == 0`) and horizontal (`Height == 0`) edges are never falsely culled at viewport borders.
    - Replaced the lazy mutable `_bounds` field on `PositionedEdge` (`src/DotNodeViewer.Layout/PositionedGraph.cs`) with an eagerly computed, thread-safe immutable `Bounds` property enclosing all polyline `Points`, `BezierSegments` control points, and `LabelAnchor` while preserving C# record equality.
  - **Zero-Allocation Bitset `SpatialGridIndex` (`src/DotNodeViewer.Layout/SpatialGridIndex.cs`):**
    - Switched grid buckets to dense integer indices, tracked indexed cell extents to clamp extreme/zoomed-out queries without integer overflow, guarded against non-finite/negative coordinates and empty-geometry edges, and replaced per-query `HashSet<string>` allocations with stack-allocated/pooled `ulong` bitset deduplication.
    - Exposed caller-buffer overloads `FindNodesInRegion(BoundingBox, List<VisualNode>)` and `FindEdgesInRegion(BoundingBox, List<VisualEdge>)`.
  - **Thread-Safe Queryable `VisualSubgraphLayout` (`src/DotNodeViewer.Layout/VisualSubgraphLayout.cs`):**
    - Replaced unsynchronized lazy dictionaries with an eager, immutable `AdjacencyIndex` fixing `EdgesById` being empty prior to adjacency queries, self-loop double-counting in `GetConnectedEdges`, and missing `ArgumentNullException` guards.
    - Added buffer-reusing `FindNodesInRegion`, `FindEdgesInRegion`, and `GetVisibleElements` overloads (including split `nodeViewport` / `edgeViewport` culling).
  - **Thin Zero-Allocation `GraphCanvas` Integration (`src/DotNodeViewer.App/Controls/GraphCanvas.cs`):**
    - Replaced separate per-frame `FindEdgesInRegion` / `FindNodesInRegion` calls in `GraphCanvas.Render` with a single `Layout.GetVisibleElements(...)` call backed by persistent `_visibleNodesBuffer` and `_visibleEdgesBuffer` lists.
  - **Headless Tests (`DotNodeViewer.Layout.Tests` & `DotNodeViewer.App.Tests`):**
    - Moved `SpatialGridIndexTests.cs` from `DotNodeViewer.App.Tests` to `DotNodeViewer.Layout.Tests` and added tests for overlapping hit-testing, inclusive axis-aligned edge culling, degenerate/extreme viewport clamping, and warm zero-allocation verification (`GC.GetAllocatedBytesForCurrentThread() == 0`).
    - Expanded `VisualSubgraphLayoutTests.cs` with `EdgesById` initialization, zero-alloc `GetVisibleElements`, `PositionedEdge.Bounds` record equality, parallel/self-loop adjacency + null guards, `Parallel.For` concurrency, and 5,000-node spatial culling tests.
    - Added `GraphCanvas_RenderWithSelectionAndPanZoom_ReusesVisibleElementBuffersCleanly` in `GraphCanvasTests.cs`.
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) with spatial query, viewport culling, and adjacency usage in the `DotNodeViewer.Layout` overview.
  - Updated [`docs/site/articles/library/layout-engine.md`](../site/articles/library/layout-engine.md) with the `Spatial Queries, Viewport Culling & Adjacency (VisualSubgraphLayout)` How-To & Reference section (and fixed typo `Aciclicity` → `Acyclicity`).
  - Updated [`docs/site/articles/architecture/performance-and-aot.md`](../site/articles/architecture/performance-and-aot.md) with zero-allocation spatial grid and reusable canvas buffer details.
  - Updated [`GLOSSARY.md`](../../GLOSSARY.md) with `Visual Subgraph Layout` and `Spatial Grid Index`.
  - Updated [`docs/wishes/README.md`](../wishes/README.md), [`docs/wishes/W02-visual-subgraph-layout-spatial-indexing.md`](../wishes/W02-visual-subgraph-layout-spatial-indexing.md), and [`docs/wishes/W03-zero-allocation-model-probe-and-zip-directory.md`](../wishes/W03-zero-allocation-model-probe-and-zip-directory.md) statuses to `Done`.
- **New ADRs Recorded:** None.
- **Deviations & Known Limitations:** None.
- **Test Count:** 211 passed (`DotNodeViewer.Core.Tests`: 119, `DotNodeViewer.Layout.Tests`: 29, `DotNodeViewer.App.Tests`: 63), 0 failed, 0 skipped.
- **Screenshots Taken:**
  - [GraphCanvas Spatial Culling & Straight Edge Rendering](../screenshots/W02/01-graphcanvas-spatial-culling.png)
  - [GraphCanvas Node Selection & 1-Hop Neighborhood Adjacency](../screenshots/W02/02-graphcanvas-node-selection-adjacency.png)
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true`
  - `dotnet pack src/DotNodeViewer.Layout -c Release --no-build`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
  - `python3 tools/desktop_harness.py capture docs/screenshots/W02/01-graphcanvas-spatial-culling.png`
  - `python3 tools/desktop_harness.py click-ratio 0.34 0.44 && python3 tools/desktop_harness.py capture docs/screenshots/W02/02-graphcanvas-node-selection-adjacency.png`

---

### Wish W11 — ExecuTorch `XnnpackBackend` Delegate Unwrapping
- **Branch:** `feature/xnnpack-delegate-unwrapping`
- **Commits:**
  - `W11: implement XNNPACK delegate header reader, FlatBuffer decoder, and expander`
  - `W11: add deterministic XNNPACK float and INT8 ExecuTorch fixtures and ground truth`
  - `W11: add synthetic, end-to-end model, and headless UI tests for XNNPACK delegate unwrapping`
  - `W11: update ExecuTorch documentation, README, wish status, and PROGRESS.md`
- **What Was Built:**
  - **ExecuTorch Delegate Tagging & FlatBuffer Helper (`src/DotNodeViewer.Core/`):**
    - Tagged `XnnpackBackend` delegate nodes in `ExecuTorchFormatReader.BuildDelegateNode` with `delegate.backend = "xnnpack"` and `delegate.expandable = true` while preserving $O(1)$ lazy parsing during `ReadAsync`.
    - Added `FlatBufferTable.ReadUInt32Vector` for decoding unsigned 32-bit shape, permutation, offset, size, and value ID vectors.
  - **Internal XNNPACK FlatBuffer Decoder & Expander (`src/DotNodeViewer.Core/Delegates/Xnnpack/`, all `internal`):**
    - `XnnpackHeader` / `XnnpackHeaderReader`: stack-allocated bounds-checked parser for the 30-byte `XH00` header (magic at offset 4) and direct `XN01`/`XN00` FlatBuffer fallback.
    - `BoundedReadOnlyStream`: seekable read-only stream window restricting `RandomAccessSource` strictly to the FlatBuffer slice without buffering trailing constant weight segments.
    - `XnnpackOperatorCatalog`: maps `fb_xnnpack.XNodeUnion` discriminants `1..47` (verified against pinned `executorch==1.5.1+cpu` `backends/xnnpack/serialization/schema.fbs`) plus forward-compatible `49: XNNDepthToSpace2d` and `50: _XNNStaticReduce`, and maps `XNNDatatype` codes (`fp32`, `fp16`, `bf16`, `qint8`, `quint8`, `qint32`, `qcint8`, `qcint32`, `qcint4`, `qdint8`, `qbint4`, `qpint8`, `int32`, `pfp32`). Unknown union discriminants safely map to `OperatorCategory.Unknown` with a `DNV_XNNPACK_UNKNOWN_OP` warning diagnostic.
    - `XnnpackGraphDecoder`: decodes `XNNGraph` (`xnodes`, `xvalues`, `input_ids`, `output_ids`, `constant_data`, legacy `constant_buffer`, `output_min_max` fused activations), maps `PerTensorQuant` / `PerChannelQuant` / `PerTokenDynamicQuant` / `PerChannelGroupQuant` into `AffineQuantization` and `BlockQuantization`, and resolves constant weight tensors lazily to `TensorDataSlice` across `Program.named_data`, trailing `XH00` constant segments, and legacy inline `Buffer.storage` (or `ExternalTensorDataReference` + `DNV_XNNPACK_EXTERNAL_NAMED_DATA` when external `.ptd`).
    - `XnnpackDelegateSubgraphExpander`: implements `IDelegateSubgraphExpander` (`BackendId = "xnnpack"`, `DisassembleAsync` returns `null`) and is registered in `DelegateSubgraphExpanderRegistry.Default`.
  - **CLI Polish (`tools/DotNodeViewer.Cli/Program.cs`):**
    - Scoped the `DMA Operations:` line in `inspect --expand-delegates` to `ethos-u` delegates so XNNPACK expansion output lists synthesized nodes, tensors, and operator distributions cleanly.
  - **Deterministic Model Generation & Committed Fixtures (`tools/model-gen/torch/gen_executorch.py`):**
    - Extended `gen_executorch.py` (`--only-w11`) to lower `tiny_xnnpack_ops.pte` (6,032 bytes: `XNNConv2d`, `XNNDepthwiseConv2d`, `XNNHardswish`, `XNNAdd`, `XNNGlobalAvgPooling2d`, `XNNStaticTranspose`, `XNNStaticReshape`, `XNNFullyConnected`, `XNNSoftmax`) and `tiny_cnn_xnnpack_int8.pte` (5,768 bytes: PT2E quantized `XNNConvert`, `XNNConv2d`, `XNNGlobalAvgPooling2d`, `XNNStaticReshape`, `XNNFullyConnected`) via `XnnpackPartitioner`, extracting independent `schema.fbs` ground truth into `*.truth.json` (and enriching `tiny_cnn_xnnpack.truth.json`), generating golden `*.expected.json` snapshots, and registering both in `models.manifest.json`.
  - **Tests (`Core.Tests` & `App.Tests`):**
    - `Synthetic/XnnpackDelegateSyntheticTests.cs`: covers standard ops + fused RELU, `49: XNNDepthToSpace2d`, `50: _XNNStaticReduce`, all 4 quantization schemas, unknown union discriminant diagnostics, external `.ptd` named keys, direct `XN00` + legacy `constant_buffer`, malformed/out-of-bounds payloads, and 4 MB lazy weight slicing verified via `AllocationProbe`.
    - `Formats/XnnpackDelegateModelTests.cs`: verifies end-to-end expansion, operator histograms, input/output shapes, lazy `TensorDataSlice` reads, and per-tensor/per-channel `AffineQuantization` on all 3 committed `.pte` fixtures against `*.truth.json`.
    - `App.Tests/MainWindowViewModelTests.cs`: verifies headless UI drill-down into `Delegate (XnnpackBackend)`, lazy weight inspection on internal XNNPACK weights, and breadcrumb back-navigation.
- **`README.md` & `docs/site/` Updates:**
  - Updated [`docs/site/articles/formats/executorch.md`](../site/articles/formats/executorch.md) with XNNPACK decode Mermaid flowchart, pinned upstream schema revision (`executorch==1.5.1+cpu`), `XNodeUnion` coverage table, constant data / quantization mapping, and CLI `--expand-delegates` output.
  - Updated [`README.md`](../../README.md), [`docs/site/articles/formats/overview.md`](../site/articles/formats/overview.md), [`docs/site/articles/cli/reference.md`](../site/articles/cli/reference.md), [`docs/wishes/W11-executorch-xnnpack-delegate-unwrapping.md`](../wishes/W11-executorch-xnnpack-delegate-unwrapping.md), and [`docs/wishes/README.md`](../wishes/README.md).
  - Verified `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors` passes with 0 warnings.
- **New ADRs Recorded:** None (reuses frozen W01 `IDelegateSubgraphExpander` and IR v1 contracts from ADR 0006 and ADR 0008).
- **Deviations & Known Limitations:**
  - No UI XAML changes were required; existing W01 delegate badge and breadcrumb drill-down UI worked without modification.
  - External `.ptd` weight shards referenced by `named_key` outside `Program.named_data` emit `ExternalTensorDataReference` and a `DNV_XNNPACK_EXTERNAL_NAMED_DATA` diagnostic pending W09 (`IExternalFileResolver`).
- **Test Count:** 304 passed (`DotNodeViewer.Core.Tests`: 201, `DotNodeViewer.Layout.Tests`: 29, `DotNodeViewer.App.Tests`: 74), 0 failed, 0 skipped.
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true`
  - `dotnet run --project tools/DotNodeViewer.Cli -c Release --no-build -- inspect tests/DotNodeViewer.Core.Tests/Fixtures/executorch/tiny_cnn_xnnpack.pte --expand-delegates`
  - `dotnet run --project tools/DotNodeViewer.Cli -c Release --no-build -- inspect tests/DotNodeViewer.Core.Tests/Fixtures/executorch/tiny_xnnpack_ops.pte --expand-delegates`
  - `dotnet run --project tools/DotNodeViewer.Cli -c Release --no-build -- inspect tests/DotNodeViewer.Core.Tests/Fixtures/executorch/tiny_cnn_xnnpack_int8.pte --expand-delegates`
  - `bash tools/ci/run-model-tests.sh executorch`
  - `python3 tools/ci/report-tested-models.py executorch`

### Wish W12 — GGUF Format Support (LLM & Audio Model Graphs)
- **Branch:** `feature/gguf-format-support` (worktree `.worktrees/W12-gguf-format-support`)
- **Commits:**
  - `5b5fdcd` — `W12: record ADR 0012 (GGUF; renumbered from 0009 during merge) and extend frozen IR for GGUF format`
  - `a531056` — `W12: implement GGUF detector, binary reader, type catalog, and graph synthesizer`
  - `87d9681` — `W12: wire GGUF support into Layout, App, CI scripts, and workflows`
  - `857e46d` — `W12: add deterministic GGUF generator, test fixtures, truth files, and golden snapshots`
  - `9b0662e` — `W12: add synthetic, manifest, integration, and app tests for GGUF`
  - *(final commit)* — `W12: update README, DocFX site, wish status, and PROGRESS.md`
- **What Was Built:**
  - **Frozen IR Extensions (`DotNodeViewer.Core.Ir`):**
    - Added `ModelFormatId.Gguf` (`"gguf"`) in `ModelFormatInfo.cs`.
    - Added `TensorDataEncoding.GgmlQuantizedBlock` in `TensorDataSource.cs`.
  - **GGUF Format Detector & Zero-Allocation Streaming Reader (`src/DotNodeViewer.Core/Formats/Gguf/`, `internal`):**
    - `GgufFormatDetector`: non-destructive 24-byte header probe supporting GGUF v1, v2, and v3 (little-endian and big-endian v3) with bounded header count validation.
    - `GgufBinaryReader`: streaming metadata KV and tensor-table reader over `RandomAccessSource` with hard safety caps (`MaxMetadataKvCount`, `MaxTensorCount`, `MaxStringByteLength`, `MaxTensorDimensions`, `MaxArrayNestingDepth`), checked alignment math (`general.alignment`, default 32), bounds checking of every tensor slice against `stream.Length`, and $O(1)$ / 4-sample summarization of large tokenizer arrays (`> 64` entries).
    - `GgmlTypeCatalog`: authoritative catalog of `ggml_type` codes (`F32`, `F16`, `BF16`, `F64`, `I8`–`I64`, `Q4_0`–`Q8_1`, `Q2_K`–`Q8_K`, `IQ1_S`–`IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`) using checked 128-bit (`UInt128`) arithmetic to compute exact tensor byte lengths and block-size divisibility.
    - `GgufGraphSynthesizer`: normalizes GGML innermost-first dims into row-major `TensorShape`, maps every tensor to `TensorKind.Initializer` with lazy `TensorDataSlice`, synthesizes a hierarchical block-level `ModelGraph` supporting modern LLM/MoE/SSM/Engram/audio architectures (`llama`, `qwen*`, `deepseek41` Engram, `mistral-large4`, `lfm3`, `kimi-k31`, `kokoro`, `moshi`, `limite`, `whisper`, plus data-driven fallback for unseen architectures), and attaches nested drill-down `Subgraph`s (`RMSNorm`, `Attention`, `MultiHeadLatentAttention`, `StateSpace`, `EngramMemory`, `FeedForward`, `MoEFeedForward`) to indexed block nodes.
    - Registered `GgufFormatDetector` and `GgufFormatReader` in `ModelFormatRegistry.CreateDefault()`.
  - **Layout & App Integration:**
    - Updated `ModelGraphLayoutAdapter` to display block quantization scheme names (`q4_0`, `q8_0`, `q4_k`) in collapsed parameter rows and edge labels.
    - Updated `TensorInspectorViewModel` to display `BlockQuantization` scheme/block-size/bit-width metadata and safely render `TensorDataEncoding.GgmlQuantizedBlock` payloads as raw hex bytes.
    - Added `.gguf` to `MainWindowViewModel.SupportedModelExtensions`, drag-and-drop validation (`LinuxXdndDropBridge`), Desktop/Browser `FilePickerFileType` filters, and `MainView.axaml` supported-format badges.
  - **Generator, Fixtures, Tests & CI:**
    - Created deterministic Python generator `tools/model-gen/gguf/gen_gguf.py` emitting 4 committed fixtures (`<= 256 KB` each) and independent `*.truth.json` files: `tiny_llm.gguf` (`llama`), `tiny_moe_engram.gguf` (`deepseek41`), `tiny_audio_kokoro.gguf` (`kokoro`), and `tiny_hybrid_ssm.gguf` (`lfm3`).
    - Registered all 4 fixtures in `models.manifest.json` with golden `.expected.json` snapshots verified against `*.truth.json`.
    - Added `GgufSyntheticTests` (header/endianness probing, v2/BE v3 alignment, large tokenizer array skipping, 16 MB `AllocationProbe` `< 10%` check, all 32 `ggml_type` byte sizes, architecture synthesis, overflow/corruption resilience), `GgufModelTests`, `ModelManifestTests.ParseRegisteredGgufModel_MatchesExpectedTopology`, and App tests (`DragAndDropModelLoadingTests`, `TensorInspectorViewModelTests`, `MainWindowViewModelTests`).
    - Updated `.github/workflows/ci.yml`, `tools/ci/run-model-tests.sh`, `tools/ci/report-tested-models.py`, and `.agents/skills/add-test-model/scripts/stage-model.sh` for `gguf`.
- **`README.md` & `docs/site/` Updates:**
  - Added Diátaxis Reference & Explanation article [`docs/site/articles/formats/gguf.md`](../site/articles/formats/gguf.md).
  - Updated [`docs/site/articles/toc.yml`](../site/articles/toc.yml), [`docs/site/articles/formats/overview.md`](../site/articles/formats/overview.md), [`docs/site/articles/cli/reference.md`](../site/articles/cli/reference.md), [`docs/site/articles/visualizer/user-guide.md`](../site/articles/visualizer/user-guide.md), [`README.md`](../../README.md), [`docs/wishes/W12-gguf-format-support.md`](../wishes/W12-gguf-format-support.md), and [`docs/wishes/README.md`](../wishes/README.md).
- **New ADRs Recorded:** [ADR 0012](../adr/0012-gguf-format-and-block-graph-synthesis.md) (plus index update in [`docs/adr/README.md`](../adr/README.md)).
- **Deviations & Known Limitations:** None.
- **Test Count:** 306 passed (`DotNodeViewer.Core.Tests`: 202, `DotNodeViewer.Layout.Tests`: 29, `DotNodeViewer.App.Tests`: 75), 0 failed, 0 skipped.
- **Screenshots Taken:**
  - [Empty State with GGUF Format Pill](../screenshots/W12/01-empty-state-gguf-pill.png)
  - [GGUF LLM Block-Level Graph (`tiny_llm.gguf`)](../screenshots/W12/02-gguf-llm-block-graph.png)
  - [GGUF DeepSeek41 MoE + Engram & Weight Inspector (`tiny_moe_engram.gguf`)](../screenshots/W12/03-gguf-moe-engram-weights.png)
- **Verification Commands Run:**
  - `python3 tools/model-gen/gguf/gen_gguf.py`
  - `dotnet build dot-node-viewer.slnx -c Release`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `bash tools/ci/run-model-tests.sh gguf`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true`
  - `dotnet run --project tools/DotNodeViewer.Cli -c Release --no-build -- detect tests/DotNodeViewer.Core.Tests/Fixtures/gguf/tiny_llm.gguf`
  - `dotnet run --project tools/DotNodeViewer.Cli -c Release --no-build -- inspect tests/DotNodeViewer.Core.Tests/Fixtures/gguf/tiny_llm.gguf`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`

### Wish W10 — Automated NuGet Package Deployment & Git Tag Versioning
- **Branch:** `infra/nuget-package-deployment` (worktree: `.worktrees/W10-nuget-package-deployment`)
- **Commits:**
  - `319cfb7` — `W10: centralize versioning and NuGet package metadata for Core, Layout, and Cli`
  - `16e8110` — `W10: add SemVer release tagging helper script`
  - `dd5677d` — `W10: add GitHub Actions NuGet release and provenance workflow`
  - *(final commit)* — `W10: update README, Diataxis docs, wish status, and PROGRESS.md`
- **What Was Built:**
  - **Centralized Versioning & Packaging Metadata (`Directory.Build.props` & `.csproj` files):**
    - Added centralized `<VersionPrefix>0.12.0</VersionPrefix>` and `<VersionSuffix>` in `Directory.Build.props`.
    - Consolidated shared NuGet metadata (`Authors`, `Company`, `PackageLicenseExpression=MIT`, `PackageProjectUrl`, `RepositoryUrl=https://github.com/Artanis1551/dot-node-viewer`, `PackageReadmeFile`, `PublishRepositoryUrl`, `EmbedUntrackedSources`, `ContinuousIntegrationBuild`) across `DotNodeViewer.Core`, `DotNodeViewer.Layout`, and `DotNodeViewer.Cli`.
    - Enabled `DebugType=portable`, `IncludeSymbols=true`, `SymbolPackageFormat=snupkg`, and `EnablePackageValidation=true` for library packages (`DotNodeViewer.Core`, `DotNodeViewer.Layout`).
    - Configured `tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj` as a .NET Global Tool (`PackageId=DotNodeViewer.Cli`, `ToolCommandName=dot-node-viewer`, `PackAsTool` conditioned on `'$(PublishAot)' != 'true'` to preserve NativeAOT publishing).
    - Removed duplicate hardcoded `<Version>` and repository URL properties from `src/DotNodeViewer.Core/DotNodeViewer.Core.csproj` and `src/DotNodeViewer.Layout/DotNodeViewer.Layout.csproj`.
  - **SemVer Release Tagging Helper (`tools/tag-release.sh`):**
    - Executable script supporting `--dry-run` and `-h`/`--help`, enforcing `main` branch, clean working tree, strict SemVer 2.0.0 syntax (`X.Y.Z[-prerelease]`), non-existing tag check, `dotnet build` / `dotnet test` quality gates, automatic `<VersionPrefix>` update + `chore: release vX.Y.Z` commit if needed, and annotated Git tag creation (`vX.Y.Z`).
  - **GitHub Actions Release Workflow (`.github/workflows/publish-nuget.yml`):**
    - Triggered on `v[0-9]+.[0-9]+.[0-9]+*` tag pushes and manual `workflow_dispatch` (`dry_run` defaulting to `true`, optional `version` override).
    - Split into `verify-and-pack` (`contents: read`) and `publish` (`contents: write`, `packages: write`, `id-token: write`, `attestations: write`).
    - Enforces `<VersionPrefix>` parity against tag/input SemVer, runs `Release` build and all three TUnit suites (`Core`, `Layout`, `App`), verifies NativeAOT publish of `DotNodeViewer.Cli`, packs `.nupkg`/`.snupkg` artifacts, runs downstream console + global tool smoke tests, generates `SHA256SUMS.txt`, attests SLSA build provenance (`actions/attest-build-provenance@v2`), authenticates to NuGet.org via OIDC Trusted Publishing (`NuGet/login@v1` in the `nuget-publish` environment using `NUGET_USER`), pushes to NuGet.org and GitHub Packages (`GITHUB_TOKEN` with `--no-symbols`), and creates a GitHub Release (`softprops/action-gh-release@v2`).
- **`README.md` & `docs/site/` Updates:**
  - Updated root [`README.md`](../../README.md) with NuGet version badges, expanded `NuGet Packages & Automated Releases` section, global tool usage examples, and documentation links.
  - Added Diátaxis How-To guide [`docs/site/articles/library/nuget-packages-and-releases.md`](../site/articles/library/nuget-packages-and-releases.md) and linked it in [`docs/site/articles/toc.yml`](../site/articles/toc.yml), [`docs/site/index.md`](../site/index.md), [`docs/site/articles/getting-started.md`](../site/articles/getting-started.md), [`docs/site/articles/cli/reference.md`](../site/articles/cli/reference.md), and [`docs/site/articles/architecture/performance-and-aot.md`](../site/articles/architecture/performance-and-aot.md).
  - Updated [`docs/wishes/W10-nuget-package-deployment-and-tag-versioning.md`](../wishes/W10-nuget-package-deployment-and-tag-versioning.md) and [`docs/wishes/README.md`](../wishes/README.md) status to `Done`.
- **New ADRs Recorded:** None.
- **Deviations & Known Limitations:**
  - Live publishing to NuGet.org, GitHub Packages, and GitHub Releases cannot be executed until this branch is merged to `main`, the `nuget-publish` environment and `NUGET_USER` secret are configured in GitHub repository settings (matching the NuGet.org Trusted Publishing policy), and a `v*` release tag is pushed.
- **Test Count:** 288 passed (`DotNodeViewer.Core.Tests`: 186, `DotNodeViewer.Layout.Tests`: 29, `DotNodeViewer.App.Tests`: 73), 0 failed, 0 skipped.
- **Screenshots Taken:** None (no UI changes).
- **Verification Commands Run:**
  - `dotnet tool restore`
  - `dotnet build dot-node-viewer.slnx -c Release`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet test --project tests/DotNodeViewer.Core.Tests -c Release --no-build`
  - `dotnet test --project tests/DotNodeViewer.Layout.Tests -c Release --no-build`
  - `dotnet test --project tests/DotNodeViewer.App.Tests -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true`
  - `dotnet pack src/DotNodeViewer.Core/DotNodeViewer.Core.csproj -c Release --no-build -o ./artifacts/packages`
  - `dotnet pack src/DotNodeViewer.Layout/DotNodeViewer.Layout.csproj -c Release --no-build -o ./artifacts/packages`
  - `dotnet pack tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -o ./artifacts/packages`
  - Downstream console app (`dotnet add package DotNodeViewer.Core` + `DotNodeViewer.Layout`) and global tool (`dotnet tool install DotNodeViewer.Cli`) smoke tests against local `./artifacts/packages`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`
  - `bash -n tools/tag-release.sh` and `./tools/tag-release.sh --help`
  - `python3 -c "import yaml; yaml.safe_load(open('.github/workflows/publish-nuget.yml'))"`

---

### Wish W13 — MLIR Format Support (Textual & Bytecode IR)
- **Branch:** `feature/mlir-format-support` (worktree `.worktrees/W13-mlir-format-support`)
- **Commits:**
  - `f767299` — `W13: record ADR 0009 and add ModelFormatId.Mlir`
  - `e45546b` — `W13: implement MLIR detector, shape helper, operator catalog, and bytecode/textual parsers`
  - `d4b9e36` — `W13: register MLIR extensions in UI file pickers, drag-and-drop, and format pills`
  - `2ec1103` — `W13: add MLIR model-gen, committed fixtures, golden snapshots, and tests`
  - *(final commit)* — `W13: update CI, README, DocFX site, wish status, and PROGRESS.md`
- **What Was Built:**
  - **Frozen IR Addition (`ModelFormatId.Mlir`):** Added `ModelFormatId.Mlir => new("mlir")` in `src/DotNodeViewer.Core/Ir/ModelFormatInfo.cs`, governed by **ADR 0009**.
  - **MLIR Format Detection (`src/DotNodeViewer.Core/Formats/Mlir/MlirFormatDetector.cs`):**
    - Binary detection via exact 4-byte `ML\xEFR` (`0x4D 0x4C 0xEF 0x52`) magic and `PrefixVarInt` version check (`<= 16`).
    - Bounded 4 KB textual prefix scan matching MLIR module/function/dialect headers while rejecting JSON, XML, Python, and arbitrary text and restoring `Stream.Position`.
  - **Internal Streaming MLIR Parsers (`src/DotNodeViewer.Core/Formats/Mlir/`, all `internal`):**
    - `MlirBytecodeReader`: streaming LLVM MLIR Bytecode section walker (`kString`, `kDialect`, `kAttrType`, `kAttrTypeOffset`, `kIR`, `kResource`, `kResourceOffset`, `kDialectVersions`, `kProperties`) with `PrefixVarInt` decoding and zero-allocation lazy slicing of `kResource` blobs and `DenseIntOrFPElementsAttr` payloads into `TensorDataSlice`.
    - `MlirTextLexer` & `MlirTextParser`: bounded UTF-8 lexer and recursive-descent parser supporting generic (`"dialect.op"(...)`) and custom dialect forms, `#`/`!` aliases, `{-# dialect_resources #-}` metadata, `dense<...>` / `dense_resource<...>`, nested regions (`scf.if`, `scf.for`, `linalg.generic`, etc.) as child `Subgraph`s (`AttributeValue.Graph` / `GraphList`), multi-block CFG successors (`cf.br`, `cf.cond_br`), and `MaxSubgraphDepth` enforcement.
    - `MlirShapeHelper`: checked `UInt128` element-count and byte-length arithmetic (`DNV_MLIR_SHAPE_OVERFLOW`), single-`?` dynamic dimension inference from buffer byte length, `!quant.uniform<...>` affine quantization parsing, and graceful `DataType.Unknown` mapping with `DNV_MLIR_UNSUPPORTED_DTYPE` diagnostics for emerging compiler types (`float8e5m3fnu`, `mxi8`, `complex<float16>`).
    - `MlirOperatorCatalog`: maps dialect operations across `torch.*`, `torch.quantized_decomposed.*`, `torch.torchao.*`, `stablehlo.*`, `vhlo.*`, `mhlo.*`, `chlo.*`, `xla.*`, `tt.*`, `ttg.*`, `ttng.*`, `tosa.*`, `linalg.*`, `iree_input.*`, `flow.*`, `hal.*`, `arith.*`, `math.*`, `tensor.*`, `memref.*`, `scf.*`, `cf.*`, `func.*`, and `builtin.*` into semantic `OperatorCategory` values with `OperatorInfo.Domain`.
    - `MlirFormatReader`: dispatches `.mlirbc` vs `.mlir` streams, registered in `ModelFormatRegistry.Default`, and rejected early in `OnnxFormatDetector`.
  - **UI & Drag-and-Drop Integration (`src/DotNodeViewer.App/`):**
    - Added `.mlir` and `.mlirbc` to `MainWindowViewModel.SupportedModelExtensions`, desktop/browser `FilePickerFileType` filters (`MainWindow.axaml.cs`, `App.axaml.cs`), `LinuxXdndDropBridge`, and `MainView.axaml` format badge strips.
  - **Deterministic Model Generator, Committed Fixtures & Tests:**
    - Created `tools/model-gen/mlir/gen_mlir.py` generating 5 committed fixtures (`<= 256 KB`) with independent `*.truth.json` files and CLI-generated `*.expected.json` snapshots (`tiny_stablehlo.mlir`, `tiny_tosa.mlir`, `tiny_torch_quant.mlir`, `tiny_triton_kernel.mlir`, `tiny_stablehlo_bytecode.mlirbc`), registered in `tests/DotNodeViewer.Core.Tests/Fixtures/models.manifest.json`.
    - Added `MlirSyntheticTests`, `MlirModelTests`, `ModelManifestTests.ParseRegisteredMlirModel_MatchesExpectedTopology`, `.mlir`/`.mlirbc` coverage in `DragAndDropModelLoadingTests`, and `GraphCanvas_Render_MlirTinyStableHlo_RendersToBitmapAndSelectsNode` in `GraphCanvasTests`.
    - Updated `tools/ci/run-model-tests.sh`, `tools/ci/report-tested-models.py`, `.agents/skills/add-test-model/scripts/stage-model.sh`, and `.github/workflows/ci.yml` (`model-tests-mlir` job).
- **`README.md` & `docs/site/` Updates:**
  - Authored [`docs/site/articles/formats/mlir.md`](../site/articles/formats/mlir.md) (Diátaxis Reference + Explanation) and linked it in [`docs/site/articles/toc.yml`](../site/articles/toc.yml) and [`docs/site/articles/formats/overview.md`](../site/articles/formats/overview.md).
  - Updated root [`README.md`](../../README.md) Supported Model Formats table and `DotNodeViewer.Core` description.
  - Updated [`docs/wishes/W13-mlir-format-support.md`](../wishes/W13-mlir-format-support.md) and [`docs/wishes/README.md`](../wishes/README.md) status to `Done`.
- **New ADRs Recorded:**
  - [`docs/adr/0009-mlir-format-support-and-ir-additions.md`](../adr/0009-mlir-format-support-and-ir-additions.md) — MLIR Format Support & Frozen IR Additions.
- **Deviations & Known Limitations:**
  - No X11 display server (`DISPLAY` unset / `:0` unreachable) was available in this headless execution environment, so UI rendering for `.mlir` was verified via headless Avalonia `RenderTargetBitmap` (`GraphCanvas_Render_MlirTinyStableHlo_RendersToBitmapAndSelectsNode`) and drag-and-drop filter unit tests rather than live X11 screenshots.
- **Test Count:** 316 passed (`DotNodeViewer.Core.Tests`: 213, `DotNodeViewer.Layout.Tests`: 29, `DotNodeViewer.App.Tests`: 74), 0 failed, 0 skipped.
- **Screenshots Taken:** None (headless environment without X11 display; verified via headless `RenderTargetBitmap` test).
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.slnx -c Release --no-restore`
  - `dotnet test --solution dot-node-viewer.slnx -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true --no-restore`
  - `dotnet run --project tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release --no-build -- inspect tests/DotNodeViewer.Core.Tests/Fixtures/mlir/tiny_stablehlo.mlir`
  - `dotnet run --project tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release --no-build -- inspect tests/DotNodeViewer.Core.Tests/Fixtures/mlir/tiny_stablehlo_bytecode.mlirbc`
  - `bash tools/ci/run-model-tests.sh mlir`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors`
  - `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`




---

### Stage S14 — `DotNodeViewer.Analysis` Foundation, Weight Statistics & `stats` CLI
- **Branch:** `stage/S14-analysis-foundation`
- **Issues Closed:** [#35](https://github.com/Artanis1551/dot-node-viewer/issues/35) (weight statistics engine), [#36](https://github.com/Artanis1551/dot-node-viewer/issues/36) (CLI `stats` command); part of epic [#34](https://github.com/Artanis1551/dot-node-viewer/issues/34).
- **What Was Built:**
  - **New UI-free NuGet package `DotNodeViewer.Analysis` (`src/DotNodeViewer.Analysis/`):**
    - References only `DotNodeViewer.Core`, enforced by MSBuild guardrails in `Directory.Build.props` (`ValidateNoUiDependenciesInCoreAndLayout` + `ValidateAnalysisLayoutIndependence`) and `ArchitectureGuardrailTests`.
    - Core abstractions: `IModelAnalyzer<TOptions, TResult>`, `IMetricProvider`, `MetricDescriptor`, `AnalysisProgress`, `AnalysisDiagnostic`, `AnalysisSeverity`, `ModelSource`.
    - Internal zero-allocation `ElementDecoder` covering `Bool`, `Int4`/`UInt4`, `Int8`–`Int64`, `UInt8`–`UInt64`, `QuantizedInt*`/`UInt*`, `Float8E4M3` (OCP E4M3FN), `Float8E5M2`, `Float16`, `BFloat16`, `Float32`, `Float64`, plus chunk-spanning `TensorDataEncoding.VarintPacked`.
    - Streaming `WeightStatisticsAnalyzer`: bounded pooled chunks (`ArrayPool<byte>.Shared`), Pébay (2008) associative pairwise central moments (mean, std, excess kurtosis), 256-bin linear histogram matching `numpy.histogram`, 64-bin log2 magnitude histogram, IEEE-754 bucketed `PercentileSketch` (`<= 2^-7 ≈ 0.8%` relative error), bounded open-addressing `DistinctValueTracker` + `EffectiveBitWidth`, per-channel ranges, block sampling (`IsExact = false` + `SAMPLED` diagnostic), bounded parallelism (`1` on WASM), progress reporting, cancellation, and `WeightHealthIndicator` flags (`AllZero`, `HasNaN`, `HasInfinity`, `HighSparsity`, `HeavyTailed`, `ConstantValue`, `QuantizedLooking`).
    - `ModelWeightReport` with whole-model totals and 5 `IMetricProvider` implementations (`weights.absmax`, `weights.std`, `weights.sparsity`, `weights.nonfinite_count`, `weights.bytes`).
    - Source-generated `AnalysisJsonContext` for NativeAOT/trim-safe camelCase JSON serialization.
  - **CLI `stats` command (`tools/DotNodeViewer.Cli/StatsCommand.cs` & `Program.cs`):**
    - Added `stats <file> [--tensor <glob>] [--sort <metric>] [--top <N>] [--sample <N>] [--summary] [--json|--csv] [--no-progress]` with stderr progress and `Ctrl-C` cancellation (`OperationCanceledException` → exit 130).
  - **NumPy Ground Truth & Test Suite (`tools/model-gen/stats/` & `tests/DotNodeViewer.Analysis.Tests/`):**
    - Added deterministic generator `tools/model-gen/stats/gen_stats_truth.py` producing committed `Fixtures/stats_suite.onnx` (5.2 KB) and `Fixtures/stats_suite.truth.json` across 11 distributions/dtypes.
    - Added 17 TUnit tests covering architecture guardrails, element decoders, NumPy ground-truth cross-check, O(chunk) allocation bound (`< 512 KiB` on 8 MiB tensor), chunk-size invariance, sampling, unsupported-input diagnostics, cancellation/progress, metric providers, JSON serialization, and CLI `stats` output modes.
  - **CI & Packaging:** Added `DotNodeViewer.Analysis.Tests` to `.github/workflows/ci.yml` and `publish-nuget.yml`, and `DotNodeViewer.Analysis` to `publish-nuget.yml` pack step and `docs/site/docfx.json`.
- **`README.md` & `docs/site/` Updates:**
  - Authored [`docs/site/articles/analysis/weight-statistics.md`](../site/articles/analysis/weight-statistics.md) (Diátaxis How-To, Reference, and Explanation) and linked it in [`docs/site/articles/toc.yml`](../site/articles/toc.yml) and [`docs/site/articles/cli/reference.md`](../site/articles/cli/reference.md).
  - Updated root [`README.md`](../../README.md) repository layout, NuGet package list, and CLI description.
- **Deviations & Known Limitations:**
  - Renamed `HealthFlag` (from the design sketch) to `WeightHealthIndicator` to satisfy Roslyn analyzer rule `CA1711` (`TreatWarningsAsErrors=true`).
  - Block-quantized (`GgmlQuantizedBlock`), compressed (`EthosUCompressedWeights`), and external shard (`ExternalTensorDataReference`) payloads emit diagnostics (`IsComputed = false`) as planned; block dequantization is tracked in [#41](https://github.com/Artanis1551/dot-node-viewer/issues/41) and external shard resolution in [#53](https://github.com/Artanis1551/dot-node-viewer/issues/53).
- **Test Count:** 374 passed (`DotNodeViewer.Core.Tests`: 249, `DotNodeViewer.Layout.Tests`: 29, `DotNodeViewer.Analysis.Tests`: 17, `DotNodeViewer.App.Tests`: 79), 0 failed, 0 skipped.
- **Screenshots Taken:** None (no UI changes; UI panel is Stage S15, issue [#37](https://github.com/Artanis1551/dot-node-viewer/issues/37)).
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.sln -c Release` (0 warnings, 0 errors)
  - All 4 TUnit test binaries (`Core`, `Layout`, `Analysis`, `App`)
  - `dotnet pack src/DotNodeViewer.Analysis/DotNodeViewer.Analysis.csproj -c Release --no-build`
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -p:PublishAot=true`
  - `python3 -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml')); yaml.safe_load(open('.github/workflows/publish-nuget.yml'))"`

---

### Epic #61 — Core/Analysis Extractions & Demo UI Showcase (`#63`, `#66`, `#65`, `#62`, `#64`)
- **Stacked Branches:**
  1. `feature/issue-63-format-extensions` → `main` (`#63`)
  2. `feature/issue-66-ir-formatting` → `feature/issue-63-format-extensions` (`#66`)
  3. `feature/issue-65-subgraph-search-navigation` → `feature/issue-66-ir-formatting` (`#65`)
  4. `feature/issue-62-tensor-value-reader` → `feature/issue-65-subgraph-search-navigation` (`#62`)
  5. `feature/issue-64-model-subgraph-summary` → `feature/issue-62-tensor-value-reader` (`#64`)
- **Issues Addressed:** [#63](https://github.com/Artanis1551/dot-node-viewer/issues/63), [#66](https://github.com/Artanis1551/dot-node-viewer/issues/66), [#65](https://github.com/Artanis1551/dot-node-viewer/issues/65), [#62](https://github.com/Artanis1551/dot-node-viewer/issues/62), [#64](https://github.com/Artanis1551/dot-node-viewer/issues/64) (sub-issues of [#61](https://github.com/Artanis1551/dot-node-viewer/issues/61)).
- **What Was Built:**
  - **#63 — Supported File Extensions on `ModelFormatRegistry` + ADR 0013:**
    - Added [`docs/adr/0013-model-format-file-extensions.md`](../adr/0013-model-format-file-extensions.md) defining the additive default interface member `IModelFormatDetector.FileExtensions`, `RegisteredFormatDescriptor`, and `ModelFormatRegistry` extension query APIs (`RegisteredFormatDescriptors`, `SupportedExtensions`, `IsSupportedExtension`, `GetExtensions`).
    - Declared canonical extensions across all 8 built-in format detectors (`.tflite`, `.pte`, `.gguf`, `.keras`/`.h5`, `.pt2`, `.pt`/`.pth`, `.mlir`/`.mlirbc`, `.onnx`).
    - Replaced hardcoded extension lists and format-picker filters in `DotNodeViewer.App` (`ModelFilePickerHelper`, `MainWindowViewModel`, `MainWindow.axaml.cs`, `App.axaml.cs`, `LinuxXdndDropBridge.cs`, and dynamic format-pill strips in `MainView.axaml`).
  - **#66 — Culture-Invariant `IrFormatting` (`DotNodeViewer.Core.Ir`):**
    - Added `IrFormatting` covering all 13 `AttributeValue` union cases (`GetAttributeTypeName`, `FormatAttributeValue`), `FormatDataType`, `FormatShape`, `FormatTensorDescriptor`, and `FormatQuantization` (per-tensor/per-channel `AffineQuantization` and `BlockQuantization`) using `CultureInfo.InvariantCulture`.
    - Replaced `MainWindowViewModel.FormatModelFormatInfo` with `ModelFormatInfo.ToDisplayString()`, and wired `MainWindowViewModel` and `TensorInspectorViewModel` to `IrFormatting`.
  - **#65 — Layout-Free `Subgraph` Search & Child-Subgraph Navigation (`DotNodeViewer.Core.Abstractions`):**
    - Added `SubgraphSearchMatch`, `SubgraphSearchMatchKind`, `ChildSubgraphReference`, `GraphIndex.Search(...)`, `GraphIndex.GetChildSubgraphs(...)`, and `GraphIndex.GetAllChildSubgraphs()`.
    - Refactored `SearchPanelViewModel.PerformSearch` to delegate to `GraphIndex.Search` and updated `PropertiesPanelView.axaml` / `MainWindowViewModel` so both single `AttributeValue.Graph` and multi-branch `AttributeValue.GraphList` attributes render individual drill-down buttons.
    - Review follow-up: `GraphIndex.Search` ranks results (exact node name, exact operator, name substring, operator substring, category, then tensor/boundary-port matches; ties keep graph order) and applies `maxResults` after ranking; it searches only the given subgraph, not nested child subgraphs.
  - **#62 — Bounded `TensorValueReader` & Unified Decoding (`DotNodeViewer.Core` + `Analysis` + `App`):**
    - Promoted `ElementDecoder` from `DotNodeViewer.Analysis` to public `TensorElementDecoder` in `DotNodeViewer.Core.Abstractions` (including ONNX 2-nibble `VarintPacked` `Int4`/`UInt4` unpacking and per-tensor/per-channel `AffineQuantization` via `QuantizedDimension`).
    - Added `TensorValueReader`, `TensorValues`, `TensorValueReadOptions`, and `TensorValueReadStatus` with bounded element-count truncation (`maxElements`), `ExternalTensorDataReference` resolver support, and explicit `CompressedWeights` / `BlockQuantized` statuses.
    - Added `WeightStatisticsAnalyzer.AnalyzeTensorAsync` in `DotNodeViewer.Analysis`.
    - Refactored `TensorInspectorViewModel` (~500 lines removed) to use `TensorValueReader` for bounded previews + per-channel dequantization and `WeightStatisticsAnalyzer` for streaming full-tensor stats (`StdDev`, `HealthFlags`, exact/sampled header), with a sandboxed sibling-shard resolver in `MainWindowViewModel` and upgraded Weight Inspector UI in `PropertiesPanelView.axaml`.
    - Review follow-ups: `TensorValues.DiagnosticMessage` is set (and shown as a notice in the inspector) when a payload holds fewer elements than the declared shape; the statistics header labels quantized tensors as "Stored Values (Not Dequantized)"; [ADR 0014](../adr/0014-core-tensor-value-reading-and-ir-formatting.md) records the Core decoding/formatting additions and the amendment to the ADR 0010 split.
  - **#64 — Zero-I/O `ModelSummary` & `SubgraphSummary` (`DotNodeViewer.Analysis.Summary` + `App`):**
    - Added `SubgraphSummary.Compute(Subgraph)`, `ModelSummary.Compute(ModelGraph)`, and shared `TensorMetadataMetrics` so topology-only parameter/byte counts match `ModelWeightReport`.
    - Registered `ModelSummary`, `SubgraphSummary`, and `OperatorCategory` in `AnalysisJsonContext`.
    - Refactored `MainWindowViewModel.PopulateQuickSummary` / `PopulateSubgraphSummaries` to consume `ModelSummary` / `SubgraphSummary` and added the **Model Summary** card (parameters, weight storage, precision mix, delegate pills, and data-type storage breakdown) in `PropertiesPanelView.axaml`.
- **`README.md` & `docs/site/` Updates:**
  - Updated [`README.md`](../../README.md), [`docs/site/articles/library/unified-graph-ir.md`](../site/articles/library/unified-graph-ir.md), [`docs/site/articles/analysis/weight-statistics.md`](../site/articles/analysis/weight-statistics.md), [`docs/site/articles/visualizer/user-guide.md`](../site/articles/visualizer/user-guide.md), and [`docs/site/articles/toc.yml`](../site/articles/toc.yml), and added [`docs/site/articles/analysis/model-summary.md`](../site/articles/analysis/model-summary.md).
- **New ADRs Recorded:**
  - [`docs/adr/0013-model-format-file-extensions.md`](../adr/0013-model-format-file-extensions.md)
  - [`docs/adr/0014-core-tensor-value-reading-and-ir-formatting.md`](../adr/0014-core-tensor-value-reading-and-ir-formatting.md) & Known Limitations:**
  - Live desktop screenshot capture via `computer_use` was skipped because the `computer_use` MCP tool is not configured in this environment; all new/modified views (`MainView`, `PropertiesPanelView` Model Summary card, `GraphList` drill-down buttons, and Weight Inspector) are verified via headless Avalonia tests in `DotNodeViewer.App.Tests`.
  - Local `global.json` pins `.NET 8.0.100` while this environment has `.NET 10.0.113` installed; solution build and test binaries ran against `net8.0` targets via the installed SDK with `DOTNET_ROLL_FORWARD=LatestMajor`.
- **Test Count:** 404 passed in local verification (`DotNodeViewer.Core.Tests`: 265, `DotNodeViewer.Layout.Tests`: 29, `DotNodeViewer.Analysis.Tests`: 24, `DotNodeViewer.App.Tests`: 86), 0 failed, 0 skipped.
- **Verification Commands Run:**
  - `dotnet restore dot-node-viewer.sln` (offline local cache)
  - `dotnet build dot-node-viewer.sln -c Release --no-restore` (0 warnings, 0 errors)
  - `dotnet publish tools/DotNodeViewer.Cli/DotNodeViewer.Cli.csproj -c Release -r linux-x64 -p:PublishAot=true` (0 warnings, 0 errors; native binary `--help` verified)
  - All 4 TUnit test binaries (`DotNodeViewer.Core.Tests`, `DotNodeViewer.Layout.Tests`, `DotNodeViewer.Analysis.Tests`, `DotNodeViewer.App.Tests`)


### Keras Activation Shape Inference & Shared `ShapeMath` (#76)
- **Branch:** `feature/keras-shape-propagation` (off `main` at `58a1cf4`)
- **Issues:** Closes [#76](https://github.com/Artanis1551/dot-node-viewer/issues/76). Follow-ups filed: [#73](https://github.com/Artanis1551/dot-node-viewer/issues/73) (optimizer state listed as weights), [#74](https://github.com/Artanis1551/dot-node-viewer/issues/74) (other formats / public API), [#75](https://github.com/Artanis1551/dot-node-viewer/issues/75) (flaky allocation test).
- **What Was Built:**
  - **Bug fixed:** every Keras layer output except `InputLayer` was reported as the rank-0 `TensorShape.Scalar`, contradicting the IR contract (`Shape == null` is unknown, `Scalar` is rank 0). Unknown shapes are now `null`.
  - **`DotNodeViewer.Core.Shapes.ShapeMath` (`internal`):** format-independent arithmetic for convolution, pooling and transposed-convolution output lengths (`valid`/`same`, dilation), NumPy broadcasting, concatenation, reshape with `-1`, axis helpers, and dynamic-dimension propagation. Internal on purpose, so the frozen public Core surface is unchanged (no ADR required); see #74 for exposing it.
  - **`KerasShapeInference` (`internal`):** per-layer rules for convolution, pooling, global pooling, `Dense`, `Flatten`, `Reshape`, `Permute`, `RepeatVector`, `Embedding`, `LSTM`/`GRU`/`SimpleRNN`, `Bidirectional`, `TimeDistributed`, padding/upsampling, merge layers, and shape-preserving layers.
  - **`KerasFormatReader`:** infers each layer's output shape, recovers from the shape a layer recorded for itself (`batch_input_shape`, or Keras 3 `build_config.input_shape` stored on the layer entry, including the list form for multi-input layers), and emits one Info `DNV_KERAS_SHAPE_UNSUPPORTED` diagnostic per unsupported layer class.
- **Ground Truth (not self-referential):** `tools/model-gen/tf/gen_keras_shapes.py` (pinned `tensorflow-cpu==2.18.0`, `keras==3.8.0`) records Keras's own `layer.output.shape` as `primarySubgraph.layerOutputShapes` in the three existing Keras `*.truth.json` files (model binaries not regenerated) and generates `shape_zoo_cnn`, `shape_zoo_dynamic` and `shape_zoo_sequence` fixtures (all under 256 KB) with truth files. Golden `*.expected.json` changes are limited to the output shape (`[]` becoming the Keras-reported shape) and were each checked against the Keras value.
- **Tests:** `ShapeMathTests` (hand-computed values) and `KerasShapeInferenceTests` (every layer of six fixtures against Keras truth, unsupported-layer diagnostics, dynamic dimensions, legacy `batch_input_shape` seeding, `build_config` recovery). Both are added to the CI filters (`ci.yml`, `tools/ci/run-model-tests.sh`). Three `shape_zoo_*` manifest entries added.
- **`README.md` & `docs/site/` Updates:** Added "Activation Shape Inference" to [`docs/site/articles/formats/keras.md`](../site/articles/formats/keras.md), clarified unknown vs scalar in [`docs/site/articles/library/unified-graph-ir.md`](../site/articles/library/unified-graph-ir.md), and updated the Keras row in [`README.md`](../../README.md). `docfx metadata` and `docfx build --warningsAsErrors` pass with 0 warnings.
- **Deviations & Known Limitations:**
  - Hosts that treated Keras activation tensors as rank-0 now receive `null` shapes where inference is unavailable (for example `Cropping1D`, `Resizing`, `MultiHeadAttention`, custom layers), and real shapes elsewhere.
  - `IrFormatting.FormatShape(null)` still renders `"[]"`; tracked in #74.
  - The optimizer-state weights issue reported with this work is not fixed here (#73).
  - The ONNX `MobileNetV2_ParseAllocationBudget` test failed intermittently in full-solution runs and passed alone every time (#75).
- **Test Count:** 433 passed (`DotNodeViewer.Core.Tests`: 294, `DotNodeViewer.Layout.Tests`: 29, `DotNodeViewer.Analysis.Tests`: 24, `DotNodeViewer.App.Tests`: 86), 0 failed on the final run.
- **Verification Commands Run:**
  - `dotnet build dot-node-viewer.sln -c Release` (0 warnings, 0 errors)
  - `dotnet test dot-node-viewer.sln -c Release`
  - `tools/model-gen/tf/.venv/Scripts/python tools/model-gen/tf/gen_keras_shapes.py`
  - `dotnet tool run docfx metadata docs/site/docfx.json --warningsAsErrors` and `dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors`