# `dot-node-viewer`

[![CI](https://github.com/Artanis1551/dot-node-viewer/actions/workflows/ci.yml/badge.svg)](https://github.com/Artanis1551/dot-node-viewer/actions/workflows/ci.yml)
[![Documentation](https://github.com/Artanis1551/dot-node-viewer/actions/workflows/docs.yml/badge.svg)](https://artanis1551.github.io/dot-node-viewer/)
[![NuGet DotNodeViewer.Core](https://img.shields.io/nuget/v/DotNodeViewer.Core.svg?label=NuGet%20Core)](https://www.nuget.org/packages/DotNodeViewer.Core/)
[![NuGet DotNodeViewer.Layout](https://img.shields.io/nuget/v/DotNodeViewer.Layout.svg?label=NuGet%20Layout)](https://www.nuget.org/packages/DotNodeViewer.Layout/)
[![NuGet DotNodeViewer.Cli](https://img.shields.io/nuget/v/DotNodeViewer.Cli.svg?label=NuGet%20Cli)](https://www.nuget.org/packages/DotNodeViewer.Cli/)

**`dot-node-viewer`** is a high-performance, NativeAOT- and WebAssembly-compatible `.NET 8` rewrite of [Netron](https://github.com/lutzroeder/netron), split into reusable pure-C# libraries for neural network graph extraction (`DotNodeViewer.Core`) and layered graph layout (`DotNodeViewer.Layout`), paired with a cross-platform Avalonia visualizer (`DotNodeViewer.App`, `DotNodeViewer.Desktop`, `DotNodeViewer.Browser`) and CLI tool (`DotNodeViewer.Cli`).

📖 **Live Documentation & API Reference:** [https://artanis1551.github.io/dot-node-viewer/](https://artanis1551.github.io/dot-node-viewer/)  
🚀 **Live WebAssembly Demo App:** [https://artanis1551.github.io/dot-node-viewer/demo/](https://artanis1551.github.io/dot-node-viewer/demo/)

---

## Architectural Highlights

- **Pure Immutable C# Record Unified Graph IR (`DotNodeViewer.Core.Ir`):**
  Every supported model format maps into a strongly typed, immutable record hierarchy (`ModelGraph`, `Subgraph`, `GraphNode`, `NodePort`, `GraphPort`, `TensorEdge`, `TensorDescriptor`, `TensorShape`, `TensorDimension`, `NodeAttribute`, `AttributeValue`, `QuantizationInfo`, `TensorDataSource`). Format-specific binary schemas are strictly `internal`.
- **Zero-Allocation Topology Scanning & Lazy Weight Slices (`DotNodeViewer.Core.Abstractions`):**
  Model parsers never buffer full model files in memory or allocate arrays for tensor weights during graph extraction. Raw weight payloads are recorded as lightweight `TensorDataSlice(StreamOffset, ByteLength, DataType, Encoding)` references and loaded on demand via `TensorDataLoader`.
- **Non-Destructive Probing & Reflection-Free Format Registry:**
  `ModelProbe` peeks the first 64 header bytes and lazily inspects ZIP central-directory entries while restoring `Stream.Position`. `ModelFormatRegistry` wires `IModelFormatDetector` and `IModelFormatReader` implementations without runtime reflection.
- **Zero UI Leakage in Core & Layout:**
  `DotNodeViewer.Core` and `DotNodeViewer.Layout` have zero dependencies on `Avalonia`, `SkiaSharp`, or rendering packages—enforced at build time via MSBuild guardrails in `Directory.Build.props` and at test time via `PublicApiEncapsulationTests`.
- **NativeAOT & WebAssembly Ready:**
  Library projects and `DotNodeViewer.Cli` compile with `IsAotCompatible=true`, `IsTrimmable=true`, `EnableTrimAnalyzer=true`, and `EnableAotAnalyzer=true` with `TreatWarningsAsErrors=true`.

---

## Solution Structure

```text
dot-node-viewer.sln
├── src/
│   ├── DotNodeViewer.Core/       # Pure C# Unified Graph IR + format detectors & streaming readers
│   ├── DotNodeViewer.Layout/     # Pure C# Sugiyama/dagre layered graph layout (depends ONLY on Core)
│   ├── DotNodeViewer.Analysis/   # Pure C# UI-free analysis: weight stats, histograms, zero-I/O ModelSummary (depends ONLY on Core)
│   ├── DotNodeViewer.App/        # Shared Avalonia UI, ViewModels, GraphCanvas, Themes (depends on Core + Layout + Analysis)
│   ├── DotNodeViewer.Desktop/    # Cross-platform desktop executable (Linux / macOS / Windows)
│   └── DotNodeViewer.Browser/    # WebAssembly (net8.0, browser-wasm) head
├── tools/
│   ├── DotNodeViewer.Cli/        # CLI tool: detect, inspect, snapshot, cmdstream, stats
│   └── model-gen/                # Deterministic Python scripts + pinned requirements (onnx/, tf/, torch/, stats/)
├── docs/
│   ├── site/                     # DocFX documentation website source (Diátaxis guides + C# API reference)
│   ├── adr/                      # Architecture Decision Records (0001..0012+)
│   ├── design/                   # Design documents (design system, Analysis package)
│   └── roadmap/                  # PROGRESS.md and sequential stage briefs (S00..S14)
└── tests/
    ├── DotNodeViewer.Core.Tests/ # TUnit tests: synthetic fixtures + manifest-driven golden snapshots
    ├── DotNodeViewer.Layout.Tests/
    ├── DotNodeViewer.Analysis.Tests/
    └── DotNodeViewer.App.Tests/  # Headless Avalonia + ViewModel tests
```

---

## Supported Model Formats

| Format | Extensions | Format ID | Capabilities | Status |
|---|---|---|---|---|
| [**ONNX**](docs/site/articles/formats/onnx.md) | `.onnx` | `onnx` | Streaming `ModelProto`/`GraphProto`, IR v3 initializer filtering, symbolic/dynamic shapes, `If`/`Loop`/`Scan` subgraphs, `FunctionProto`, lazy weight slices & `external_data` references | **Supported (S02)** |
| [**TensorFlow Lite**](docs/site/articles/formats/tflite.md) | `.tflite` | `tflite` | Bounds-checked FlatBuffers (`TFL3`), zero-copy `Buffer.data` & external `offset`/`size` weight slices, per-tensor/per-channel `INT8` `AffineQuantization`, fused activations, `IF`/`WHILE`/`CALL_ONCE` subgraphs, and `CUSTOM` NPU delegate slices | **Supported (S03)** |
| [**ExecuTorch**](docs/site/articles/formats/executorch.md) | `.pte` | `executorch` | FlatBuffers (`ET12` / `ET1x`), `eh00` extended header, inline & segmented lazy constant weight slices, dynamic bound shapes, portable ATen operators, and on-demand delegate unwrapping (`XnnpackBackend` `XH00`/`XN01` and `EthosUBackend`) | **Supported (S07 / W11)** |
| [**PyTorch (`state_dict` & TorchScript)**](docs/site/articles/formats/pytorch.md) | `.pt`, `.pth` | `pytorch` | PKZIP container, safe `PickleMachine` VM (protocols 2–5, zero reflection), TorchScript Python AST mini-parser with module inlining, scripted `if` control flow fallback, hierarchical `state_dict` parameter grouping, and lazy weight slicing | **Supported (S08)** |
| [**PyTorch ExportedProgram**](docs/site/articles/formats/pytorch.md#pytorch-2-exportedprogram-pt2) | `.pt2` | `pytorch-pt2` | `torch.export` PKZIP archive, `ExportedProgram` JSON schema, ATen operators, symbolic `SymInt` dimensions & `range_constraints`, parameter/buffer initializer isolation, and zero-allocation lazy stored weight slicing | **Supported (S09)** |
| [**Keras v3 & Legacy HDF5**](docs/site/articles/formats/keras.md) | `.keras`, `.h5` | `keras` | Keras v3 PKZIP archive (`config.json` + `model.weights.h5`), legacy HDF5 `.h5` (`model_config`), pure C# `Hdf5File` reader over `RandomAccessSource`, Sequential and Functional graphs with residual skip connections, inferred activation shapes for common layers, weights-only fallback, and contiguous dataset lazy slicing | **Supported (S10)** |
| [**MLIR (Textual & Bytecode)**](docs/site/articles/formats/mlir.md) | `.mlir`, `.mlirbc` | `mlir` | Streaming LLVM MLIR Bytecode (`ML\xEFR`) & textual assembly across StableHLO/VHLO, TOSA, Torch-MLIR (`torch.quantized_decomposed`, `torch.torchao`), Triton (`tt.*`), IREE, and Linalg; nested region subgraphs, `UInt128` shape overflow guard, single-`?` dim inference, and lazy `kResource` slicing | **Supported (W13)** |
| [**GGUF**](docs/site/articles/formats/gguf.md) | `.gguf` | `gguf` | Streaming GGUF v1–v3 (LE/BE) header & metadata scanner, bounded tokenizer array summarization, GGML block-quantized type catalog (`Q4_0`–`Q8_K`, `IQ*`, `TQ*`, `MXFP4`), hierarchical LLM/MoE/SSM/Engram/audio block synthesis with drill-down subgraphs, and zero-allocation lazy weight slicing | **Supported (W12)** |
| [**Arm Ethos-U NPU Delegate**](docs/site/articles/formats/ethos-u.md) | *(embedded in `.tflite` / `.pte`)* | `ethos-u` | On-demand hardware microcode decompilation for Ethos-U55/U65/U85, Vela `COP1` & driver payload `ETHU` readers, zero-allocation command stream decoder, register state machine, last-writer-wins address dataflow edge inference, and raw disassembly listing | **Supported (W01)** |

---

## Core Library (`DotNodeViewer.Core`) Overview

`DotNodeViewer.Core` can be embedded directly in any .NET 8+ application, CLI tool, or WebAssembly app to inspect neural network topologies:

```csharp
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

await using FileStream stream = File.OpenRead("model.onnx");

// 1. Discover supported file extensions directly from the registry:
IReadOnlyList<string> extensions = ModelFormatRegistry.Default.SupportedExtensions;

// 2. Detect and extract the Unified Graph IR without loading raw weight tensors into memory:
ModelGraph graph = await ModelFormatRegistry.Default.ReadAsync(
    stream,
    new ModelReadOptions { FileName = "model.onnx" });

Subgraph primary = graph.PrimarySubgraph!;
GraphIndex index = new(primary);

// 3. Layout-free search, child-subgraph navigation, and IR formatting:
IReadOnlyList<SubgraphSearchMatch> convMatches = index.Search("Conv");
foreach (GraphNode node in primary.Nodes)
{
    IReadOnlyList<ChildSubgraphReference> children = GraphIndex.GetChildSubgraphs(node);
    Console.WriteLine($"{node.Name}: {node.Operator.Name} ({node.Operator.Category})");
}

// 4. Bounded weight value decoding (with per-channel affine dequantization):
TensorEdge? weight = primary.Tensors.FirstOrDefault(t => t.Kind == TensorKind.Initializer);
if (weight is not null)
{
    TensorValues preview = await TensorValueReader.ReadAsync(stream, weight, maxElements: 64);
    Console.WriteLine($"Decoded {preview.Values.Count} values (status={preview.Status})");
}
```

---

## Layout Engine (`DotNodeViewer.Layout`) Overview

`DotNodeViewer.Layout` is a pure C#, zero-UI-dependency Sugiyama/dagre layered graph layout engine paired with `ModelGraphLayoutAdapter`, which collapses static `Initializer`/`Constant` tensors into compact parameter rows inside operator node cards, renders `GraphInput`/`GraphOutput` ports as terminal pills, surfaces fused activation badges, and routes cubic Bézier edges. `VisualSubgraphLayout` embeds a 2D spatial hash grid (`SpatialGridIndex`), precomputed edge bounding boxes, zero-allocation viewport culling, and thread-safe 1-hop adjacency queries:

```csharp
using DotNodeViewer.Layout;

VisualSubgraphLayout layout = ModelGraphLayoutAdapter.Default.CreateLayout(
    graph,
    new LayoutOptions { Direction = LayoutDirection.TopToBottom });

// O(1) hit-testing, viewport culling, and 1-hop neighborhood queries:
VisualNode? hit = layout.FindNodeAt(worldX, worldY);
VisibleLayoutElements visible = layout.GetVisibleElements(new BoundingBox(0, 0, 1280, 720));
if (hit is not null)
{
    IReadOnlyList<VisualEdge> connected = layout.GetConnectedEdges(hit.Id);
    IReadOnlyList<VisualNode> neighbors = layout.GetAdjacentNodes(hit.Id);
}
```

---

## Desktop Visualizer (`DotNodeViewer.Desktop`)

`DotNodeViewer.Desktop` is the cross-platform Avalonia visualizer shell for inspecting neural network architectures, tensor dimensions, and quantization parameters.

```bash
# Launch empty shell (drag-and-drop or file picker)
dotnet run --project src/DotNodeViewer.Desktop -c Release

# Launch directly with a model file
dotnet run --project src/DotNodeViewer.Desktop -c Release -- tests/DotNodeViewer.Core.Tests/Fixtures/tflite/tiny_cnn_int8.tflite
```

### Visualizer Features
- **Cross-Platform Drag-and-Drop Loading:** Drop model files directly onto the desktop window or browser canvas with pre-drop format validation, multi-file companion weight handling (e.g. pairing `.onnx` with `.onnx.data`), directory scanning, and `Escape` key dismissal.
- **Interactive GraphCanvas:** Immediate-mode rendering of neural network topologies directly via Avalonia `DrawingContext` maintaining interactive framerates even on large models (`mobilenetv2`).
- **Navigation & Pan/Zoom:** Canvas dragging, middle-mouse pan, trackpad scroll, zoom-around-cursor (`Ctrl` + wheel), keyboard shortcuts (`Ctrl+O` / `Cmd+O` open model, `Ctrl+F` search, `Tab`, `Up`/`Down` connected traversal, `F` or `Ctrl+0` zoom-to-fit, `Escape`), and bottom-right HUD controls.
- **On-Demand Weight Inspector:** Inspects raw weights on demand via `TensorValueReader` and `WeightStatisticsAnalyzer` without eager allocations. Decodes FP32, FP16, BF16, FP8 (E4M3/E5M2), INT4/UINT4, INT8/UINT8, INT16/32/64, displays full-tensor streaming statistics (`Min`, `Max`, `Mean`, `StdDev`, `Zero %`, `NaN/Inf`, health flags), renders per-tensor and per-channel affine-dequantized values, and flags encoded (`EthosUCompressedWeights`, `GgmlQuantizedBlock`) or external shard payloads explicitly.
- **Categorized Search (`Ctrl+F`):** Searches across operator types, instance names, categories, and tensors with keyboard navigation and camera centering on matched nodes.
- **1-Hop Neighborhood Highlighting & Dimming:** Dynamically highlights predecessor (amber) and successor (emerald) connections while dimming unrelated graph branches to 25% opacity.
- **Interactive Minimap:** Collapsible bottom-left minimap displaying the full graph layout and draggable viewport indicator for spatial navigation in large models.
- **Subgraph Breadcrumb Drill-Down:** Inspects nested control-flow branches (`If`, `Loop`, `Scan`) with hierarchic breadcrumb navigation (`Root: main > If_0: then_branch`) and back/escape support.
- **Architecture & Conversion Telemetry:** Metrics bar reporting total parameter count, uncompressed memory volume, precision distribution (`INT8`, `FP32`, `FP16`), hardware delegate blocks (`XNNPACK`), and non-fatal parser diagnostics.
- **Semantic Category Nodes:** Header bands indicating operator categories (`Layer`, `Activation`, `Normalization`, `Pooling`, `Quantization`, etc.) with operator title and scoped node name.
- **Collapsed Initializer Rows:** Single-consumer parameter weights and biases are collapsed directly inside operator cards with tabular shape and data type callouts.
- **Quantized Edge Indicators:** Directed spline routing with directional arrowheads, tensor shape labels, and hardware acceleration indicators for quantized activations.
- **Contextual Properties Sidebar:** Model overview (when no node selected) and node inspector with typed attributes, runtime inputs, lazy weights, and quantized output descriptors.
- **Dual Theme Support:** Dark and light display modes with persistent user preference.

![Valid Model File Drop Target](docs/screenshots/W06/02-visual-drop-overlay-valid.png)
*Figure 1: Drop target overlay displayed when dragging a supported neural network model file.*

![On-Demand Weight Inspector](docs/screenshots/S11/02-tflite-weight-inspector.png)
*Figure 2: On-demand Tensor Weight Inspector displaying raw INT8 weights and affine-dequantized real values with summary statistics.*

![1-Hop Neighborhood Highlighting](docs/screenshots/S11/03-executorch-xnnpack-neighborhood.png)
*Figure 3: ExecuTorch model showing XNNPACK delegate badge and 1-hop neighborhood highlighting with unrelated branches dimmed.*

![Fast Categorized Search](docs/screenshots/S11/04-pytorch-search.png)
*Figure 4: Categorized Search (`Ctrl+F`) matching operator types and centering the target node.*

![Subgraph Breadcrumb Drill-down](docs/screenshots/S11/01-onnx-subgraph-drilldown.png)
*Figure 5: ONNX control-flow model drilled into nested If subgraph with breadcrumb navigation.*

![Minimap in Dark and Light Themes](docs/screenshots/S11/05-keras-residual-minimap-dark.png)
*Figure 6: Keras functional residual model with skip connections, architecture telemetry bar, and collapsible minimap.*

---

## WebAssembly Visualizer (`DotNodeViewer.Browser`)

`DotNodeViewer.Browser` is the browser WebAssembly (`net8.0`, `browser-wasm`) head running completely client-side in the browser via Avalonia 11 for WebAssembly. It requires no backend server, preserving complete model privacy by parsing topologies and inspecting tensor slices locally in the browser sandbox.

- **Shared UI & Logic:** Hosts the shared `MainView` with 100% feature parity with the desktop application (pan/zoom canvas, categorized search, weight inspector, subgraph drilldown, and minimap).
- **Safe Browser Streaming (`BrowserStreamAdapter`):** Implements a chunked streaming adapter using `ArrayPool<byte>.Shared` and a configurable 512 MB memory guard to prevent browser tab out-of-memory crashes on oversized models.

```bash
# Publish client-side WebAssembly AppBundle
dotnet publish src/DotNodeViewer.Browser -c Release -r browser-wasm

# Serve locally at http://localhost:8080
python3 -m http.server 8080 --directory src/DotNodeViewer.Browser/bin/Release/net8.0/browser-wasm/AppBundle
```

---

## NativeAOT Compilation

`DotNodeViewer.Cli` and `DotNodeViewer.Desktop` support zero-warning NativeAOT compilation (`PublishAot=true`):

```bash
# Publish self-contained NativeAOT CLI tool (~3.8 MB binary)
dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true

# Publish self-contained NativeAOT Desktop visualizer (~19 MB binary)
dotnet publish src/DotNodeViewer.Desktop -c Release -p:PublishAot=true -r linux-x64
```

![NativeAOT Desktop Verification](docs/screenshots/S12/01-nativeaot-desktop-verified.png)
*Figure 7: NativeAOT compiled DotNodeViewer.Desktop binary verified via automated desktop harness on Linux x64.*

---

### Arm Ethos-U NPU Command Stream Unwrapping

Neural networks compiled with the Arm Vela compiler (`.tflite`) or lowered via ExecuTorch (`EthosUBackend` in `.pte`) collapse dozens or hundreds of operators into a single opaque delegate node. `dot-node-viewer` provides on-demand microcode decompilation:

- **Expandable Delegate Badge:** Collapsed nodes display an `Ethos-U · Expandable` badge and an `⚡ Unwrap Delegate Subgraph ➔` action button.
- **Synthesized Dataflow:** Double-clicking or expanding decompiles the binary command stream, traces the register state machine, and reconstructs intermediate operator boundaries (`NPU_OP_CONV`, `NPU_OP_DEPTHWISE`, `NPU_OP_DMA`, `NPU_OP_POOL`, `NPU_OP_ELEMENTWISE`).
- **Memory Address Edge Inference:** Activations are wired topologically by matching output buffer addresses to subsequent input feature map reads (`OFM` -> `IFM`).
- **Hardware Register Inspection:** Properties sidebar displays IFM/OFM shapes, precisions, quantization zero points, kernel configuration, block configs, and an interactive scrollable monospace microcode disassembly listing.

![Ethos-U Expanded Subgraph](docs/screenshots/W01/02-ethos-u-expanded-subgraph.png)
*Figure 8: Decompiled Ethos-U NPU delegate execution graph with synthesized memory dataflow edges and breadcrumb navigation.*

---

## NuGet Packages & Automated Releases

The core model parsing, layout engines, and CLI tool are packaged as independent, AOT-compatible NuGet packages with centralized SemVer versioning (`Directory.Build.props`), Source Link, `.snupkg` symbols, and SLSA build provenance:

* **`DotNodeViewer.Core`**: Pure C# Unified Graph IR, format detectors, streaming readers for ONNX, TFLite, ExecuTorch, PyTorch, Keras, MLIR and GGUF, plus lazy tensor data loaders.
* **`DotNodeViewer.Layout`**: Pure C# Sugiyama-style layered graph layout engine and spatial grid index for neural network topologies.
* **`DotNodeViewer.Analysis`**: Pure C# UI-free analysis library for streaming weight statistics, histograms, health indicators, zero-I/O structural summaries (`ModelSummary` / `SubgraphSummary`), and node metric providers.
* **`DotNodeViewer.Cli`**: Cross-platform `.NET 8` Global Tool (`dot-node-viewer`) for format detection, graph inspection, golden snapshots, NPU command stream disassembly, and streaming weight statistics (`stats`).

```bash
# Install libraries in your .NET 8+ project (from NuGet.org)
dotnet add package DotNodeViewer.Core
dotnet add package DotNodeViewer.Layout
dotnet add package DotNodeViewer.Analysis

# Install CLI as a .NET Global Tool
dotnet tool install -g DotNodeViewer.Cli

# Pack NuGet packages locally
dotnet pack src/DotNodeViewer.Core -c Release -o ./artifacts/packages
dotnet pack src/DotNodeViewer.Layout -c Release -o ./artifacts/packages
dotnet pack src/DotNodeViewer.Analysis -c Release -o ./artifacts/packages
dotnet pack tools/DotNodeViewer.Cli -c Release -o ./artifacts/packages

# Cut and verify a SemVer release tag (maintainers)
./tools/tag-release.sh --dry-run 0.12.0
```

Packages are automatically verified, attested (`actions/attest-build-provenance`), and published to **NuGet.org**, **GitHub Packages**, and **GitHub Releases** on `v*` tag pushes via `.github/workflows/publish-nuget.yml`. See the [NuGet Packages & Releases Guide](docs/site/articles/library/nuget-packages-and-releases.md) for GitHub Packages setup and provenance verification.

---

## CLI Tool (`DotNodeViewer.Cli`)

`DotNodeViewer.Cli` can be installed globally (`dotnet tool install -g DotNodeViewer.Cli`, exposing `dot-node-viewer`) or executed directly from source via `dotnet run`:

```bash
# Using the installed global tool
dot-node-viewer detect <path-to-model>
dot-node-viewer inspect <path-to-model> --expand-delegates
dot-node-viewer cmdstream <path-to-model> [--node <name>]
dot-node-viewer snapshot <path-to-model> --id <model-id>

# Or running directly from source:
# Detect a model file's format ID from its header / container entries
dotnet run --project tools/DotNodeViewer.Cli -c Release -- detect <path-to-model>

# Print a human-readable summary of format, producer, subgraphs, inputs, and outputs
dotnet run --project tools/DotNodeViewer.Cli -c Release -- inspect <path-to-model>

# Inspect model architecture and decompile embedded delegate subgraphs
dotnet run --project tools/DotNodeViewer.Cli -c Release -- inspect <path-to-model> --expand-delegates

# Disassemble raw NPU hardware microcode instructions (byte offsets, hex, mnemonics)
dotnet run --project tools/DotNodeViewer.Cli -c Release -- cmdstream <path-to-model> [--node <name>]

# Emit a deterministic .expected.json topology snapshot to stdout
dotnet run --project tools/DotNodeViewer.Cli -c Release -- snapshot <path-to-model> --id <model-id>
```

---

## Quick Start

See [`PREREQUISITES.md`](PREREQUISITES.md) for full development machine setup instructions.

```bash
# Restore local .NET tools (DocFX)
dotnet tool restore

# Build entire solution in Release mode (zero warnings allowed)
dotnet build dot-node-viewer.sln -c Release

# Run all TUnit tests on Microsoft.Testing.Platform
dotnet test dot-node-viewer.sln -c Release

# Publish NativeAOT CLI binary to verify AOT & trimming compliance
dotnet publish tools/DotNodeViewer.Cli -c Release -p:PublishAot=true

# Build the DocFX documentation website and API reference
dotnet tool run docfx build docs/site/docfx.json --warningsAsErrors

# Build (metadata + site) and serve the documentation website locally at http://localhost:8080
dotnet tool run docfx docs/site/docfx.json --serve
```

---

## Documentation & Governance

- [**Live Documentation Website (GitHub Pages)**](https://artanis1551.github.io/dot-node-viewer/)
- [**Live WebAssembly Demo App**](https://artanis1551.github.io/dot-node-viewer/demo/)
- [**Documentation Website Source (`docs/site/`)**](docs/site/index.md)
  - [Tutorial: Getting Started](docs/site/articles/getting-started.md)
  - [Explanation: Unified Graph IR & Architecture](docs/site/articles/library/unified-graph-ir.md)
  - [Explanation: Performance Architecture & NativeAOT](docs/site/articles/architecture/performance-and-aot.md)
  - [How-To & Reference: Layered Graph Layout Engine (`DotNodeViewer.Layout`)](docs/site/articles/library/layout-engine.md)
  - [Reference: Supported Model Formats](docs/site/articles/formats/overview.md)
  - [Reference: Arm Ethos-U NPU Delegate](docs/site/articles/formats/ethos-u.md)
  - [Reference: CLI Tool (`DotNodeViewer.Cli`)](docs/site/articles/cli/reference.md)
  - [Reference: Domain Glossary](docs/site/articles/glossary.md)
  - [How-To: Installing NuGet Packages & Releasing](docs/site/articles/library/nuget-packages-and-releases.md)
  - [How-To: Visualizer User Guide](docs/site/articles/visualizer/user-guide.md)
  - [How-To: Inspecting Arm Ethos-U Delegates](docs/site/articles/visualizer/inspecting-ethos-u-delegates.md)
  - [How-To: Running in the Browser (WebAssembly)](docs/site/articles/visualizer/webassembly.md)
- [**Development Prerequisites (`PREREQUISITES.md`)**](PREREQUISITES.md)
- [**Domain Glossary (`GLOSSARY.md`)**](GLOSSARY.md)
- [**Architecture Decision Records (`docs/adr/`)**](docs/adr/)
- [**Roadmap & Stage Progress (`docs/roadmap/PROGRESS.md`)**](docs/roadmap/PROGRESS.md)
- [**Backlog & planned features (GitHub Issues)**](https://github.com/Artanis1551/dot-node-viewer/issues) — Analysis initiative epic [#34](https://github.com/Artanis1551/dot-node-viewer/issues/34); design in [`docs/design/analysis-package.md`](docs/design/analysis-package.md)
