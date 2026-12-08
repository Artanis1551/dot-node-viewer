# ADR 0013: Exposing Supported File Extensions on `ModelFormatRegistry`

- **Status:** Accepted
- **Date:** 2026-12-09
- **Stage:** Issue #63 (Epic #61)

## Context

Under [ADR 0006](0006-ir-v1.md), the v1 `DotNodeViewer.Core.Ir` and `DotNodeViewer.Core.Abstractions` contracts—including `ModelFormatInfo` and `IModelFormatDetector`—are frozen unless a superseding ADR documents an extension.

Currently, neither `ModelFormatInfo` nor `IModelFormatDetector` declares the file extensions associated with a model format. As a result, `DotNodeViewer.App` (`MainWindowViewModel.SupportedModelExtensions`, `IsSupportedModelExtension`, `MainWindow.axaml.cs`, `App.axaml.cs`, `MainView.axaml`, and `LinuxXdndDropBridge.cs`) and external host applications must hardcode extension lists and format-picker filters that drift whenever a new format (such as GGUF or MLIR) is added to `ModelFormatRegistry`.

We need a single source of truth in `DotNodeViewer.Core.Abstractions` without breaking existing `IModelFormatDetector` implementations or changing `ModelFormatInfo`'s serialized display names in golden topology snapshots.

## Decision

1. **Additive Default Interface Member on `IModelFormatDetector`:**
   Add `IReadOnlyList<string> FileExtensions => [];` to `IModelFormatDetector` as a default interface member so existing external detectors continue to compile without source breaking changes. Built-in detectors override `FileExtensions` with their canonical lowercase extensions (e.g., `[".onnx"]`, `[".tflite"]`, `[".pte"]`, `[".pt", ".pth"]`, `[".pt2"]`, `[".keras", ".h5"]`, `[".mlir", ".mlirbc"]`, `[".gguf"]`).
2. **Preserve `ModelFormatInfo` Unchanged:**
   `ModelFormatInfo(Id, DisplayName, Version)` remains unchanged so golden `.expected.json` snapshots and binary/API compatibility are preserved.
3. **Add `RegisteredFormatDescriptor` and Registry Query APIs:**
   - Introduce `public sealed record RegisteredFormatDescriptor(ModelFormatInfo Format, IReadOnlyList<string> FileExtensions);` in `DotNodeViewer.Core.Abstractions`.
   - Extend `ModelFormatRegistry` with:
     - `RegisteredFormatDescriptors` (`IReadOnlyList<RegisteredFormatDescriptor>`) returning normalized, deduplicated lowercase extensions with leading `.` per registered format in registration order.
     - `SupportedExtensions` (`IReadOnlyList<string>`) returning the distinct normalized lowercase extensions across all registered formats.
     - `IsSupportedExtension(string? extension)` performing case-insensitive matching (with or without a leading `.`).
     - `GetExtensions(ModelFormatId formatId)` returning the normalized extensions for a specific registered format.
4. **Thin Host Integration:**
   `DotNodeViewer.App` derives file-picker filters, drag-and-drop validation, error messages, and supported-format UI badges directly from `ModelFormatRegistry.Default`.

## Consequences

- **Positive:** Single source of truth for supported model file extensions across `DotNodeViewer.Core`, `DotNodeViewer.App`, and third-party hosts; zero drift when new formats are registered.
- **Compatibility:** Using a default interface member on `IModelFormatDetector` and adding new methods/properties on `ModelFormatRegistry` preserves backwards source and snapshot compatibility with ADR 0006.
- **Downstream:** Any new `IModelFormatDetector` added in future format PRs should override `FileExtensions` so UI filters, drop validation, and host tooling automatically pick up the new format.
