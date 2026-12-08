using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Core.Tests;

/// <summary>
/// Unit tests for <see cref="ModelFormatRegistry"/> and <see cref="IModelFormatDetector.FileExtensions"/>.
/// </summary>
public sealed class ModelFormatExtensionsTests
{
    [Test]
    public async Task DefaultRegistry_EveryBuiltInFormat_DeclaresExpectedExtensions()
    {
        ModelFormatRegistry registry = ModelFormatRegistry.Default;
        IReadOnlyList<RegisteredFormatDescriptor> descriptors = registry.RegisteredFormatDescriptors;

        await Assert.That(descriptors.Count).IsEqualTo(registry.RegisteredFormats.Count);
        await Assert.That(descriptors.Count).IsGreaterThanOrEqualTo(8);

        await Assert.That(registry.GetExtensions(ModelFormatId.Onnx)).IsEquivalentTo([".onnx"]);
        await Assert.That(registry.GetExtensions(ModelFormatId.Tflite)).IsEquivalentTo([".tflite"]);
        await Assert.That(registry.GetExtensions(ModelFormatId.ExecuTorch)).IsEquivalentTo([".pte"]);
        await Assert.That(registry.GetExtensions(ModelFormatId.PyTorch)).IsEquivalentTo([".pt", ".pth"]);
        await Assert.That(registry.GetExtensions(ModelFormatId.PyTorchPt2)).IsEquivalentTo([".pt2"]);
        await Assert.That(registry.GetExtensions(ModelFormatId.Keras)).IsEquivalentTo([".keras", ".h5"]);
        await Assert.That(registry.GetExtensions(ModelFormatId.Mlir)).IsEquivalentTo([".mlir", ".mlirbc"]);
        await Assert.That(registry.GetExtensions(ModelFormatId.Gguf)).IsEquivalentTo([".gguf"]);
    }

    [Test]
    public async Task DefaultRegistry_SupportedExtensions_ContainsAllNormalizedUniqueExtensions()
    {
        IReadOnlyList<string> supported = ModelFormatRegistry.Default.SupportedExtensions;

        string[] expected = [".tflite", ".pte", ".gguf", ".keras", ".h5", ".pt2", ".pt", ".pth", ".mlir", ".mlirbc", ".onnx"];
        foreach (string ext in expected)
        {
            await Assert.That(supported).Contains(ext);
        }

        await Assert.That(supported.Distinct(StringComparer.OrdinalIgnoreCase).Count()).IsEqualTo(supported.Count);
    }

    [Test]
    public async Task IsSupportedExtension_HandlesCaseLeadingDotWhitespaceAndUnknown()
    {
        ModelFormatRegistry registry = ModelFormatRegistry.Default;

        await Assert.That(registry.IsSupportedExtension(".onnx")).IsTrue();
        await Assert.That(registry.IsSupportedExtension("ONNX")).IsTrue();
        await Assert.That(registry.IsSupportedExtension("  .MlIrBc ")).IsTrue();
        await Assert.That(registry.IsSupportedExtension("pth")).IsTrue();

        await Assert.That(registry.IsSupportedExtension(null)).IsFalse();
        await Assert.That(registry.IsSupportedExtension("")).IsFalse();
        await Assert.That(registry.IsSupportedExtension("   ")).IsFalse();
        await Assert.That(registry.IsSupportedExtension(".")).IsFalse();
        await Assert.That(registry.IsSupportedExtension(".bin")).IsFalse();
        await Assert.That(registry.IsSupportedExtension(".data")).IsFalse();
    }

    [Test]
    public async Task CustomDetector_WithoutOverridingFileExtensions_DefaultsToEmptyAndNormalizesWhenProvided()
    {
        ModelFormatRegistry registry = new();
        registry.Register(new LegacyDummyDetector(), new DummyReader(new ModelFormatId("legacy")));
        registry.Register(new MixedCaseDetector(), new DummyReader(new ModelFormatId("mixed")));

        await Assert.That(registry.GetExtensions(new ModelFormatId("legacy")).Count).IsEqualTo(0);
        await Assert.That(registry.GetExtensions(new ModelFormatId("unknown")).Count).IsEqualTo(0);
        await Assert.That(registry.GetExtensions(new ModelFormatId("mixed"))).IsEquivalentTo([".foo", ".bar"]);
        await Assert.That(registry.SupportedExtensions).IsEquivalentTo([".foo", ".bar"]);
        await Assert.That(registry.IsSupportedExtension(".FOO")).IsTrue();
        await Assert.That(registry.IsSupportedExtension("bar")).IsTrue();
    }

    private sealed class LegacyDummyDetector : IModelFormatDetector
    {
        public ModelFormatInfo Format { get; } = new(new ModelFormatId("legacy"), "Legacy");

        public bool CanRead(ModelProbe probe) => false;
    }

    private sealed class MixedCaseDetector : IModelFormatDetector
    {
        public ModelFormatInfo Format { get; } = new(new ModelFormatId("mixed"), "Mixed");

        public IReadOnlyList<string> FileExtensions { get; } = ["FOO", " .Bar ", ".foo", ".", ""];

        public bool CanRead(ModelProbe probe) => false;
    }

    private sealed class DummyReader(ModelFormatId formatId) : IModelFormatReader
    {
        public ModelFormatId FormatId { get; } = formatId;

        public ValueTask<ModelGraph> ReadAsync(Stream stream, ModelReadOptions? options = null, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();
    }
}
