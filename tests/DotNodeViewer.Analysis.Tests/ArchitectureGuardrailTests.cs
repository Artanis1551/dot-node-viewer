using System.Reflection;
using DotNodeViewer.Analysis.Weights;

namespace DotNodeViewer.Analysis.Tests;

/// <summary>
/// Enforces ADR 0010 architectural guardrails on <c>DotNodeViewer.Analysis</c>.
/// </summary>
public sealed class ArchitectureGuardrailTests
{
    [Test]
    public async Task AnalysisAssembly_ReferencesOnlyCore_NoUiOrLayoutDependencies()
    {
        Assembly assembly = typeof(WeightStatisticsAnalyzer).Assembly;
        string[] referencedNames = assembly.GetReferencedAssemblies()
            .Select(a => a.Name ?? string.Empty)
            .ToArray();

        string[] dotNodeRefs = referencedNames
            .Where(n => n.StartsWith("DotNodeViewer.", StringComparison.OrdinalIgnoreCase))
            .ToArray();

        await Assert.That(dotNodeRefs.Length).IsEqualTo(1);
        await Assert.That(dotNodeRefs[0]).IsEqualTo("DotNodeViewer.Core");

        bool hasForbiddenUi = referencedNames.Any(n =>
            n.StartsWith("Avalonia", StringComparison.OrdinalIgnoreCase)
            || n.StartsWith("SkiaSharp", StringComparison.OrdinalIgnoreCase));
        await Assert.That(hasForbiddenUi).IsFalse();
    }

    [Test]
    public async Task AnalysisPublicTypes_AreSealedOrInterfaceOrEnum()
    {
        Assembly assembly = typeof(WeightStatisticsAnalyzer).Assembly;
        Type[] nonSealedPublicClasses = assembly.GetExportedTypes()
            .Where(t => t.IsClass && !t.IsSealed && !(t.IsAbstract && t.IsSealed))
            .ToArray();

        await Assert.That(nonSealedPublicClasses.Length).IsEqualTo(0);
    }
}
