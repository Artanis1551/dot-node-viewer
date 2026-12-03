namespace DotNodeViewer.Analysis;

/// <summary>
/// Describes the severity of an <see cref="AnalysisDiagnostic"/>.
/// </summary>
public enum AnalysisSeverity
{
    /// <summary>Informational note; the result is complete and exact.</summary>
    Info,

    /// <summary>The result is usable but incomplete or approximate (for example, sampled or truncated).</summary>
    Warning,

    /// <summary>The requested analysis could not be produced for the affected item.</summary>
    Error,
}

/// <summary>
/// Describes a non-fatal condition encountered while analyzing a model, such as an unsupported element type.
/// Analyzers surface unsupported inputs through diagnostics instead of throwing exceptions.
/// </summary>
/// <param name="Severity">The severity of the condition.</param>
/// <param name="Code">A stable, machine-readable diagnostic code (for example, <c>UNSUPPORTED_DTYPE</c>).</param>
/// <param name="Message">A human-readable description.</param>
/// <param name="TensorName">The tensor the diagnostic applies to, or <see langword="null"/> when it applies to the whole model.</param>
public sealed record AnalysisDiagnostic(
    AnalysisSeverity Severity,
    string Code,
    string Message,
    string? TensorName = null);
