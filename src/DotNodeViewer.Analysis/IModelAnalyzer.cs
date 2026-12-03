using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Analysis;

/// <summary>
/// An analyzer that inspects a <see cref="ModelGraph"/> and, where needed, the model binary, producing an immutable result.
/// </summary>
/// <typeparam name="TOptions">The analyzer-specific options type.</typeparam>
/// <typeparam name="TResult">The immutable result type.</typeparam>
public interface IModelAnalyzer<in TOptions, TResult>
{
    /// <summary>
    /// Analyzes the model.
    /// </summary>
    /// <param name="graph">The parsed model graph.</param>
    /// <param name="source">The model binary source used to stream weight payloads.</param>
    /// <param name="options">The analyzer options.</param>
    /// <param name="progress">An optional progress sink; may be <see langword="null"/>.</param>
    /// <param name="cancellationToken">A token that cancels the analysis.</param>
    /// <returns>The analysis result.</returns>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was canceled.</exception>
    ValueTask<TResult> AnalyzeAsync(
        ModelGraph graph,
        ModelSource source,
        TOptions options,
        IProgress<AnalysisProgress>? progress = null,
        CancellationToken cancellationToken = default);
}
