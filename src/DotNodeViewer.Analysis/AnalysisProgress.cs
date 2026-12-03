namespace DotNodeViewer.Analysis;

/// <summary>
/// Reports the progress of a long-running analysis.
/// </summary>
/// <param name="Stage">A short name of the current stage (for example, <c>weights</c>).</param>
/// <param name="ItemsDone">The amount of work completed so far (bytes for weight analysis). Monotonically non-decreasing.</param>
/// <param name="ItemsTotal">The total amount of planned work, in the same unit as <paramref name="ItemsDone"/>.</param>
public sealed record AnalysisProgress(string Stage, long ItemsDone, long ItemsTotal)
{
    /// <summary>
    /// Gets the completed fraction in the range 0 to 1, or 1 when there is no work to do.
    /// </summary>
    public double Fraction => ItemsTotal <= 0 ? 1.0 : Math.Clamp((double)ItemsDone / ItemsTotal, 0.0, 1.0);
}
