namespace DotNodeViewer.Analysis;

/// <summary>
/// Describes how to (re)open the model binary so analyzers can seek to tensor payloads on demand.
/// </summary>
/// <remarks>
/// Each call to <see cref="OpenRead"/> must return a new, independent, readable and seekable stream so analyzers can
/// process tensors concurrently. The caller of <see cref="OpenRead"/> owns and disposes the returned stream.
/// </remarks>
public sealed class ModelSource
{
    private readonly Func<Stream> _openRead;

    private ModelSource(string name, Func<Stream> openRead)
    {
        Name = name;
        _openRead = openRead;
    }

    /// <summary>
    /// Gets the display name of the model (typically the file name).
    /// </summary>
    public string Name { get; }

    /// <summary>
    /// Creates a <see cref="ModelSource"/> that opens the file at <paramref name="path"/> for shared reading.
    /// </summary>
    /// <param name="path">The model file path.</param>
    /// <returns>A new <see cref="ModelSource"/>.</returns>
    /// <exception cref="ArgumentException"><paramref name="path"/> is <see langword="null"/> or empty.</exception>
    public static ModelSource FromFile(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        return new ModelSource(
            Path.GetFileName(path),
            () => new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1, FileOptions.SequentialScan));
    }

    /// <summary>
    /// Creates a <see cref="ModelSource"/> from a factory that returns a fresh seekable stream per call.
    /// </summary>
    /// <param name="name">The display name of the model.</param>
    /// <param name="streamFactory">A factory returning a new readable, seekable stream on each invocation.</param>
    /// <returns>A new <see cref="ModelSource"/>.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="name"/> or <paramref name="streamFactory"/> is <see langword="null"/>.</exception>
    public static ModelSource FromStreamFactory(string name, Func<Stream> streamFactory)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(streamFactory);
        return new ModelSource(name, streamFactory);
    }

    /// <summary>
    /// Opens a new independent read stream over the model binary.
    /// </summary>
    /// <returns>A readable, seekable stream that the caller must dispose.</returns>
    public Stream OpenRead() => _openRead();
}
