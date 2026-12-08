using Avalonia.Platform.Storage;
using DotNodeViewer.Core.Abstractions;

namespace DotNodeViewer.App.Views;

/// <summary>
/// Builds Avalonia file-picker filters dynamically from <see cref="ModelFormatRegistry"/>.
/// </summary>
internal static class ModelFilePickerHelper
{
    /// <summary>
    /// Creates <see cref="FilePickerFileType"/> filters for all formats registered in <paramref name="registry"/>.
    /// </summary>
    /// <param name="registry">The format registry to query.</param>
    /// <param name="includePerFormatFilters">Whether to include individual per-format filter entries.</param>
    /// <returns>The ordered list of file-picker filters ending with <see cref="FilePickerFileTypes.All"/>.</returns>
    public static IReadOnlyList<FilePickerFileType> BuildFileTypeFilters(
        ModelFormatRegistry registry,
        bool includePerFormatFilters = true)
    {
        ArgumentNullException.ThrowIfNull(registry);

        List<FilePickerFileType> filters = [];
        IReadOnlyList<string> allExtensions = registry.SupportedExtensions;
        if (allExtensions.Count > 0)
        {
            string[] allPatterns = ToGlobPatterns(allExtensions);
            filters.Add(new FilePickerFileType($"All Supported Models ({string.Join(", ", allPatterns)})")
            {
                Patterns = allPatterns
            });
        }

        if (includePerFormatFilters)
        {
            foreach (RegisteredFormatDescriptor descriptor in registry.RegisteredFormatDescriptors)
            {
                if (descriptor.FileExtensions.Count == 0)
                {
                    continue;
                }

                string[] patterns = ToGlobPatterns(descriptor.FileExtensions);
                string baseName = StripExtensionSuffix(descriptor.Format.DisplayName);
                filters.Add(new FilePickerFileType($"{baseName} Models ({string.Join(", ", patterns)})")
                {
                    Patterns = patterns
                });
            }
        }

        filters.Add(FilePickerFileTypes.All);
        return filters;
    }

    /// <summary>
    /// Formats a registered format descriptor into a concise UI badge label (e.g. <c>"ONNX (.onnx)"</c>).
    /// </summary>
    /// <param name="descriptor">The registered format descriptor.</param>
    /// <returns>A formatted display string combining format name and extensions.</returns>
    public static string FormatPillLabel(RegisteredFormatDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);

        string baseName = StripExtensionSuffix(descriptor.Format.DisplayName);
        if (descriptor.FileExtensions.Count == 0)
        {
            return baseName;
        }

        return $"{baseName} ({string.Join(", ", descriptor.FileExtensions)})";
    }

    private static string[] ToGlobPatterns(IReadOnlyList<string> extensions)
    {
        string[] patterns = new string[extensions.Count];
        for (int i = 0; i < extensions.Count; i++)
        {
            patterns[i] = $"*{extensions[i]}";
        }

        return patterns;
    }

    private static string StripExtensionSuffix(string displayName)
    {
        int parenIndex = displayName.IndexOf(" (", StringComparison.Ordinal);
        return parenIndex > 0 ? displayName[..parenIndex] : displayName;
    }
}
