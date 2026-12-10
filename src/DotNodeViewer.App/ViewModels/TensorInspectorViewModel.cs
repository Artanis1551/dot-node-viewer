using System.Collections.ObjectModel;
using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using DotNodeViewer.Analysis.Weights;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.App.ViewModels;

/// <summary>
/// Represents a single element value entry in the tensor weight preview table.
/// </summary>
public sealed class TensorValuePreviewItem
{
    /// <summary>
    /// Initializes a new instance of the <see cref="TensorValuePreviewItem"/> class.
    /// </summary>
    /// <param name="index">The zero-based linear element index within the tensor.</param>
    /// <param name="rawValue">The formatted string representation of the raw decoded value.</param>
    /// <param name="dequantizedValue">The optional formatted string representation of the affine dequantized floating-point value.</param>
    public TensorValuePreviewItem(int index, string rawValue, string? dequantizedValue = null)
    {
        Index = index;
        RawValue = rawValue;
        DequantizedValue = dequantizedValue;
    }

    /// <summary>
    /// Gets the zero-based linear element index.
    /// </summary>
    public int Index { get; }

    /// <summary>
    /// Gets the formatted string representation of the raw decoded value.
    /// </summary>
    public string RawValue { get; }

    /// <summary>
    /// Gets the optional formatted string representation of the affine dequantized value, or <see langword="null"/> if not quantized.
    /// </summary>
    public string? DequantizedValue { get; }

    /// <summary>
    /// Gets a value indicating whether this preview item has a dequantized floating-point value.
    /// </summary>
    public bool HasDequantized => DequantizedValue is not null;
}

/// <summary>
/// ViewModel managing on-demand tensor weight inspection via <see cref="TensorValueReader"/> (bounded element previews
/// with per-channel affine dequantization) and <see cref="WeightStatisticsAnalyzer"/> (streaming full-tensor statistics).
/// </summary>
public sealed partial class TensorInspectorViewModel : ObservableObject
{
    private const int MaxPreviewElements = 64;
    private const int DefaultStatisticsSampleBudget = 1_000_000;

    [ObservableProperty]
    private string _tensorName = string.Empty;

    [ObservableProperty]
    private string _dataTypeText = string.Empty;

    [ObservableProperty]
    private string _shapeText = string.Empty;

    [ObservableProperty]
    private long _byteLength;

    [ObservableProperty]
    private string _byteLengthFormatted = string.Empty;

    [ObservableProperty]
    private long _streamOffset;

    [ObservableProperty]
    private string _streamOffsetHex = string.Empty;

    [ObservableProperty]
    private string _encodingText = string.Empty;

    [ObservableProperty]
    private bool _hasData;

    [ObservableProperty]
    private bool _isExternal;

    [ObservableProperty]
    private string? _externalPath;

    [ObservableProperty]
    private long? _externalOffset;

    [ObservableProperty]
    private long? _externalLength;

    [ObservableProperty]
    private bool _isLoading;

    [ObservableProperty]
    private string? _errorMessage;

    [ObservableProperty]
    private bool _isEncodedPayload;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasStatusNotice))]
    private string? _statusNotice;

    [ObservableProperty]
    private int _sampledElementCount;

    [ObservableProperty]
    private long? _totalElementCount;

    [ObservableProperty]
    private long _totalAnalyzedElementCount;

    [ObservableProperty]
    private bool _isExactStatistics;

    [ObservableProperty]
    private bool _isPreviewTruncated;

    [ObservableProperty]
    private string _previewHeaderText = "Preview Values";

    [ObservableProperty]
    private string _statisticsHeaderText = "Weight Statistics";

    [ObservableProperty]
    private double? _minValue;

    [ObservableProperty]
    private double? _maxValue;

    [ObservableProperty]
    private double? _meanValue;

    [ObservableProperty]
    private double? _stdDevValue;

    [ObservableProperty]
    private double? _absMaxValue;

    [ObservableProperty]
    private double? _zeroPercentage;

    [ObservableProperty]
    private int? _effectiveBitWidth;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(NaNInfStatusText))]
    private bool _hasNaN;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(NaNInfStatusText))]
    private bool _hasInfinity;

    /// <summary>
    /// Gets a human-readable summary of whether NaN or Infinity values were detected.
    /// </summary>
    public string NaNInfStatusText => (HasNaN, HasInfinity) switch
    {
        (true, true) => "NaN + Inf",
        (true, false) => "NaN",
        (false, true) => "Inf",
        _ => "None",
    };

    [ObservableProperty]
    private bool _hasStatistics;

    [ObservableProperty]
    private bool _hasDequantization;

    [ObservableProperty]
    private string? _quantizationDescription;

    /// <summary>
    /// Initializes a new instance of the <see cref="TensorInspectorViewModel"/> class.
    /// </summary>
    public TensorInspectorViewModel()
    {
    }

    /// <summary>
    /// Gets the collection of preview elements decoded from the tensor payload.
    /// </summary>
    public ObservableCollection<TensorValuePreviewItem> PreviewValues { get; } = new();

    /// <summary>
    /// Gets the health indicator badges emitted by <see cref="WeightStatisticsAnalyzer"/> for the inspected tensor.
    /// </summary>
    public ObservableCollection<string> HealthFlags { get; } = new();

    /// <summary>
    /// Gets a value indicating whether at least one health flag was raised.
    /// </summary>
    public bool HasHealthFlags => HealthFlags.Count > 0;

    /// <summary>
    /// Gets a value indicating whether a payload notice (encoded, unsupported, or short payload) should be shown.
    /// </summary>
    public bool HasStatusNotice => !string.IsNullOrEmpty(StatusNotice);

    /// <summary>
    /// Loads and decodes tensor preview values and streaming weight statistics on demand.
    /// </summary>
    /// <param name="tensor">The target <see cref="TensorEdge"/> to inspect.</param>
    /// <param name="stream">The readable and seekable stream containing the model binary payload, or <see langword="null"/> when inspecting external shards.</param>
    /// <param name="readOptions">Optional read configuration including an external shard stream resolver.</param>
    /// <param name="cancellationToken">A token to monitor for cancellation requests.</param>
    /// <returns>A task representing the asynchronous inspection operation.</returns>
    public async Task InspectAsync(
        TensorEdge tensor,
        Stream? stream,
        TensorValueReadOptions? readOptions = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tensor);

        ResetState(tensor);

        if (tensor.Data is null)
        {
            HasData = false;
            IsExternal = false;
            ByteLength = 0;
            ByteLengthFormatted = "0 bytes";
            StreamOffset = 0;
            StreamOffsetHex = "0x00000000";
            EncodingText = "None";
            return;
        }

        HasData = true;
        PopulateSourceMetadata(tensor.Data);

        IsLoading = true;
        try
        {
            TensorValues preview = await TensorValueReader.ReadAsync(
                stream,
                tensor,
                MaxPreviewElements,
                readOptions,
                cancellationToken).ConfigureAwait(true);

            switch (preview.Status)
            {
                case TensorValueReadStatus.NoData:
                    return;

                case TensorValueReadStatus.ExternalDataUnresolved:
                    IsExternal = true;
                    return;

                case TensorValueReadStatus.CompressedWeights:
                case TensorValueReadStatus.BlockQuantized:
                case TensorValueReadStatus.UnsupportedEncoding:
                case TensorValueReadStatus.UnsupportedDataType:
                    IsEncodedPayload = true;
                    StatusNotice = preview.DiagnosticMessage;
                    return;

                case TensorValueReadStatus.NonSeekableStream:
                    ErrorMessage = stream is null && tensor.Data is TensorDataSlice
                        ? "Model stream is not available to read weights."
                        : preview.DiagnosticMessage;
                    return;

                case TensorValueReadStatus.ReadError:
                    ErrorMessage = $"Failed to read tensor slice: {preview.DiagnosticMessage}";
                    return;

                case TensorValueReadStatus.Success:
                    StatusNotice = preview.DiagnosticMessage;
                    PopulatePreview(tensor, preview);
                    await PopulateStatisticsAsync(tensor, stream, readOptions, cancellationToken).ConfigureAwait(true);
                    return;
            }
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            ErrorMessage = $"Failed to read tensor slice: {ex.Message}";
        }
        finally
        {
            IsLoading = false;
        }
    }

    private void ResetState(TensorEdge tensor)
    {
        TensorName = tensor.Name;
        DataTypeText = IrFormatting.FormatDataType(tensor.Descriptor.DataType);
        ShapeText = IrFormatting.FormatShape(tensor.Descriptor.Shape);
        PreviewValues.Clear();
        HealthFlags.Clear();
        OnPropertyChanged(nameof(HasHealthFlags));

        ErrorMessage = null;
        IsEncodedPayload = false;
        StatusNotice = null;
        SampledElementCount = 0;
        TotalElementCount = null;
        TotalAnalyzedElementCount = 0;
        IsExactStatistics = false;
        IsPreviewTruncated = false;
        PreviewHeaderText = "Preview Values";
        StatisticsHeaderText = "Weight Statistics";
        HasStatistics = false;
        HasDequantization = false;
        QuantizationDescription = null;
        ExternalPath = null;
        ExternalOffset = null;
        ExternalLength = null;
        MinValue = null;
        MaxValue = null;
        MeanValue = null;
        StdDevValue = null;
        AbsMaxValue = null;
        ZeroPercentage = null;
        EffectiveBitWidth = null;
        HasNaN = false;
        HasInfinity = false;

        if (tensor.Descriptor.Quantization is AffineQuantization affine)
        {
            HasDequantization = true;
            QuantizationDescription = IrFormatting.FormatQuantization(affine);
        }
        else if (tensor.Descriptor.Quantization is BlockQuantization block)
        {
            DataTypeText = $"{block.Scheme} ({IrFormatting.FormatDataType(tensor.Descriptor.DataType)})";
            QuantizationDescription = IrFormatting.FormatQuantization(block);
        }
    }

    private void PopulateSourceMetadata(TensorDataSource data)
    {
        if (data is ExternalTensorDataReference ext)
        {
            IsExternal = true;
            ExternalPath = ext.RelativePath;
            ExternalOffset = ext.Offset;
            ExternalLength = ext.Length;
            ByteLength = ext.Length ?? 0;
            ByteLengthFormatted = ext.Length.HasValue ? $"{ext.Length.Value:N0} bytes" : "External length unknown";
            StreamOffset = ext.Offset;
            StreamOffsetHex = string.Create(CultureInfo.InvariantCulture, $"0x{ext.Offset:X8}");
            EncodingText = "External File Reference";
            return;
        }

        IsExternal = false;
        if (data is TensorDataSlice slice)
        {
            ByteLength = slice.ByteLength;
            ByteLengthFormatted = $"{slice.ByteLength:N0} bytes";
            StreamOffset = slice.StreamOffset;
            StreamOffsetHex = string.Create(CultureInfo.InvariantCulture, $"0x{slice.StreamOffset:X8}");
            EncodingText = slice.Encoding.ToString();
        }
    }

    private void PopulatePreview(TensorEdge tensor, TensorValues preview)
    {
        TotalElementCount = preview.TotalElementCount;
        IsPreviewTruncated = preview.IsTruncated;
        PreviewHeaderText = preview.IsTruncated && preview.TotalElementCount is long total
            ? string.Create(CultureInfo.InvariantCulture, $"Preview Values (First {preview.Values.Count:N0} of {total:N0})")
            : string.Create(CultureInfo.InvariantCulture, $"Preview Values ({preview.Values.Count:N0} Elements)");

        for (int i = 0; i < preview.Values.Count; i++)
        {
            string rawText = FormatElementValue(preview.DataType, preview.Values[i]);
            string? dequantText = preview.DequantizedValues is not null && i < preview.DequantizedValues.Count
                ? preview.DequantizedValues[i].ToString("G6", CultureInfo.InvariantCulture)
                : null;

            PreviewValues.Add(new TensorValuePreviewItem(i, rawText, dequantText));
        }

        if (preview.Values.Count > 0 && tensor.Descriptor.Quantization is AffineQuantization)
        {
            HasDequantization = true;
        }
    }

    private async Task PopulateStatisticsAsync(
        TensorEdge tensor,
        Stream? modelStream,
        TensorValueReadOptions? readOptions,
        CancellationToken cancellationToken)
    {
        WeightStatisticsOptions options = new()
        {
            Detail = StatisticsDetail.Summary,
            SampleBudgetElements = DefaultStatisticsSampleBudget,
            MaxDegreeOfParallelism = 1,
        };

        TensorStatistics? stats = null;
        if (tensor.Data is TensorDataSlice slice && slice.ByteLength > 0 && modelStream is not null)
        {
            stats = await WeightStatisticsAnalyzer.AnalyzeTensorAsync(
                tensor,
                modelStream,
                options,
                cancellationToken: cancellationToken).ConfigureAwait(true);
        }
        else if (tensor.Data is ExternalTensorDataReference ext && readOptions?.ExternalStreamResolver is not null)
        {
            Stream? externalStream = await readOptions.ExternalStreamResolver(ext.RelativePath, cancellationToken).ConfigureAwait(true);
            if (externalStream is not null)
            {
                await using (externalStream.ConfigureAwait(true))
                {
                    long byteLength = ext.Length ?? Math.Max(0, externalStream.Length - ext.Offset);
                    TensorDataSlice externalSlice = new(ext.Offset, byteLength, ext.DataType, TensorDataEncoding.Raw);
                    TensorEdge sliceEdge = tensor with { Data = externalSlice };
                    stats = await WeightStatisticsAnalyzer.AnalyzeTensorAsync(
                        sliceEdge,
                        externalStream,
                        options,
                        cancellationToken: cancellationToken).ConfigureAwait(true);
                }
            }
        }

        if (stats is null || !stats.IsComputed || stats.SampledCount == 0)
        {
            return;
        }

        SampledElementCount = (int)Math.Min(int.MaxValue, stats.SampledCount);
        TotalAnalyzedElementCount = stats.ElementCount;
        IsExactStatistics = stats.IsExact;
        StatisticsHeaderText = stats.IsExact
            ? "Weight Statistics (Full Tensor)"
            : string.Create(CultureInfo.InvariantCulture, $"Weight Statistics (Sampled {stats.SampledCount:N0} of {stats.ElementCount:N0})");

        if (tensor.Descriptor.Quantization is AffineQuantization)
        {
            StatisticsHeaderText += " · Stored Values (Not Dequantized)";
        }

        MinValue = stats.Min;
        MaxValue = stats.Max;
        MeanValue = stats.Mean;
        StdDevValue = stats.StdDev;
        AbsMaxValue = stats.AbsMax;
        ZeroPercentage = stats.Sparsity * 100.0;
        EffectiveBitWidth = stats.EffectiveBitWidth;
        HasNaN = stats.NaNCount > 0;
        HasInfinity = (stats.PositiveInfinityCount + stats.NegativeInfinityCount) > 0;
        HasStatistics = true;

        foreach (WeightHealthIndicator flag in stats.Flags)
        {
            HealthFlags.Add(FormatHealthFlag(flag));
        }

        OnPropertyChanged(nameof(HasHealthFlags));
    }

    private static string FormatElementValue(DataType dataType, double value) => dataType switch
    {
        DataType.Bool => value != 0.0 ? "true" : "false",
        DataType.Float32 => ((float)value).ToString("G7", CultureInfo.InvariantCulture),
        DataType.Float64 => value.ToString("G9", CultureInfo.InvariantCulture),
        DataType.Float16 or DataType.BFloat16 or DataType.Float8E4M3 or DataType.Float8E5M2 =>
            value.ToString("G5", CultureInfo.InvariantCulture),
        _ => value.ToString(CultureInfo.InvariantCulture),
    };

    private static string FormatHealthFlag(WeightHealthIndicator flag) => flag switch
    {
        WeightHealthIndicator.AllZero => "All Zero",
        WeightHealthIndicator.HasNaN => "Has NaN",
        WeightHealthIndicator.HasInfinity => "Has Infinity",
        WeightHealthIndicator.HighSparsity => "High Sparsity",
        WeightHealthIndicator.HeavyTailed => "Heavy Tailed",
        WeightHealthIndicator.ConstantValue => "Constant",
        WeightHealthIndicator.QuantizedLooking => "Quantized-Looking",
        _ => flag.ToString(),
    };
}
