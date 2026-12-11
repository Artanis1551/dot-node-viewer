using System.Text.Json;
using DotNodeViewer.Core.Ir;
using DotNodeViewer.Core.Shapes;

namespace DotNodeViewer.Core.Formats.Keras;

/// <summary>
/// Infers Keras layer output shapes from layer configuration (<c>units</c>, <c>kernel_size</c>, <c>padding</c>, ...) and input shapes,
/// because <c>config.json</c> and HDF5 <c>model_config</c> store shapes only for input layers.
/// </summary>
/// <remarks>
/// Rules mirror the documented output-shape behavior of the corresponding Keras 3 layers and are cross-checked against Keras itself
/// by <c>tools/model-gen/tf/gen_keras.py</c>. Layers without a rule report <see cref="Outcome.Unsupported"/> and yield an unknown
/// (<see langword="null"/>) shape instead of a guess.
/// </remarks>
internal static class KerasShapeInference
{
    /// <summary>
    /// Describes why an inferred shape is, or is not, available.
    /// </summary>
    internal enum Outcome
    {
        /// <summary>The shape was inferred (or the layer legitimately produced an unknown dimension list).</summary>
        Inferred,

        /// <summary>No rule exists for this layer class.</summary>
        Unsupported,
    }

    private static readonly HashSet<string> IdentityLayers = new(StringComparer.Ordinal)
    {
        "Activation", "ReLU", "LeakyReLU", "PReLU", "ELU", "Softmax", "ThresholdedReLU",
        "Dropout", "SpatialDropout1D", "SpatialDropout2D", "SpatialDropout3D", "AlphaDropout", "GaussianDropout", "GaussianNoise",
        "BatchNormalization", "LayerNormalization", "GroupNormalization", "UnitNormalization",
        "ActivityRegularization", "Masking", "Rescaling", "Normalization", "Identity",
    };

    private static readonly HashSet<string> RuleLayers = new(StringComparer.Ordinal)
    {
        "Dense", "Conv1D", "Conv2D", "Conv3D", "Conv1DTranspose", "Conv2DTranspose", "Conv3DTranspose",
        "SeparableConv1D", "SeparableConv2D", "DepthwiseConv1D", "DepthwiseConv2D",
        "MaxPooling1D", "MaxPooling2D", "MaxPooling3D", "AveragePooling1D", "AveragePooling2D", "AveragePooling3D",
        "GlobalAveragePooling1D", "GlobalAveragePooling2D", "GlobalAveragePooling3D",
        "GlobalMaxPooling1D", "GlobalMaxPooling2D", "GlobalMaxPooling3D",
        "Flatten", "Reshape", "Permute", "RepeatVector", "Embedding", "LSTM", "GRU", "SimpleRNN", "Bidirectional",
        "Add", "Subtract", "Multiply", "Average", "Maximum", "Minimum", "Concatenate",
        "ZeroPadding1D", "ZeroPadding2D", "UpSampling1D", "UpSampling2D", "TimeDistributed",
    };

    private static readonly string[] RecordedShapeKeys = ["batch_shape", "batch_input_shape"];

    /// <summary>
    /// Determines whether a shape rule exists for <paramref name="layerClass"/>.
    /// </summary>
    /// <param name="layerClass">The Keras layer <c>class_name</c>.</param>
    /// <returns><see langword="true"/> if <see cref="Infer"/> can produce a shape for this layer class.</returns>
    public static bool IsSupported(string layerClass) => IdentityLayers.Contains(layerClass) || RuleLayers.Contains(layerClass);

    /// <summary>
    /// Parses a Keras batch shape array (<c>[null, 8, 8, 1]</c>) into a <see cref="TensorShape"/>, mapping <c>null</c> to a dynamic dimension.
    /// </summary>
    /// <param name="shapeElement">The JSON array.</param>
    /// <returns>The parsed shape, or <see langword="null"/> if <paramref name="shapeElement"/> is not an array of numbers/nulls.</returns>
    public static TensorShape? ParseShape(JsonElement shapeElement)
    {
        if (shapeElement.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        List<TensorDimension> dims = [];
        foreach (JsonElement d in shapeElement.EnumerateArray())
        {
            if (d.ValueKind == JsonValueKind.Null)
            {
                dims.Add(ShapeMath.Unknown);
            }
            else if (d.ValueKind == JsonValueKind.Number && d.TryGetInt64(out long value))
            {
                dims.Add(value < 0 ? ShapeMath.Unknown : ShapeMath.Fixed(value));
            }
            else
            {
                return null;
            }
        }

        return new TensorShape(dims);
    }

    /// <summary>
    /// Reads the input shapes a layer records for itself, used when upstream tensor shapes are unknown.
    /// </summary>
    /// <param name="layer">The layer entry; Keras 3 stores <c>build_config</c> here, next to <c>config</c>.</param>
    /// <param name="config">The layer <c>config</c> object (legacy Keras stores <c>batch_input_shape</c> here).</param>
    /// <returns>One entry per layer input; empty when nothing is recorded.</returns>
    public static IReadOnlyList<TensorShape?> ReadRecordedInputShapes(JsonElement layer, JsonElement config)
    {
        if (config.ValueKind == JsonValueKind.Object)
        {
            foreach (string name in RecordedShapeKeys)
            {
                if (config.TryGetProperty(name, out JsonElement shape) && ParseShape(shape) is TensorShape parsed)
                {
                    return [parsed];
                }
            }
        }

        foreach (JsonElement holder in (ReadOnlySpan<JsonElement>)[layer, config])
        {
            if (holder.ValueKind == JsonValueKind.Object &&
                holder.TryGetProperty("build_config", out JsonElement build) &&
                build.ValueKind == JsonValueKind.Object &&
                build.TryGetProperty("input_shape", out JsonElement inputShape) &&
                inputShape.ValueKind == JsonValueKind.Array)
            {
                bool nested = inputShape.GetArrayLength() > 0 && inputShape[0].ValueKind == JsonValueKind.Array;
                return nested
                    ? [.. inputShape.EnumerateArray().Select(ParseShape)]
                    : [ParseShape(inputShape)];
            }
        }

        return [];
    }

    /// <summary>
    /// Infers the output shape of a single-output layer.
    /// </summary>
    /// <param name="layerClass">The Keras layer <c>class_name</c>.</param>
    /// <param name="config">The layer <c>config</c> object.</param>
    /// <param name="inputs">The input shapes in call order; an entry is <see langword="null"/> when that input's shape is unknown.</param>
    /// <param name="outcome">Whether a rule exists for <paramref name="layerClass"/>.</param>
    /// <returns>The output shape, or <see langword="null"/> when it cannot be determined.</returns>
    public static TensorShape? Infer(string layerClass, JsonElement config, IReadOnlyList<TensorShape?> inputs, out Outcome outcome)
    {
        ArgumentNullException.ThrowIfNull(layerClass);
        ArgumentNullException.ThrowIfNull(inputs);

        outcome = Outcome.Inferred;
        if (!IsSupported(layerClass))
        {
            outcome = Outcome.Unsupported;
            return null;
        }

        TensorShape? input = inputs.Count > 0 ? inputs[0] : null;

        if (IdentityLayers.Contains(layerClass))
        {
            return input;
        }

        switch (layerClass)
        {
            case "Dense":
                return GetLong(config, "units") is long units ? ShapeMath.WithDimension(input, -1, ShapeMath.Fixed(units)) : null;

            case "Conv1D" or "Conv2D" or "Conv3D":
                return InferConv(config, input, SpatialRank(layerClass), transposed: false, depthwise: false);

            case "Conv1DTranspose" or "Conv2DTranspose" or "Conv3DTranspose":
                return InferConv(config, input, SpatialRank(layerClass), transposed: true, depthwise: false);

            case "SeparableConv1D" or "SeparableConv2D":
                return InferConv(config, input, SpatialRank(layerClass), transposed: false, depthwise: false);

            case "DepthwiseConv1D" or "DepthwiseConv2D":
                return InferConv(config, input, SpatialRank(layerClass), transposed: false, depthwise: true);

            case "MaxPooling1D" or "MaxPooling2D" or "MaxPooling3D" or "AveragePooling1D" or "AveragePooling2D" or "AveragePooling3D":
                return InferPool(config, input, SpatialRank(layerClass));

            case "GlobalAveragePooling1D" or "GlobalAveragePooling2D" or "GlobalAveragePooling3D"
                or "GlobalMaxPooling1D" or "GlobalMaxPooling2D" or "GlobalMaxPooling3D":
                return InferGlobalPool(config, input, SpatialRank(layerClass));

            case "Flatten":
                return InferFlatten(input);

            case "Reshape":
                return InferReshape(config, input);

            case "Permute":
                return InferPermute(config, input);

            case "RepeatVector":
                return GetLong(config, "n") is long n && input is { Rank: 2 }
                    ? new TensorShape([input.Dimensions[0], ShapeMath.Fixed(n), input.Dimensions[1]])
                    : null;

            case "Embedding":
                return GetLong(config, "output_dim") is long outputDim && input is not null
                    ? new TensorShape([.. input.Dimensions, ShapeMath.Fixed(outputDim)])
                    : null;

            case "LSTM" or "GRU" or "SimpleRNN":
                return InferRecurrent(config, input, units: null, mergeFactor: 1);

            case "Bidirectional":
                return InferBidirectional(config, input);

            case "Add" or "Multiply" or "Average" or "Maximum" or "Minimum":
                return InferElementwise(inputs, requireTwo: false);

            case "Subtract":
                return InferElementwise(inputs, requireTwo: true);

            case "Concatenate":
                return ShapeMath.Concatenate(inputs, GetInt(config, "axis") ?? -1);

            case "ZeroPadding1D" or "ZeroPadding2D":
                return InferZeroPadding(config, input, SpatialRank(layerClass));

            case "UpSampling1D" or "UpSampling2D":
                return InferUpSampling(config, input, SpatialRank(layerClass));

            case "TimeDistributed":
                return InferTimeDistributed(config, input, out outcome);

            default:
                return null;
        }
    }

    private static int SpatialRank(string layerClass) => layerClass.First(char.IsDigit) - '0';

    private static TensorShape? InferConv(JsonElement config, TensorShape? input, int spatial, bool transposed, bool depthwise)
    {
        if (input is null || input.Rank != spatial + 2)
        {
            return null;
        }

        bool channelsFirst = IsChannelsFirst(config);
        int channelAxis = channelsFirst ? 1 : input.Rank - 1;
        int firstSpatial = channelsFirst ? 2 : 1;

        long[]? kernel = GetLongList(config, "kernel_size", spatial);
        long[] strides = GetLongList(config, "strides", spatial) ?? Repeat(1, spatial);
        long[] dilation = GetLongList(config, "dilation_rate", spatial) ?? Repeat(1, spatial);
        long? outputPadding = null;
        if (transposed && GetLongList(config, "output_padding", spatial) is long[] op && op.Length > 0)
        {
            outputPadding = op[0];
        }

        if (kernel is null)
        {
            return null;
        }

        SpatialPadding padding = ReadPadding(config);
        TensorDimension channels;
        if (depthwise)
        {
            long multiplier = GetLong(config, "depth_multiplier") ?? 1;
            channels = ShapeMath.Multiply(input.Dimensions[channelAxis], ShapeMath.Fixed(multiplier));
        }
        else
        {
            if (GetLong(config, "filters") is not long filters)
            {
                return null;
            }

            channels = ShapeMath.Fixed(filters);
        }

        TensorDimension[] dims = [.. input.Dimensions];
        for (int i = 0; i < spatial; i++)
        {
            int axis = firstSpatial + i;
            dims[axis] = transposed
                ? ShapeMath.TransposedConvOutputLength(dims[axis], kernel[i], strides[i], dilation[i], padding, outputPadding)
                : ShapeMath.ConvOutputLength(dims[axis], kernel[i], strides[i], dilation[i], padding);
        }

        dims[channelAxis] = channels;
        return new TensorShape(dims);
    }

    private static TensorShape? InferPool(JsonElement config, TensorShape? input, int spatial)
    {
        if (input is null || input.Rank != spatial + 2 || GetLongList(config, "pool_size", spatial) is not long[] window)
        {
            return null;
        }

        long[] strides = GetLongList(config, "strides", spatial) ?? window;
        int firstSpatial = IsChannelsFirst(config) ? 2 : 1;
        SpatialPadding padding = ReadPadding(config);

        TensorDimension[] dims = [.. input.Dimensions];
        for (int i = 0; i < spatial; i++)
        {
            dims[firstSpatial + i] = ShapeMath.PoolOutputLength(dims[firstSpatial + i], window[i], strides[i], padding);
        }

        return new TensorShape(dims);
    }

    private static TensorShape? InferGlobalPool(JsonElement config, TensorShape? input, int spatial)
    {
        if (input is null || input.Rank != spatial + 2)
        {
            return null;
        }

        bool keepDims = GetBool(config, "keepdims") ?? false;
        bool channelsFirst = IsChannelsFirst(config);
        TensorDimension channels = input.Dimensions[channelsFirst ? 1 : input.Rank - 1];

        List<TensorDimension> dims = [input.Dimensions[0]];
        if (channelsFirst)
        {
            dims.Add(channels);
        }

        if (keepDims)
        {
            for (int i = 0; i < spatial; i++)
            {
                dims.Add(ShapeMath.Fixed(1));
            }
        }

        if (!channelsFirst)
        {
            dims.Add(channels);
        }

        return new TensorShape(dims);
    }

    private static TensorShape? InferFlatten(TensorShape? input)
    {
        if (input is null || input.Rank == 0)
        {
            return null;
        }

        return new TensorShape([input.Dimensions[0], input.Rank == 1 ? ShapeMath.Fixed(1) : ShapeMath.Product(input, 1)]);
    }

    private static TensorShape? InferReshape(JsonElement config, TensorShape? input)
    {
        if (input is null || input.Rank == 0 || !config.TryGetProperty("target_shape", out JsonElement target) ||
            target.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        List<long> targetDims = [];
        foreach (JsonElement d in target.EnumerateArray())
        {
            if (d.ValueKind != JsonValueKind.Number || !d.TryGetInt64(out long value))
            {
                return null;
            }

            targetDims.Add(value);
        }

        TensorShape sample = new([.. input.Dimensions.Skip(1)]);
        TensorShape reshaped = ShapeMath.Reshape(sample, targetDims);
        return new TensorShape([input.Dimensions[0], .. reshaped.Dimensions]);
    }

    private static TensorShape? InferPermute(JsonElement config, TensorShape? input)
    {
        if (input is null || input.Rank < 2 || !config.TryGetProperty("dims", out JsonElement dimsElement) ||
            dimsElement.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        List<TensorDimension> result = [input.Dimensions[0]];
        foreach (JsonElement d in dimsElement.EnumerateArray())
        {
            if (!d.TryGetInt32(out int axis) || axis < 1 || axis >= input.Rank)
            {
                return null;
            }

            result.Add(input.Dimensions[axis]);
        }

        return result.Count == input.Rank ? new TensorShape(result) : null;
    }

    private static TensorShape? InferRecurrent(JsonElement config, TensorShape? input, long? units, int mergeFactor)
    {
        long? resolvedUnits = units ?? GetLong(config, "units");
        if (input is null || input.Rank != 3 || resolvedUnits is not long u || GetBool(config, "return_state") == true)
        {
            return null;
        }

        TensorDimension features = ShapeMath.Fixed(u * mergeFactor);
        return GetBool(config, "return_sequences") == true
            ? new TensorShape([input.Dimensions[0], input.Dimensions[1], features])
            : new TensorShape([input.Dimensions[0], features]);
    }

    private static TensorShape? InferBidirectional(JsonElement config, TensorShape? input)
    {
        if (!config.TryGetProperty("layer", out JsonElement inner) || inner.ValueKind != JsonValueKind.Object ||
            !inner.TryGetProperty("config", out JsonElement innerConfig))
        {
            return null;
        }

        string mode = config.TryGetProperty("merge_mode", out JsonElement m) && m.ValueKind == JsonValueKind.String
            ? m.GetString() ?? "concat"
            : m.ValueKind == JsonValueKind.Null ? string.Empty : "concat";

        return mode switch
        {
            "concat" => InferRecurrent(innerConfig, input, units: null, mergeFactor: 2),
            "sum" or "mul" or "ave" => InferRecurrent(innerConfig, input, units: null, mergeFactor: 1),
            _ => null,
        };
    }

    private static TensorShape? InferElementwise(IReadOnlyList<TensorShape?> inputs, bool requireTwo)
    {
        if (inputs.Count < 2 || (requireTwo && inputs.Count != 2))
        {
            return null;
        }

        TensorShape? result = inputs[0];
        for (int i = 1; i < inputs.Count; i++)
        {
            result = ShapeMath.Broadcast(result, inputs[i]);
        }

        return result;
    }

    private static TensorShape? InferZeroPadding(JsonElement config, TensorShape? input, int spatial)
    {
        if (input is null || input.Rank != spatial + 2 ||
            !config.TryGetProperty("padding", out JsonElement paddingElement) ||
            ReadPaddingPairs(paddingElement, spatial) is not long[] pairs)
        {
            return null;
        }

        int firstSpatial = IsChannelsFirst(config) ? 2 : 1;
        TensorDimension[] dims = [.. input.Dimensions];
        for (int i = 0; i < spatial; i++)
        {
            dims[firstSpatial + i] = ShapeMath.Add(dims[firstSpatial + i], ShapeMath.Fixed(pairs[2 * i] + pairs[(2 * i) + 1]));
        }

        return new TensorShape(dims);
    }

    private static TensorShape? InferUpSampling(JsonElement config, TensorShape? input, int spatial)
    {
        if (input is null || input.Rank != spatial + 2 || GetLongList(config, "size", spatial) is not long[] size)
        {
            return null;
        }

        int firstSpatial = IsChannelsFirst(config) ? 2 : 1;
        TensorDimension[] dims = [.. input.Dimensions];
        for (int i = 0; i < spatial; i++)
        {
            dims[firstSpatial + i] = ShapeMath.Multiply(dims[firstSpatial + i], ShapeMath.Fixed(size[i]));
        }

        return new TensorShape(dims);
    }

    private static TensorShape? InferTimeDistributed(JsonElement config, TensorShape? input, out Outcome outcome)
    {
        outcome = Outcome.Inferred;
        if (!config.TryGetProperty("layer", out JsonElement inner) || inner.ValueKind != JsonValueKind.Object ||
            !inner.TryGetProperty("class_name", out JsonElement cls) || cls.GetString() is not string innerClass)
        {
            return null;
        }

        JsonElement innerConfig = inner.TryGetProperty("config", out JsonElement c) ? c : inner;
        outcome = IsSupported(innerClass) ? Outcome.Inferred : Outcome.Unsupported;
        if (input is null || input.Rank < 3 || outcome == Outcome.Unsupported)
        {
            return null;
        }

        TensorShape perStep = new([input.Dimensions[0], .. input.Dimensions.Skip(2)]);
        TensorShape? stepOutput = Infer(innerClass, innerConfig, [perStep], out outcome);
        return stepOutput is null || stepOutput.Rank == 0
            ? null
            : new TensorShape([stepOutput.Dimensions[0], input.Dimensions[1], .. stepOutput.Dimensions.Skip(1)]);
    }


    private static bool IsChannelsFirst(JsonElement config) =>
        config.ValueKind == JsonValueKind.Object &&
        config.TryGetProperty("data_format", out JsonElement f) &&
        f.ValueKind == JsonValueKind.String &&
        string.Equals(f.GetString(), "channels_first", StringComparison.Ordinal);

    private static SpatialPadding ReadPadding(JsonElement config)
    {
        string? value = config.TryGetProperty("padding", out JsonElement p) && p.ValueKind == JsonValueKind.String ? p.GetString() : null;
        return value is "same" or "causal" ? SpatialPadding.Same : SpatialPadding.Valid;
    }

    private static long[] Repeat(long value, int count) => [.. Enumerable.Repeat(value, count)];

    private static long? GetLong(JsonElement config, string name) =>
        config.ValueKind == JsonValueKind.Object &&
        config.TryGetProperty(name, out JsonElement e) &&
        e.ValueKind == JsonValueKind.Number &&
        e.TryGetInt64(out long v)
            ? v
            : null;

    private static int? GetInt(JsonElement config, string name) => GetLong(config, name) is long v && v is >= int.MinValue and <= int.MaxValue ? (int)v : null;

    private static bool? GetBool(JsonElement config, string name) =>
        config.ValueKind == JsonValueKind.Object &&
        config.TryGetProperty(name, out JsonElement e) &&
        e.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? e.GetBoolean()
            : null;

    private static long[]? GetLongList(JsonElement config, string name, int count)
    {
        if (config.ValueKind != JsonValueKind.Object || !config.TryGetProperty(name, out JsonElement e))
        {
            return null;
        }

        return ReadIntOrList(e, count);
    }

    private static long[]? ReadIntOrList(JsonElement e, int count)
    {
        if (e.ValueKind == JsonValueKind.Number && e.TryGetInt64(out long single))
        {
            return Repeat(single, count);
        }

        if (e.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        List<long> values = [];
        foreach (JsonElement item in e.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Number || !item.TryGetInt64(out long v))
            {
                return null;
            }

            values.Add(v);
        }

        return values.Count == count ? [.. values] : values.Count == 1 ? Repeat(values[0], count) : null;
    }

    // Returns [before0, after0, before1, after1, ...] for an int, a per-axis list, or per-axis (before, after) pairs.
    private static long[]? ReadPaddingPairs(JsonElement e, int spatial)
    {
        if (e.ValueKind == JsonValueKind.Number && e.TryGetInt64(out long single))
        {
            return [.. Enumerable.Repeat(single, spatial * 2)];
        }

        if (e.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        List<JsonElement> items = [.. e.EnumerateArray()];
        if (spatial == 1 && items.Count == 2 && items.All(i => i.ValueKind == JsonValueKind.Number))
        {
            return [items[0].GetInt64(), items[1].GetInt64()];
        }

        if (items.Count != spatial)
        {
            return null;
        }

        List<long> result = [];
        foreach (JsonElement item in items)
        {
            if (item.ValueKind == JsonValueKind.Number && item.TryGetInt64(out long both))
            {
                result.Add(both);
                result.Add(both);
            }
            else if (item.ValueKind == JsonValueKind.Array && item.GetArrayLength() == 2 &&
                     item[0].TryGetInt64(out long before) && item[1].TryGetInt64(out long after))
            {
                result.Add(before);
                result.Add(after);
            }
            else
            {
                return null;
            }
        }

        return [.. result];
    }
}
