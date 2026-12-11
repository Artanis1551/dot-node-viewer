#!/usr/bin/env python3
"""
Generates independent ground truth for Keras activation shape inference.

Keras stores shapes only for input layers, so DotNodeViewer.Core infers every other layer's output shape. This script asks
Keras itself (layer.output.shape) for the real shapes and records them as `primarySubgraph.layerOutputShapes`
(`"?"` for a dynamic dimension) so the C# inference can be verified against it.

It does two things:
  1. Adds `layerOutputShapes` to the truth files of the committed Keras fixtures (the model binaries are NOT regenerated).
  2. Builds two small zoo models that exercise the supported layer rules, plus an unsupported layer, and writes
     <name>.keras and <name>.truth.json.

Usage (from the repository root, inside tools/model-gen/tf/.venv):
    python tools/model-gen/tf/gen_keras_shapes.py [output_dir]
"""

import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
from keras import layers

DEFAULT_OUTPUT = os.path.join("tests", "DotNodeViewer.Core.Tests", "Fixtures", "keras")


def dim(value):
    return "?" if value is None else int(value)


def layer_output_shapes(model):
    shapes = {}
    for layer in model.layers:
        out = layer.output
        if isinstance(out, (list, tuple)):
            continue  # multi-output layers are out of scope
        shapes[layer.name] = [dim(d) for d in out.shape]
    return shapes


def update_existing_truth(output_dir):
    for name, file_name in (
        ("tiny_sequential", "tiny_sequential.keras"),
        ("tiny_functional_residual", "tiny_functional_residual.keras"),
        ("tiny_cnn_legacy", "tiny_cnn_legacy.h5"),
    ):
        model = keras.saving.load_model(os.path.join(output_dir, file_name), compile=False)
        truth_path = os.path.join(output_dir, f"{name}.truth.json")
        with open(truth_path, "r", newline="") as f:
            truth = json.load(f)
        truth["primarySubgraph"]["layerOutputShapes"] = layer_output_shapes(model)
        with open(truth_path, "w", newline="\n") as f:
            json.dump(truth, f, indent=2)
        print(f"Updated {truth_path}")


def write_zoo(model, output_dir, model_id, unsupported_layer_classes):
    keras_path = os.path.join(output_dir, f"{model_id}.keras")
    model.save(keras_path)
    truth = {
        "modelId": f"keras-{model_id}",
        "format": "Keras",
        "modelType": "Functional",
        "primarySubgraph": {
            "name": "main",
            "nodeCount": len(model.layers) - 1,  # InputLayer is a graph input, not a node
            "layerOutputShapes": layer_output_shapes(model),
        },
        "unsupportedShapeLayerClasses": unsupported_layer_classes,
    }
    truth_path = os.path.join(output_dir, f"{model_id}.truth.json")
    with open(truth_path, "w", newline="\n") as f:
        json.dump(truth, f, indent=2)
    print(f"Generated {keras_path} ({os.path.getsize(keras_path)} bytes) and {truth_path}")


def build_cnn_zoo():
    inp = layers.Input(shape=(32, 32, 3), name="image")
    x = layers.Conv2D(8, 3, padding="same", name="conv_same")(inp)
    x = layers.Conv2D(8, 3, strides=2, padding="valid", name="conv_stride2_valid")(x)
    x = layers.DepthwiseConv2D(3, depth_multiplier=2, padding="same", name="depthwise")(x)
    x = layers.SeparableConv2D(6, 3, padding="valid", name="separable")(x)
    x = layers.Conv2D(4, 3, dilation_rate=2, padding="valid", name="conv_dilated")(x)
    x = layers.BatchNormalization(name="bn")(x)
    x = layers.ReLU(name="relu")(x)
    x = layers.MaxPooling2D(2, name="maxpool")(x)
    x = layers.AveragePooling2D(3, strides=2, padding="same", name="avgpool_same")(x)
    x = layers.ZeroPadding2D(((1, 2), (3, 0)), name="zeropad")(x)
    x = layers.UpSampling2D(2, name="upsample")(x)
    up_a = layers.Conv2DTranspose(5, 3, strides=2, padding="same", name="deconv_same")(x)
    up_b = layers.Conv2DTranspose(5, 3, strides=2, padding="valid", name="deconv_valid")(x)
    up_b = layers.Conv2D(5, 3, padding="same", name="conv_after_deconv_valid")(up_b)
    up_b = layers.Resizing(up_a.shape[1], up_a.shape[2], name="resize_to_match")(up_b)
    cat = layers.Concatenate(axis=-1, name="concat")([up_a, up_b])
    added = layers.Add(name="add")([up_a, up_b])
    gap = layers.GlobalAveragePooling2D(keepdims=True, name="gap_keepdims")(cat)
    gap = layers.Reshape((10,), name="reshape")(gap)
    flat = layers.Flatten(name="flatten")(added)
    flat = layers.Dense(10, name="dense_flat")(flat)
    merged = layers.Multiply(name="multiply")([gap, flat])
    out = layers.Dense(3, activation="softmax", name="head")(layers.Dropout(0.1, name="dropout")(merged))
    return keras.Model(inp, out, name="shape_zoo_cnn")


def build_dynamic_zoo():
    inp = layers.Input(shape=(None, None, 3), name="image")
    x = layers.Conv2D(4, 3, padding="same", name="conv_same")(inp)
    x = layers.Conv2D(4, 3, padding="valid", name="conv_valid")(x)
    x = layers.MaxPooling2D(2, name="maxpool")(x)
    g = layers.GlobalAveragePooling2D(name="gap")(x)
    out = layers.Dense(2, name="head")(g)
    return keras.Model(inp, out, name="shape_zoo_dynamic")


def build_sequence_zoo():
    inp = layers.Input(shape=(40,), dtype="int32", name="tokens")
    x = layers.Embedding(100, 16, name="embed")(inp)
    x = layers.Conv1D(8, 3, padding="causal", name="conv1d_causal")(x)
    x = layers.Conv1D(8, 3, strides=2, padding="valid", name="conv1d_valid")(x)
    x = layers.MaxPooling1D(2, name="maxpool1d")(x)
    x = layers.LSTM(10, return_sequences=True, name="lstm_seq")(x)
    x = layers.Bidirectional(layers.GRU(6, return_sequences=True), name="bigru_seq")(x)
    x = layers.TimeDistributed(layers.Dense(4), name="td_dense")(x)
    x = layers.Dense(5, name="dense_rank3")(x)
    x = layers.Cropping1D(1, name="crop1d")(x)  # intentionally has no inference rule
    x = layers.Dense(7, name="dense_after_crop")(x)
    x = layers.Permute((2, 1), name="permute")(x)
    x = layers.SimpleRNN(9, name="rnn_last")(x)
    x = layers.RepeatVector(3, name="repeat")(x)
    x = layers.Flatten(name="flatten")(x)
    out = layers.Dense(2, name="head")(x)
    return keras.Model(inp, out, name="shape_zoo_sequence")


def main():
    output_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUTPUT
    os.makedirs(output_dir, exist_ok=True)
    keras.utils.set_random_seed(0)

    update_existing_truth(output_dir)
    write_zoo(build_cnn_zoo(), output_dir, "shape_zoo_cnn", ["Resizing"])
    write_zoo(build_dynamic_zoo(), output_dir, "shape_zoo_dynamic", [])
    write_zoo(build_sequence_zoo(), output_dir, "shape_zoo_sequence", ["Cropping1D"])


if __name__ == "__main__":
    main()
