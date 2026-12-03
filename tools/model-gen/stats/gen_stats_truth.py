#!/usr/bin/env python3
"""Deterministic ONNX weight-statistics fixture and NumPy ground-truth generator for Stage S14."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper

PERCENTILES = [0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9]


def float32_to_bfloat16_bytes(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    bf16_u16 = (u32 >> 16).astype(np.uint16)
    roundtrip = (bf16_u16.astype(np.uint32) << 16).view(np.float32)
    return bf16_u16.tobytes(), roundtrip


def compute_truth(name: str, values: np.ndarray, is_float: bool) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    flat = arr.reshape(-1)
    n_total = int(flat.size)
    nan_count = int(np.isnan(flat).sum())
    pos_inf = int(np.isposinf(flat).sum())
    neg_inf = int(np.isneginf(flat).sum())
    finite = flat[np.isfinite(flat)]
    zero_count = int(np.sum(finite == 0.0))
    sparsity = zero_count / n_total if n_total > 0 else 0.0

    has_finite = finite.size > 0
    if has_finite:
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        abs_max = float(max(abs(vmin), abs(vmax)))
        mean = float(np.mean(finite))
        diff = finite - mean
        m2 = float(np.sum(diff ** 2))
        std = float(math.sqrt(m2 / finite.size))
        m4 = float(np.sum(diff ** 4))
        kurt = float((finite.size * m4) / (m2 * m2) - 3.0) if (finite.size >= 4 and m2 > 0) else None
        outlier_ratio = float(np.sum(np.abs(diff) > 6.0 * std) / finite.size) if std > 0 else 0.0
        # Distinct values (-0.0 == 0.0)
        norm_finite = np.where(finite == 0.0, 0.0, finite)
        distinct_count = int(np.unique(norm_finite).size)
        distinct_capped = distinct_count > 4096
        if distinct_capped:
            distinct_count = 4096
            eff_bits = None
        else:
            eff_bits = 0 if distinct_count == 1 else int(math.ceil(math.log2(distinct_count)))

        hist = None
        if vmax > vmin:
            counts, _ = np.histogram(finite, bins=256, range=(vmin, vmax))
            hist = [int(c) for c in counts.tolist()]

        sorted_f = np.sort(finite)
        pcts = {}
        for p in PERCENTILES:
            rank = int(math.floor((finite.size - 1) * (p / 100.0)))
            pcts[str(p)] = float(sorted_f[rank])
    else:
        vmin = vmax = abs_max = mean = std = kurt = outlier_ratio = None
        distinct_count = 0
        distinct_capped = False
        eff_bits = None
        hist = None
        pcts = {}

    per_channel = None
    if arr.ndim >= 2 and arr.shape[0] >= 2:
        c_min = []
        c_max = []
        c_abs = []
        for c in range(arr.shape[0]):
            cf = arr[c].reshape(-1)
            cf = cf[np.isfinite(cf)]
            if cf.size == 0:
                c_min.append(None)
                c_max.append(None)
                c_abs.append(None)
            else:
                lo = float(np.min(cf))
                hi = float(np.max(cf))
                c_min.append(lo)
                c_max.append(hi)
                c_abs.append(float(max(abs(lo), abs(hi))))
        per_channel = {"axis": 0, "channelCount": int(arr.shape[0]), "min": c_min, "max": c_max, "absMax": c_abs}

    flags = []
    if n_total > 0 and zero_count == n_total:
        flags.append("AllZero")
    if nan_count > 0:
        flags.append("HasNaN")
    if pos_inf + neg_inf > 0:
        flags.append("HasInfinity")
    if n_total > 0 and sparsity >= 0.5:
        flags.append("HighSparsity")
    if kurt is not None and kurt > 10.0:
        flags.append("HeavyTailed")
    if has_finite and finite.size > 1 and vmin == vmax:
        flags.append("ConstantValue")
    if is_float and not distinct_capped and 2 <= distinct_count <= 256 and n_total > 256:
        flags.append("QuantizedLooking")

    return {
        "name": name,
        "elementCount": n_total,
        "min": vmin,
        "max": vmax,
        "mean": mean,
        "stdDev": std,
        "absMax": abs_max,
        "zeroCount": zero_count,
        "nanCount": nan_count,
        "positiveInfinityCount": pos_inf,
        "negativeInfinityCount": neg_inf,
        "sparsity": sparsity,
        "excessKurtosis": kurt,
        "outlierRatio": outlier_ratio,
        "distinctValueCount": distinct_count,
        "distinctValueCountIsCapped": distinct_capped,
        "effectiveBitWidth": eff_bits,
        "histogram": hist,
        "percentiles": pcts,
        "perChannel": per_channel,
        "flags": flags,
    }


def make_raw(name: str, data: bytes, dims: list[int], dtype: int) -> TensorProto:
    return helper.make_tensor(name=name, data_type=dtype, dims=dims, vals=data, raw=True)


def generate(output_dir: Path) -> None:
    rng = np.random.default_rng(seed=20261203)

    w_normal = rng.standard_normal((8, 16), dtype=np.float32)

    w_heavy = rng.normal(0.0, 0.1, size=(4, 64)).astype(np.float32)
    w_heavy[0, 0] = 50.0
    w_heavy[1, 1] = -50.0
    w_heavy[2, 2] = 45.0
    w_heavy[3, 3] = -45.0

    w_sparse = rng.standard_normal((4, 32), dtype=np.float32)
    mask = np.arange(w_sparse.size).reshape(w_sparse.shape) % 4 != 0
    w_sparse[mask] = 0.0

    w_all_zero = np.zeros((2, 8), dtype=np.float32)
    w_constant = np.full((2, 8), 3.5, dtype=np.float32)

    w_nan_inf = np.array(
        [1.0, -2.0, 3.0, 0.0, np.nan, np.inf, -np.inf, np.nan, 4.0, -1.0, 2.0, 0.5, -0.5, 1.5, -1.5, 0.0],
        dtype=np.float32,
    )

    levels = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    w_quant_look = rng.choice(levels, size=(512,)).astype(np.float32)

    w_int8 = rng.integers(-128, 128, size=(4, 16), dtype=np.int8)
    w_fp16 = rng.normal(0.0, 1.5, size=(4, 16)).astype(np.float16)
    w_bf16_raw_src = rng.normal(0.0, 2.0, size=(4, 16)).astype(np.float32)
    w_bf16_bytes, w_bf16_vals = float32_to_bfloat16_bytes(w_bf16_raw_src)
    w_f64 = rng.normal(1.25, 0.75, size=(2, 16)).astype(np.float64)

    initializers = [
        make_raw("w_normal_f32", w_normal.tobytes(), list(w_normal.shape), TensorProto.FLOAT),
        make_raw("w_heavy_tail_f32", w_heavy.tobytes(), list(w_heavy.shape), TensorProto.FLOAT),
        make_raw("w_sparse_f32", w_sparse.tobytes(), list(w_sparse.shape), TensorProto.FLOAT),
        make_raw("w_all_zero_f32", w_all_zero.tobytes(), list(w_all_zero.shape), TensorProto.FLOAT),
        make_raw("w_constant_f32", w_constant.tobytes(), list(w_constant.shape), TensorProto.FLOAT),
        make_raw("w_nan_inf_f32", w_nan_inf.tobytes(), list(w_nan_inf.shape), TensorProto.FLOAT),
        make_raw("w_quantized_looking_f32", w_quant_look.tobytes(), list(w_quant_look.shape), TensorProto.FLOAT),
        make_raw("w_int8", w_int8.tobytes(), list(w_int8.shape), TensorProto.INT8),
        make_raw("w_fp16", w_fp16.tobytes(), list(w_fp16.shape), TensorProto.FLOAT16),
        make_raw("w_bf16", w_bf16_bytes, list(w_bf16_vals.shape), TensorProto.BFLOAT16),
        make_raw("w_f64", w_f64.tobytes(), list(w_f64.shape), TensorProto.DOUBLE),
    ]

    # Simple graph referencing the initializers so nodes exist for metric-provider tests too.
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    nodes = [
        helper.make_node("Gemm", inputs=["x", "w_normal_f32"], outputs=["h1"], name="gemm_normal", transB=1),
        helper.make_node("Identity", inputs=["h1"], outputs=["y"], name="out_id"),
    ]
    graph = helper.make_graph(nodes, "stats_suite", [x], [y], initializer=initializers)
    model = helper.make_model(graph, producer_name="dot-node-viewer-stats-gen", opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9

    output_dir.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_dir / "stats_suite.onnx"))

    truth = {
        "fixture": "stats_suite.onnx",
        "tensors": [
            compute_truth("w_normal_f32", w_normal, True),
            compute_truth("w_heavy_tail_f32", w_heavy, True),
            compute_truth("w_sparse_f32", w_sparse, True),
            compute_truth("w_all_zero_f32", w_all_zero, True),
            compute_truth("w_constant_f32", w_constant, True),
            compute_truth("w_nan_inf_f32", w_nan_inf, True),
            compute_truth("w_quantized_looking_f32", w_quant_look, True),
            compute_truth("w_int8", w_int8, False),
            compute_truth("w_fp16", w_fp16, True),
            compute_truth("w_bf16", w_bf16_vals, True),
            compute_truth("w_f64", w_f64, True),
        ],
    }
    (output_dir / "stats_suite.truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "tests" / "DotNodeViewer.Analysis.Tests" / "Fixtures",
    )
    args = parser.parse_args()
    generate(args.out)
    print(f"Generated stats_suite.onnx and stats_suite.truth.json in {args.out}")
