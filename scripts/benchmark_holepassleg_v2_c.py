#!/usr/bin/env python3
"""Compare the generated C policy with its ONNX reference on the current host."""

import argparse
import ctypes
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--onnx",
        type=Path,
        default=Path(
            "mujoco_3v3_deployment/src/controllers/template_ros2_controller/"
            "policy/parallel/holepassleg-v2-2500-mjump.onnx"
        ),
    )
    parser.add_argument("--c-dir", type=Path, default=Path("c"))
    parser.add_argument("--compiler", default="gcc")
    parser.add_argument("--iterations", type=int, default=5000)
    args = parser.parse_args()

    c_dir = args.c_dir.resolve(strict=True)
    build_dir = Path(tempfile.gettempdir()) / "holepassleg_v2_c_benchmark"
    build_dir.mkdir(parents=True, exist_ok=True)
    build_source = build_dir / "policy.c"
    build_header = build_dir / "policy.h"
    build_source.write_bytes((c_dir / "policy.c").read_bytes())
    build_header.write_bytes((c_dir / "policy.h").read_bytes())
    library_path = build_dir / "policy_benchmark.dll"
    subprocess.run([
        args.compiler, "-O3", "-shared", "-o", str(library_path),
        str(build_source), "-lm",
    ], check=True)

    library = ctypes.CDLL(str(library_path))
    infer = library.policy_predict
    infer.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    infer.restype = None

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.onnx.resolve(strict=True)), options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    rng = np.random.default_rng(20261210)
    rng.normal(0.0, 0.25, size=(10000, 35))
    rng.normal(0.0, 1.0, size=(9999, 35))
    observations = np.concatenate([
        np.zeros((1, 35), dtype=np.float32),
        rng.normal(0.0, 0.25, size=(2000, 35)).astype(np.float32),
        rng.normal(0.0, 1.0, size=(2000, 35)).astype(np.float32),
    ])
    c_actions = np.empty((len(observations), 6), dtype=np.float32)
    for index, observation in enumerate(observations):
        infer(observation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
              c_actions[index].ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    onnx_actions = np.concatenate([
        session.run(None, {input_name: observation[None, :]})[0]
        for observation in observations
    ], axis=0)
    error = c_actions - onnx_actions

    sample = observations[1].copy()
    output = np.empty(6, dtype=np.float32)
    input_pointer = sample.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    output_pointer = output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    for _ in range(300):
        infer(input_pointer, output_pointer)
        session.run(None, {input_name: sample[None, :]})

    c_times = []
    onnx_times = []
    for _ in range(args.iterations):
        start = time.perf_counter_ns()
        infer(input_pointer, output_pointer)
        c_times.append(time.perf_counter_ns() - start)
        start = time.perf_counter_ns()
        session.run(None, {input_name: sample[None, :]})
        onnx_times.append(time.perf_counter_ns() - start)

    c_median = statistics.median(c_times)
    onnx_median = statistics.median(onnx_times)
    report = {
        "model": str(args.onnx.resolve()),
        "validation_samples": len(observations),
        "max_abs_action_error": float(np.max(np.abs(error))),
        "mean_abs_action_error": float(np.mean(np.abs(error))),
        "rmse_action_error": float(np.sqrt(np.mean(error ** 2))),
        "action_error_p99": float(np.percentile(np.abs(error), 99.0)),
        "host_single_call_median_us": {
            "generated_c_through_ctypes": c_median / 1000.0,
            "onnxruntime_cpu_through_python": onnx_median / 1000.0,
            "difference_percent": (1.0 - c_median / onnx_median) * 100.0,
        },
        "iterations_per_backend": args.iterations,
        "note": "Host CPU timing includes Python/ctypes/ONNX Runtime API overhead. Use STM32 DWT cycles for H7 latency.",
    }
    report_path = c_dir / "host_benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
