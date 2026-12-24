#!/usr/bin/env python3
"""Export the fixed 35->6 Holepass v2 ONNX policy as an int8-weight C module."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


LAYERS = ((35, 256), (256, 128), (128, 64), (64, 6))


def load_layers(model_path: Path):
    graph = onnx.load(str(model_path)).graph
    initializers = {item.name: onnx.numpy_helper.to_array(item) for item in graph.initializer}
    layers = []
    gemms = [node for node in graph.node if node.op_type == "Gemm"]
    for index, (input_size, output_size) in enumerate(LAYERS):
        node = gemms[index]
        weight = initializers[node.input[1]].astype(np.float32)
        bias = initializers[node.input[2]].astype(np.float32)
        attrs = {item.name: onnx.helper.get_attribute_value(item) for item in node.attribute}
        if weight.shape == (input_size, output_size):
            weight = weight.T
        if weight.shape != (output_size, input_size):
            raise ValueError(f"Unexpected Gemm weight shape {weight.shape}")
        layers.append((weight, bias))
    return layers


def quantize_weights(weight):
    scale = np.max(np.abs(weight), axis=1) / 127.0
    scale = np.maximum(scale, np.finfo(np.float32).tiny)
    quantized = np.clip(np.rint(weight / scale[:, None]), -127, 127).astype(np.int8)
    return quantized, scale.astype(np.float32)


def run_float(layers, inputs):
    value = inputs.astype(np.float32)
    for index, (weight, bias) in enumerate(layers):
        value = value @ weight.T + bias
        if index < len(layers) - 1:
            value = np.where(value >= 0, value, np.expm1(value)).astype(np.float32)
    return value


def emit_array(name, values, ctype, width=12):
    flat = np.asarray(values).reshape(-1)
    if ctype == "int8_t":
        items = [str(int(item)) for item in flat]
    elif ctype == "float":
        literals = []
        for item in flat:
            literal = f"{float(item):.9g}"
            if "." not in literal and "e" not in literal:
                literal += ".0"
            literals.append(literal + "f")
        items = literals
    else:
        raise ValueError(ctype)
    chunks = [", ".join(items[index:index + width]) for index in range(0, len(items), width)]
    return f"static const {ctype} {name}[{len(flat)}] = {{\n    " + ",\n    ".join(chunks) + "\n};\n"


def c_source(layers, input_scale, activation_scales):
    sections = []
    for index, (weight, bias) in enumerate(layers):
        qweight, weight_scale = quantize_weights(weight)
        sections.append(emit_array(f"policy_w{index}", qweight, "int8_t"))
        sections.append(emit_array(f"policy_ws{index}", weight_scale, "float"))
        sections.append(emit_array(f"policy_b{index}", bias, "float"))

    for index, scale in enumerate(activation_scales):
        sections.append(f"static const float policy_as{index} = {scale:.9g}f;\n")
    sections.append(f"static const float policy_input_scale = {input_scale:.9g}f;\n")
    sections.append("""
static int16_t quantize_value(float value, float scale)
{
    int32_t quantized = (int32_t)(value / scale + (value >= 0.0f ? 0.5f : -0.5f));
    if (quantized > 32767) quantized = 32767;
    if (quantized < -32767) quantized = -32767;
    return (int16_t)quantized;
}

static void fully_connected(const int16_t *input, int input_size,
                            const int8_t *weights, const float *weight_scales,
                            const float *bias, int output_size,
                            float input_scale, float output_scale,
                            int16_t *output, int apply_elu)
{
    int output_index;
    for (output_index = 0; output_index < output_size; ++output_index)
    {
        int input_index;
        int32_t accumulator = 0;
        float value;
        const int8_t *row = weights + output_index * input_size;
        for (input_index = 0; input_index < input_size; ++input_index)
        {
            accumulator += (int32_t)input[input_index] * (int32_t)row[input_index];
        }
        value = (float)accumulator * input_scale * weight_scales[output_index] + bias[output_index];
        if (apply_elu && value < 0.0f)
        {
            value = expf(value) - 1.0f;
        }
        output[output_index] = quantize_value(value, output_scale);
    }
}

void policy_predict(const float observation[35], float action[6])
{
    int16_t input0[35];
    int16_t hidden0[256];
    int16_t hidden1[128];
    int16_t hidden2[64];
    int i;
    if (observation == 0 || action == 0)
    {
        return;
    }
    for (i = 0; i < 35; ++i)
    {
        input0[i] = quantize_value(observation[i], policy_input_scale);
    }
    fully_connected(input0, 35, policy_w0, policy_ws0, policy_b0, 256,
                    policy_input_scale, policy_as0, hidden0, 1);
    fully_connected(hidden0, 256, policy_w1, policy_ws1, policy_b1, 128,
                    policy_as0, policy_as1, hidden1, 1);
    fully_connected(hidden1, 128, policy_w2, policy_ws2, policy_b2, 64,
                    policy_as1, policy_as2, hidden2, 1);

    for (i = 0; i < 6; ++i)
    {
        int j;
        int32_t accumulator = 0;
        const int8_t *row = policy_w3 + i * 64;
        for (j = 0; j < 64; ++j)
        {
            accumulator += (int32_t)hidden2[j] * (int32_t)row[j];
        }
        action[i] = (float)accumulator * policy_as2 * policy_ws3[i] + policy_b3[i];
    }
}
""")
    return "#include \"policy.h\"\n#include <math.h>\n#include <stdint.h>\n\n" + "\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=Path("checkpoints/holepassleg_v2/model_4000_prog.onnx"))
    parser.add_argument("--output-dir", type=Path, default=Path("c"))
    parser.add_argument("--samples", type=int, default=20000)
    args = parser.parse_args()

    layers = load_layers(args.onnx.resolve(strict=True))
    rng = np.random.default_rng(20261210)
    calibration = np.concatenate([
        np.zeros((1, 35), dtype=np.float32),
        rng.normal(0.0, 0.25, size=(args.samples // 2, 35)).astype(np.float32),
        rng.normal(0.0, 1.0, size=(args.samples - args.samples // 2 - 1, 35)).astype(np.float32),
    ])

    activation_ranges = []
    value = calibration
    for index, (weight, bias) in enumerate(layers[:-1]):
        value = value @ weight.T + bias
        value = np.where(value >= 0, value, np.expm1(value)).astype(np.float32)
        activation_ranges.append(float(np.max(np.abs(value))))
    input_range = float(np.max(np.abs(calibration)))
    activation_scales = [max(value, 1.0) / 32767.0 for value in activation_ranges]
    input_scale = max(input_range, 1.0) / 32767.0

    # The C implementation rounds each hidden layer to its calibrated int16 scale.
    qlayers = [(quantize_weights(weight), bias) for weight, bias in layers]
    value = np.clip(np.rint(calibration / input_scale), -32767, 32767).astype(np.int16)
    for index, ((qweight, weight_scale), bias) in enumerate(qlayers[:-1]):
        accum = value.astype(np.int32) @ qweight.astype(np.int32).T
        value_float = accum.astype(np.float32) * input_scale * weight_scale[None, :] + bias
        value_float = np.where(value_float >= 0, value_float, np.expm1(value_float)).astype(np.float32)
        output_scale = activation_scales[index]
        value = np.clip(np.rint(value_float / output_scale), -32767, 32767).astype(np.int16)
        input_scale = output_scale

    args.output_dir.mkdir(parents=True, exist_ok=True)
    header = """#ifndef HOLEPASSLEG_V2_POLICY_H
#define HOLEPASSLEG_V2_POLICY_H

#ifdef __cplusplus
extern \"C\" {
#endif

/**
 * @brief 执行 Holepass-leg v2 的量化策略推理。
 * @param observation 已按训练环境顺序、裁剪和缩放后的 35 维策略观测。
 * @param action 输出的 6 维策略动作。
 */
void policy_predict(const float observation[35], float action[6]);

#ifdef __cplusplus
}
#endif

#endif
"""
    (args.output_dir / "policy.h").write_text(header, encoding="utf-8")
    # Restore model input scale for the first layer after the calibration loop.
    ctext = c_source(layers, max(float(np.max(np.abs(calibration))), 1.0) / 32767.0,
                     activation_scales)
    (args.output_dir / "policy.c").write_text(ctext, encoding="utf-8")

    tests = np.concatenate([
        np.zeros((1, 35), dtype=np.float32),
        rng.normal(0.0, 0.25, size=(2000, 35)).astype(np.float32),
        rng.normal(0.0, 1.0, size=(2000, 35)).astype(np.float32),
    ])
    session = ort.InferenceSession(str(args.onnx.resolve()), providers=["CPUExecutionProvider"])
    reference = np.concatenate([
        session.run(None, {session.get_inputs()[0].name: sample[None, :]})[0]
        for sample in tests
    ], axis=0)
    # Quantized reference follows the generated C arithmetic exactly, including per-layer clipping.
    quantized = np.clip(np.rint(tests / (max(input_range, 1.0) / 32767.0)), -32767, 32767).astype(np.int16)
    scale = max(input_range, 1.0) / 32767.0
    for index, (weight, bias) in enumerate(layers):
        qweight, weight_scale = quantize_weights(weight)
        accum = quantized.astype(np.int32) @ qweight.astype(np.int32).T
        value = accum.astype(np.float32) * scale * weight_scale[None, :] + bias
        if index < 3:
            value = np.where(value >= 0, value, np.expm1(value)).astype(np.float32)
            scale = activation_scales[index]
            quantized = np.clip(np.rint(value / scale), -32767, 32767).astype(np.int16)
        else:
            quantized = value
    error = np.asarray(quantized, dtype=np.float32) - reference
    report = {
        "model": str(args.onnx.resolve()),
        "input_shape": [1, 35],
        "output_shape": [1, 6],
        "observation_layout": [
            "command:3", "task_flag:0", "height_cmd:1", "root_ang_vel_b:3",
            "projected_gravity_b:3", "joint_pos:6", "joint_vel_leg:4",
            "joint_vel_wheel:2", "actions:6", "ctrl_mode_obs:7",
        ],
        "hidden_sizes": [256, 128, 64],
        "weight_type": "int8 symmetric per output channel",
        "activation_type": "int16 per layer",
        "accumulator_type": "int32",
        "activation": "ELU",
        "calibration_samples": len(calibration),
        "test_samples": len(tests),
        "input_scale": max(input_range, 1.0) / 32767.0,
        "hidden_activation_scales": activation_scales,
        "max_abs_action_error": float(np.max(np.abs(error))),
        "mean_abs_action_error": float(np.mean(np.abs(error))),
        "rmse_action_error": float(np.sqrt(np.mean(error ** 2))),
        "action_error_p99": float(np.percentile(np.abs(error), 99.0)),
        "max_abs_action_error_by_dimension": np.max(np.abs(error), axis=0).tolist(),
        "weight_storage_bytes": int(sum(weight.size for weight, _ in layers)),
        "bias_and_scale_storage_bytes": int(2 * sum(bias.size for _, bias in layers) * 4),
        "onnx_file_bytes": int(args.onnx.stat().st_size),
        "note": "Synthetic Gaussian calibration. Validate against recorded policy observations and closed-loop behavior before control use.",
    }
    (args.output_dir / "quantization_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
