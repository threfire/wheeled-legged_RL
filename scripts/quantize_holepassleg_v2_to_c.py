#!/usr/bin/env python3
"""将 Holepass V2/V3 的 35→6 ELU 策略量化为 INT8 权重的 C 模块。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


LAYERS = ((35, 256), (256, 128), (128, 64), (64, 6))


def load_layers(model_path: Path):
    graph = onnx.load(str(model_path)).graph
    if [node.op_type for node in graph.node] != ["Gemm", "Elu"] * 3 + ["Gemm"]:
        raise ValueError("仅支持四层全连接、三个 ELU 的 Actor")
    previous = graph.input[0].name
    for node in graph.node:
        attrs = {item.name: onnx.helper.get_attribute_value(item) for item in node.attribute}
        if node.input[0] != previous or attrs.get("alpha", 1) != 1 or attrs.get("beta", 1) != 1 or attrs.get("transA", 0):
            raise ValueError(f"不支持的计算图连接或参数: {node.name}")
        previous = node.output[0]
    if previous != graph.output[0].name:
        raise ValueError("输出必须来自最后一个全连接层")
    initializers = {item.name: onnx.numpy_helper.to_array(item) for item in graph.initializer}
    layers = []
    gemms = [node for node in graph.node if node.op_type == "Gemm"]
    for index, (input_size, output_size) in enumerate(LAYERS):
        node = gemms[index]
        weight = initializers[node.input[1]].astype(np.float32)
        bias = initializers[node.input[2]].astype(np.float32)
        attrs = {item.name: onnx.helper.get_attribute_value(item) for item in node.attribute}
        if not attrs.get("transB", 0):
            weight = weight.T
        if weight.shape != (output_size, input_size) or bias.shape != (output_size,):
            raise ValueError(f"Unexpected Gemm shapes {weight.shape}, {bias.shape}")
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


def fixed_activation_scales(layers, calibration):
    scales = [float(np.max(np.abs(calibration))) / 32767.0]
    value = calibration
    for weight, bias in layers[:3]:
        value = value @ weight.T + bias
        value = np.where(value >= 0, value, np.expm1(value)).astype(np.float32)
        scales.append(float(np.max(np.abs(value))) / 32767.0)
    return tuple(scale if scale > 0.0 else 1.0 for scale in scales)


def c_source(layers, activation_scales=None, *, dynamic_predict=None):
    sections = []
    for index, (weight, bias) in enumerate(layers):
        qweight, weight_scale = quantize_weights(weight)
        sections.append(emit_array(f"policy_w{index}", qweight, "int8_t"))
        sections.append(emit_array(f"policy_ws{index}", weight_scale, "float"))
        sections.append(emit_array(f"policy_b{index}", bias, "float"))

    sections.append("""
/* Cortex-M7 小端 DSP 路径，每次取四个权重。256 * 127 * 32767 不会溢出 int32_t。 */
static inline int32_t policy_dot(const int16_t *x, const int8_t *w, int size)
{
    int32_t sum = 0;
    int i = 0;
#if defined(__ARM_FEATURE_DSP) && !defined(__ARMEB__) && defined(STM32H723xx)
    for (; i + 3 < size; i += 4)
    {
        uint32_t a, b, weights;
        memcpy(&a, x + i, sizeof(a));
        memcpy(&b, x + i + 2, sizeof(b));
        memcpy(&weights, w + i, sizeof(weights));
        sum = (int32_t)__SMLAD(__PKHBT(a, b, 16), __SXTB16(weights), (uint32_t)sum);
        sum = (int32_t)__SMLAD(__PKHTB(b, a, 16), __SXTB16(weights >> 8), (uint32_t)sum);
    }
#endif
    for (; i < size; ++i)
    {
        sum += (int32_t)x[i] * w[i];
    }
    return sum;
}

static int16_t quantize_value(float value, float scale)
{
    int32_t quantized = (int32_t)(value / scale + (value >= 0.0f ? 0.5f : -0.5f));
    if (quantized > 32767) quantized = 32767;
    if (quantized < -32767) quantized = -32767;
    return (int16_t)quantized;
}
""")
    if activation_scales is None:
        sections.append("""

static float quantize_vector(const float *input, int size, int16_t *output)
{
    int index;
    float max_abs = 0.0f;
    for (index = 0; index < size; ++index)
    {
        const float value = fabsf(input[index]);
        if (value > max_abs) max_abs = value;
    }
    const float scale = max_abs > 0.0f ? max_abs / 32767.0f : 1.0f;
    for (index = 0; index < size; ++index)
    {
        output[index] = quantize_value(input[index], scale);
    }
    return scale;
}

static void fully_connected(const int16_t *input, int input_size,
                            const int8_t *weights, const float *weight_scales,
                            const float *bias, int output_size,
                            float input_scale, float *output, int apply_elu)
{
    int output_index;
    for (output_index = 0; output_index < output_size; ++output_index)
    {
        float value;
        const int8_t *row = weights + output_index * input_size;
        int32_t accumulator = policy_dot(input, row, input_size);
        value = (float)accumulator * input_scale * weight_scales[output_index] + bias[output_index];
        if (apply_elu && value < 0.0f)
        {
            value = expf(value) - 1.0f;
        }
        output[output_index] = value;
    }
}
""")
        sections.append(dynamic_predict or """
void policy_predict(const float observation[35], float action[6])
{
    int16_t quantized[256];
    float values[256];
    float input_scale;
    if (observation == 0 || action == 0)
    {
        return;
    }
    input_scale = quantize_vector(observation, 35, quantized);
    fully_connected(quantized, 35, policy_w0, policy_ws0, policy_b0, 256,
                    input_scale, values, 1);
    input_scale = quantize_vector(values, 256, quantized);
    fully_connected(quantized, 256, policy_w1, policy_ws1, policy_b1, 128,
                    input_scale, values, 1);
    input_scale = quantize_vector(values, 128, quantized);
    fully_connected(quantized, 128, policy_w2, policy_ws2, policy_b2, 64,
                    input_scale, values, 1);
    input_scale = quantize_vector(values, 64, quantized);
    fully_connected(quantized, 64, policy_w3, policy_ws3, policy_b3, 6,
                    input_scale, action, 0);
}
""")
    else:
        input_scale, scale0, scale1, scale2 = activation_scales
        sections.append(f"""
static const float policy_as0 = {scale0:.9g}f;
static const float policy_as1 = {scale1:.9g}f;
static const float policy_as2 = {scale2:.9g}f;
static const float policy_input_scale = {input_scale:.9g}f;

static void fully_connected(const int16_t *input, int input_size,
                            const int8_t *weights, const float *weight_scales,
                            const float *bias, int output_size,
                            float input_scale, float output_scale,
                            int16_t *output, int apply_elu)
{{
    int output_index;
    for (output_index = 0; output_index < output_size; ++output_index)
    {{
        float value;
        const int8_t *row = weights + output_index * input_size;
        int32_t accumulator = policy_dot(input, row, input_size);
        value = (float)accumulator * input_scale * weight_scales[output_index] + bias[output_index];
        if (apply_elu && value < 0.0f)
        {{
            value = expf(value) - 1.0f;
        }}
        output[output_index] = quantize_value(value, output_scale);
    }}
}}

void policy_predict(const float observation[35], float action[6])
{{
    int16_t input0[35];
    int16_t hidden0[256];
    int16_t hidden1[128];
    int16_t hidden2[64];
    int i;
    if (observation == 0 || action == 0)
    {{
        return;
    }}
    for (i = 0; i < 35; ++i)
    {{
        input0[i] = quantize_value(observation[i], policy_input_scale);
    }}
    fully_connected(input0, 35, policy_w0, policy_ws0, policy_b0, 256,
                    policy_input_scale, policy_as0, hidden0, 1);
    fully_connected(hidden0, 256, policy_w1, policy_ws1, policy_b1, 128,
                    policy_as0, policy_as1, hidden1, 1);
    fully_connected(hidden1, 128, policy_w2, policy_ws2, policy_b2, 64,
                    policy_as1, policy_as2, hidden2, 1);

    for (i = 0; i < 6; ++i)
    {{
        const int8_t *row = policy_w3 + i * 64;
        int32_t accumulator = policy_dot(hidden2, row, 64);
        action[i] = (float)accumulator * policy_as2 * policy_ws3[i] + policy_b3[i];
    }}
}}
""")
    return """#include "policy.h"
#include <math.h>
#include <stdint.h>
#if defined(__ARM_FEATURE_DSP) && !defined(__ARMEB__) && defined(STM32H723xx)
#include "stm32h7xx.h"
#include <string.h>
#endif

""" + "\n".join(sections)


def run_quantized(layers, inputs, activation_scales=None):
    def quantize_activation(x):
        # 对齐 C 的正负半整数向远离零的方向取整。
        return np.clip(x + np.copysign(np.float32(0.5), x), -32767, 32767).astype(np.int16)

    value = np.asarray(inputs, dtype=np.float32)
    if activation_scales is None:
        scales = np.max(np.abs(value), axis=1, keepdims=True) / 32767.0
        scales = np.where(scales > 0.0, scales, 1.0)
    else:
        scales = activation_scales[0]
    quantized = quantize_activation(value / scales)
    for index, (weight, bias) in enumerate(layers):
        qweight, weight_scale = quantize_weights(weight)
        accum = quantized.astype(np.int32) @ qweight.astype(np.int32).T
        value = accum.astype(np.float32) * scales * weight_scale[None, :] + bias
        if index < len(layers) - 1:
            value = np.where(value >= 0, value, np.expm1(value)).astype(np.float32)
            if activation_scales is None:
                scales = np.max(np.abs(value), axis=1, keepdims=True) / 32767.0
                scales = np.where(scales > 0.0, scales, 1.0)
            else:
                scales = activation_scales[index + 1]
            quantized = quantize_activation(value / scales)
    return value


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
    parser.add_argument("--output-dir", type=Path, default=Path("c"))
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument(
        "--activation-mode",
        choices=("static", "dynamic"),
        default="static",
        help="static 使用合成样本固定尺度，dynamic 逐次逐层计算尺度（V3 裸骨架）。",
    )
    args = parser.parse_args()

    model = args.onnx.resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    model_id = (model.relative_to(root) if model.is_relative_to(root) else model).as_posix()
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    layers = load_layers(model)
    rng = np.random.default_rng(20261210)
    activation_scales = None
    if args.activation_mode == "static":
        calibration = np.concatenate([
            np.zeros((1, 35), dtype=np.float32),
            rng.normal(0.0, 0.25, size=(args.samples // 2, 35)).astype(np.float32),
            rng.normal(0.0, 1.0, size=(args.samples - args.samples // 2 - 1, 35)).astype(np.float32),
        ])
        activation_scales = fixed_activation_scales(layers, calibration)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    header = """#ifndef HOLEPASSLEG_POLICY_H
#define HOLEPASSLEG_POLICY_H

#ifdef __cplusplus
extern \"C\" {
#endif

/**
 * @brief 执行 Holepass-leg 的量化策略推理。
 * @param observation 已按训练环境顺序、裁剪和缩放后的 35 维策略观测。
 * @param action 输出的 6 维策略动作。
 */
void policy_predict(const float observation[35], float action[6]);

#ifdef __cplusplus
}
#endif

#endif
"""
    ctext = f"/* {model.name} | SHA256 {digest} | INT8 / INT16 {args.activation_mode} */\n"
    ctext += c_source(layers, activation_scales)

    tests = np.concatenate([
        np.zeros((1, 35), dtype=np.float32),
        rng.normal(0.0, 0.25, size=(2000, 35)).astype(np.float32),
        rng.normal(0.0, 1.0, size=(2000, 35)).astype(np.float32),
    ])
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    reference = np.concatenate([
        session.run(None, {session.get_inputs()[0].name: sample[None, :]})[0]
        for sample in tests
    ], axis=0)
    quantized = run_quantized(layers, tests, activation_scales)
    error = np.asarray(quantized, dtype=np.float32) - reference
    if not np.isfinite(error).all():
        raise ValueError("量化验证存在非有限值")
    report = {
        "model": model_id,
        "model_sha256": digest,
        "input_shape": [1, 35],
        "output_shape": [1, 6],
        "observation_layout": [
            "command:3", "task_flag:0", "height_cmd:1", "root_ang_vel_b:3",
            "projected_gravity_b:3", "joint_pos:6", "joint_vel_leg:4",
            "joint_vel_wheel:2", "actions:6", "ctrl_mode_obs:7",
        ],
        "hidden_sizes": [256, 128, 64],
        "weight_type": "int8 symmetric per output channel",
        "activation_type": (
            "fixed int16 per layer" if activation_scales is not None
            else "dynamically scaled int16 per sample"
        ),
        "accumulator_type": "int32",
        "activation": "ELU",
        "calibration_samples": args.samples if activation_scales is not None else 0,
        "test_samples": len(tests),
        "activation_scale": (
            "max(abs(tensor)) / 32767 across synthetic calibration samples"
            if activation_scales is not None
            else "max(abs(tensor)) / 32767 for each inference sample"
        ),
        "max_abs_action_error": float(np.max(np.abs(error))),
        "mean_abs_action_error": float(np.mean(np.abs(error))),
        "rmse_action_error": float(np.sqrt(np.mean(error ** 2))),
        "action_error_p99": float(np.percentile(np.abs(error), 99.0)),
        "max_abs_action_error_by_dimension": np.max(np.abs(error), axis=0).tolist(),
        "weight_storage_bytes": int(sum(weight.size for weight, _ in layers)),
        "bias_and_scale_storage_bytes": int(2 * sum(bias.size for _, bias in layers) * 4),
        "onnx_file_bytes": int(args.onnx.stat().st_size),
        "note": "NumPy 量化模拟与 ONNX Runtime 对比，输入为全零及两组高斯样本。实机时序与闭环表现需另行验证。",
    }
    if activation_scales is not None:
        report["input_scale"] = activation_scales[0]
        report["hidden_activation_scales"] = list(activation_scales[1:])
    (args.output_dir / "policy.h").write_text(header, encoding="utf-8")
    (args.output_dir / "policy.c").write_text(ctext, encoding="utf-8")
    report_text = json.dumps(report, indent=2, ensure_ascii=False)
    (args.output_dir / "quantization_report.json").write_text(report_text + "\n", encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
