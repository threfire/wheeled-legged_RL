#!/usr/bin/env python3
"""从 V3-History 检查点同时导出无状态 ONNX 和自带四帧缓存的 INT8 C 策略。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

from export_holepassleg_v2_onnx import manifest_path_for
from quantize_holepassleg_v2_to_c import c_source, run_quantized

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "checkpoints/holepassleg_v3/history"
sys.path.insert(0, str(ROOT / "source/agent_tasks/agent_tasks/direct/wheelbipe/holepassleg_v3"))
from history_model import FRAME_DIM, HISTORY_FRAMES, POLICY_DIM, HistoryActor


HEADER = """#ifndef HOLEPASSLEG_POLICY_H
#define HOLEPASSLEG_POLICY_H
#define V3_HISTORY_FRAMES 4
#ifdef __cplusplus
extern "C" {
#endif
/* 单实例。由推理任务在新回合首帧前复位，每个策略周期仅调用一次 predict。 */
void policy_reset(void);
void policy_predict(const float observation[35], float action[6]);
#ifdef __cplusplus
}
#endif
#endif
"""

PREDICT = """
#include <string.h>
static float history[4 * 35];
static int primed;

void policy_reset(void)
{
    primed = 0;
}

void policy_predict(const float observation[35], float action[6])
{
    int16_t q[256];
    float values[256], scale;
    if (!observation || !action) return;
    if (!primed) {
        for (int i = 0; i < 4; ++i)
            memcpy(history + i * 35, observation, 35 * sizeof(float));
        primed = 1;
    }
    /* 先编码 t-4 到 t-1，再将本帧写入下一拍的历史。 */
    scale = quantize_vector(history, 140, q);
    fully_connected(q, 140, policy_w0, policy_ws0, policy_b0, 64, scale, values, 1);
    scale = quantize_vector(values, 64, q);
    fully_connected(q, 64, policy_w1, policy_ws1, policy_b1, 16, scale, values + 35, 0);
    memmove(history, history + 35, 3 * 35 * sizeof(float));
    memcpy(history + 105, observation, 35 * sizeof(float));
    memcpy(values, observation, 35 * sizeof(float));
    scale = quantize_vector(values, 51, q);
    fully_connected(q, 51, policy_w2, policy_ws2, policy_b2, 256, scale, values, 1);
    scale = quantize_vector(values, 256, q);
    fully_connected(q, 256, policy_w3, policy_ws3, policy_b3, 128, scale, values, 1);
    scale = quantize_vector(values, 128, q);
    fully_connected(q, 128, policy_w4, policy_ws4, policy_b4, 64, scale, values, 1);
    scale = quantize_vector(values, 64, q);
    fully_connected(q, 64, policy_w5, policy_ws5, policy_b5, 6, scale, action, 0);
}
"""


def export(checkpoint: Path, output_dir: Path):
    checkpoint = checkpoint.resolve(strict=True)
    output_dir = output_dir.resolve()
    header = output_dir / "policy.h"
    if any((output_dir / name).exists() for name in ("policy.c", "policy.h", "policy.onnx")) and (
        not header.is_file() or "V3_HISTORY_FRAMES" not in header.read_text(encoding="utf-8")
    ):
        raise ValueError("目录已有其他策略，请指定单独的 --output-dir")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved["model_state_dict"]
    actor = HistoryActor()
    if "actor.0.weight" in state:
        raise ValueError("请使用训练后的 V3-History 检查点，单帧模型仍由 export_holepassleg_v2_onnx.py 导出")
    actor.load_state_dict({k.removeprefix("actor."): v for k, v in state.items()
                           if k.startswith("actor.")}, strict=True)
    actor.eval()
    # 六个 Linear 直接取自同一份 Actor，避免依赖不同 ONNX 版本的 Slice、Concat 节点命名。
    layers = [(m.weight.detach().numpy(), m.bias.detach().numpy())
              for branch in (actor.history_encoder, actor.mlp)
              for m in branch if isinstance(m, torch.nn.Linear)]
    if [w.shape for w, _ in layers] != [(64, 140), (16, 64), (256, 51), (128, 256), (64, 128), (6, 64)]:
        raise ValueError("V3-History 网络结构与 C 模型不一致")
    if not all(np.isfinite(t).all() for layer in layers for t in layer):
        raise ValueError("检查点包含非有限参数")

    model = output_dir / "policy.onnx"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(actor, torch.zeros(1, POLICY_DIM), str(model), input_names=["obs"],
                      output_names=["actions"], opset_version=18, dynamo=False)
    onnx.checker.check_model(str(model))
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261228)
    samples = np.vstack([np.zeros((1, POLICY_DIM)), rng.normal(size=(128, POLICY_DIM))]).astype(np.float32)
    with torch.inference_mode():
        expected = actor(torch.from_numpy(samples)).numpy()
    actual = np.concatenate([session.run(["actions"], {"obs": x[None]})[0] for x in samples])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5, equal_nan=False)
    latent = run_quantized(layers[:2], samples[:, FRAME_DIM:])
    quantized = run_quantized(layers[2:], np.concatenate([samples[:, :FRAME_DIM], latent], axis=1))
    error = quantized - actual
    if not np.isfinite(error).all():
        raise ValueError("量化误差存在非有限值")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    report = {
        "checkpoint": manifest_path_for(checkpoint), "iteration": saved.get("iter"),
        "onnx": manifest_path_for(model), "onnx_sha256": digest,
        "input_shape": [1, POLICY_DIM], "output_shape": [1, 6],
        "input_order": ["t", "t-4", "t-3", "t-2", "t-1"], "reset": "repeat_first_frame",
        "c_input_size": FRAME_DIM, "c_history_bytes": FRAME_DIM * HISTORY_FRAMES * 4,
        "weight_type": "per-output int8", "activation_type": "dynamic int16",
        "weight_storage_bytes": sum(w.size for w, _ in layers),
        "synthetic_samples": len(samples),
        "max_abs_pytorch_onnx_error": float(np.abs(expected - actual).max()),
        "max_abs_action_error": float(np.abs(error).max()),
        "rmse_action_error": float(np.sqrt(np.mean(error ** 2))),
        "note": "仅比较合成输入的 NumPy 量化模拟与 ONNX，不代表闭环或板端误差。",
    }
    source = f"/* V3-History | ONNX SHA256 {digest} | INT8 / INT16 dynamic */\n"
    source += c_source(layers, dynamic_predict=PREDICT)
    header.write_text(HEADER, encoding="utf-8")
    (output_dir / "policy.c").write_text(source, encoding="utf-8")
    (output_dir / "quantization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.output_dir), ensure_ascii=False, indent=2))
