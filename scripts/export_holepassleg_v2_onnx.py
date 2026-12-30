#!/usr/bin/env python3
"""导出 Holepass-leg V2/V3 的 35 维观测、6 维动作 Actor。"""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def manifest_path_for(path: Path) -> str:
    root = Path(__file__).resolve().parents[1]
    return (path.relative_to(root) if path.is_relative_to(root) else path).as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved["model_state_dict"]
    # 与训练时的 actor.0/2/4/6 对齐，避免依赖特定版本的 rsl_rl 包布局。
    actor = torch.nn.Sequential(
        torch.nn.Linear(35, 256), torch.nn.ELU(),
        torch.nn.Linear(256, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 64), torch.nn.ELU(),
        torch.nn.Linear(64, 6),
    )
    actor_state = {key.removeprefix("actor."): value for key, value in state.items()
                   if key.startswith("actor.")}
    actor.load_state_dict(actor_state, strict=True)
    actor.eval()

    # The saved runner has empirical_normalization=False, and the environment
    # applies observation scaling before the 35D policy input.
    torch.onnx.export(
        actor,
        torch.zeros((1, 35), dtype=torch.float32),
        str(output),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=18,
        dynamic_axes={},
        dynamo=False,
    )

    # Validate ONNX Runtime against PyTorch on fixed and random observations.
    import numpy as np
    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    assert input_meta.shape == [1, 35], input_meta.shape
    assert output_meta.shape == [1, 6], output_meta.shape
    rng = np.random.default_rng(20261130)
    tests = [np.zeros((1, 35), dtype=np.float32)]
    tests += [rng.normal(0, scale, size=(1, 35)).astype(np.float32) for scale in (0.25, 1.0)]
    max_error = 0.0
    with torch.inference_mode():
        for obs in tests:
            expected = actor(torch.from_numpy(obs)).cpu().numpy()
            actual = session.run([output_meta.name], {input_meta.name: obs})[0]
            max_error = max(max_error, float(np.max(np.abs(expected - actual))))
    if max_error > 1e-5:
        raise RuntimeError(f"ONNX mismatch: max absolute error {max_error}")

    manifest = {
        "checkpoint": manifest_path_for(checkpoint),
        "checkpoint_iteration": int(saved["iter"]),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "onnx": manifest_path_for(output),
        "onnx_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "input_shape": input_meta.shape,
        "output_shape": output_meta.shape,
        "actor_hidden_dims": [256, 128, 64],
        "activation": "elu",
        "empirical_normalization": False,
        "max_abs_pytorch_onnx_error": max_error,
        "validation_inputs": ["zeros", "normal_std_0.25", "normal_std_1.0"],
    }
    manifest_path = output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
