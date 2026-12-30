"""逐拍核对 History 首帧填充、四帧顺序、跨回合复位与 INT8 C 数值。"""
import ctypes
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class HistoryDeploymentTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows MuJoCo 部署测试")
    def test_export_and_reset(self):
        for package in ("torch", "onnx", "onnxruntime", "mujoco"):
            if not importlib.util.find_spec(package):
                self.skipTest(f"缺少 {package}")
        if not (shutil.which("gcc") or any(Path(f"C:/msys64/{d}/bin/gcc.exe").is_file()
                                           for d in ("ucrt64", "mingw64"))):
            self.skipTest("缺少 GCC")
        import _ctypes
        import numpy as np
        import torch

        with patch.object(sys, "path", [str(ROOT / "scripts"), str(ROOT / "windows_mujoco_deployment"),
                                        *sys.path]):
            from export_holepassleg_v3_history import HistoryActor, export, run_quantized
            import run_windows_mujoco as sim

        with tempfile.TemporaryDirectory() as tmp, patch.object(sim, "BUILD_DIR", Path(tmp)), \
                torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(27)
            actor = HistoryActor().eval()
            checkpoint = Path(tmp) / "test.pt"
            torch.save({"model_state_dict": actor.state_dict(prefix="actor.")}, checkpoint)
            export(checkpoint, Path(tmp))
            predict = sim.build_onnx_policy(Path(tmp) / "policy.onnx")
            lib = sim.build_policy(Path(tmp))
            try:
                layers = [(m.weight.numpy(), m.bias.numpy()) for m in actor.modules()
                          if isinstance(m, torch.nn.Linear)]
                seq = np.random.default_rng(42).normal(size=(12, 35)).astype(np.float32)
                output = np.empty(6, np.float32)
                ptr = ctypes.POINTER(ctypes.c_float)
                for i, frame in enumerate(seq):
                    if i in (0, 7):
                        start = i
                        sim.reset_policy_history(predict)
                        sim.reset_policy_history(lib)
                    history = seq[[max(start, i - k) for k in (4, 3, 2, 1)]].reshape(1, 140)
                    obs = np.concatenate([frame[None], history], axis=1)
                    np.testing.assert_allclose(predict(frame), actor(torch.from_numpy(obs)).numpy()[0],
                                               atol=1e-5)
                    latent = run_quantized(layers[:2], history)
                    expected = run_quantized(layers[2:], np.concatenate([frame[None], latent], axis=1))
                    lib.policy_predict(frame.ctypes.data_as(ptr), output.ctypes.data_as(ptr))
                    np.testing.assert_allclose(output, expected[0], atol=1e-4)
            finally:
                _ctypes.FreeLibrary(lib._handle)


if __name__ == "__main__":
    unittest.main()
