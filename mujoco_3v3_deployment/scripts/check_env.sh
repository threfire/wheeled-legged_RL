#!/usr/bin/env bash
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
failed=0
ros_distro="${ROS_DISTRO:-jazzy}"
ros_setup="/opt/ros/${ros_distro}/setup.bash"
onnxruntime_root="${repository_root}/.deps/onnxruntime-linux-x64-1.20.0"
ros_onnxruntime_root="/opt/ros/${ros_distro}/opt/onnxruntime_vendor"
if [[ ! -f "${onnxruntime_root}/lib/libonnxruntime.so" &&
      -f "${ros_onnxruntime_root}/lib/libonnxruntime.so" ]]; then
  onnxruntime_root="${ros_onnxruntime_root}"
fi

check_command() {
  if command -v "$1" >/dev/null 2>&1; then
    printf '[OK] %s\n' "$1"
  else
    printf '[MISSING] %s\n' "$1" >&2
    failed=1
  fi
}

if [[ "$(uname -m)" == "x86_64" ]]; then
  echo "[OK] architecture: x86_64"
else
  echo "[UNSUPPORTED] architecture: $(uname -m); expected x86_64" >&2
  failed=1
fi

if [[ -f "${ros_setup}" ]]; then
  echo "[OK] ROS 2 ${ros_distro}"
else
  echo "[MISSING] ${ros_setup}" >&2
  failed=1
fi

for command_name in cmake colcon g++ pkg-config python3 rosdep sha256sum timeout; do
  check_command "${command_name}"
done

if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists glfw3; then
  echo "[OK] GLFW development package"
else
  echo "[MISSING] GLFW development package (Ubuntu package: libglfw3-dev)" >&2
  failed=1
fi

for required_path in \
  "${repository_root}/.deps/mujoco-3.5.0/include/mujoco/mujoco.h" \
  "${repository_root}/.deps/mujoco-3.5.0/lib/libmujoco.so" \
  "${onnxruntime_root}/include/onnxruntime_cxx_api.h" \
  "${onnxruntime_root}/lib/libonnxruntime.so"; do
  if [[ -e "${required_path}" ]]; then
    printf '[OK] %s\n' "${required_path#"${repository_root}/"}"
  else
    printf '[MISSING] %s\n' "${required_path#"${repository_root}/"}" >&2
    failed=1
  fi
done

if [[ -f "${repository_root}/.deps/mujoco-3.5.0/include/mujoco/mujoco.h" ]] &&
  grep -Eq '^#define mjVERSION_HEADER 3005000$' \
    "${repository_root}/.deps/mujoco-3.5.0/include/mujoco/mujoco.h"; then
  echo "[OK] MuJoCo header version: 3.5.0"
else
  echo "[INVALID] MuJoCo headers do not identify version 3.5.0" >&2
  failed=1
fi

if [[ -f "${onnxruntime_root}/include/onnxruntime_c_api.h" ]] &&
  grep -Eq '^#define ORT_API_VERSION (20|24)$' \
    "${onnxruntime_root}/include/onnxruntime_c_api.h"; then
  ort_api="$(grep -E '^#define ORT_API_VERSION ' "${onnxruntime_root}/include/onnxruntime_c_api.h" | awk '{print $3}')"
  echo "[OK] ONNX Runtime API version: ${ort_api}"
else
  echo "[INVALID] ONNX Runtime headers do not expose a supported API version (20 or 24)" >&2
  failed=1
fi

if ((failed)); then
  echo "Environment check failed. See DEPLOY.md for dependency installation." >&2
  exit 1
fi

echo "Environment check passed."
