#!/usr/bin/env bash
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
render=true
duration=0.0
xbox=false
backend=sim
robot_variant=v14
terrain=flat
classic_viewer=false
real_serial_port="${WHEELBIPE_REAL_SERIAL_PORT:-/dev/wheelbipe_h7}"
use_dt7=false
disable_dt7=false

usage() {
  echo "Usage: ./scripts/demo.sh [--dogleg | --holepassleg-v2 [--map] | --xiaochuan] [--rough] [--classic-viewer] [--headless] [--xbox] [--duration SECONDS]"
  echo "       ./scripts/demo.sh --real [--serial-port DEVICE] [--no-dt7 | --xbox]"
}

while (($#)); do
  case "$1" in
    --dogleg)
      robot_variant=dogleg
      shift
      ;;
    --holepassleg-v2)
      robot_variant=holepassleg_v2
      terrain=flat
      shift
      ;;
    --xiaochuan)
      robot_variant=xiaochuan
      terrain=flat
      shift
      ;;
    --rough)
      if [[ "${robot_variant}" == holepassleg_v2 ]]; then
        echo "Holepass-leg v2 currently supports only the isolated flat asset." >&2
        exit 2
      fi
      if [[ "${robot_variant}" == xiaochuan ]]; then
        echo "Xiaochuan provides a flat MuJoCo scene." >&2
        exit 2
      fi
      robot_variant=dogleg
      terrain=rough
      shift
      ;;
    --map)
      if [[ "${robot_variant}" != holepassleg_v2 ]]; then
        echo "--map is currently supported with --holepassleg-v2." >&2
        exit 2
      fi
      terrain=map
      shift
      ;;
    --classic-viewer)
      classic_viewer=true
      shift
      ;;
    --headless)
      render=false
      shift
      ;;
    --xbox)
      xbox=true
      shift
      ;;
    --real)
      backend=real
      render=false
      shift
      ;;
    --no-dt7)
      disable_dt7=true
      shift
      ;;
    --serial-port)
      if (($# < 2)); then
        echo "--serial-port requires a device path" >&2
        exit 2
      fi
      real_serial_port="$2"
      shift 2
      ;;
    --duration)
      if (($# < 2)); then
        echo "--duration requires seconds" >&2
        exit 2
      fi
      duration="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! python3 - "${duration}" <<'PY'
import math
import sys

try:
    value = float(sys.argv[1])
except ValueError:
    raise SystemExit(1)
raise SystemExit(0 if math.isfinite(value) and value >= 0.0 else 1)
PY
then
  echo "--duration must be a finite number greater than or equal to 0" >&2
  exit 2
fi

[[ -f "${repository_root}/install/setup.bash" ]] || {
  echo "Workspace is not built. Run ./scripts/build.sh first." >&2
  exit 1
}

set +u
# shellcheck disable=SC1091
source "${repository_root}/setup_ros_domain.bash"
set -u

# Treat the documentation placeholder as unset so copying an example command
# cannot mask the bundled Dogleg Rough policy.
if [[ "${WHEELBIPE_RL_MODEL_PATH:-}" == "/绝对路径/你的rough策略.onnx" ]]; then
  unset WHEELBIPE_RL_MODEL_PATH
fi
if [[ -z "${WHEELBIPE_RL_MODEL_PATH:-}" ]]; then
  if [[ "${robot_variant}" == holepassleg_v2 ]]; then
    export WHEELBIPE_RL_MODEL_PATH="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2500-mjump.onnx"
  elif [[ "${robot_variant}" == xiaochuan ]]; then
    export WHEELBIPE_RL_MODEL_PATH="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/xiaochuan-1000.onnx"
  elif [[ "${robot_variant}" == dogleg && "${terrain}" == rough && -f "${repository_root}/src/controllers/template_ros2_controller/policy/parallel/dogleg-rough-1500.onnx" ]]; then
    export WHEELBIPE_RL_MODEL_PATH="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/dogleg-rough-1500.onnx"
  elif [[ "${backend}" == sim && "${robot_variant}" == dogleg && "${terrain}" == flat ]]; then
    export WHEELBIPE_RL_MODEL_PATH="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/holepass-v1-jump-hcurr-2999.onnx"
  elif [[ "${robot_variant}" == dogleg && -f "${repository_root}/src/controllers/template_ros2_controller/policy/parallel/holepass-v1-jump-hcurr-1000.onnx" ]]; then
    export WHEELBIPE_RL_MODEL_PATH="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/holepass-v1-jump-hcurr-1000.onnx"
  elif [[ "${robot_variant}" == dogleg && -f "${repository_root}/src/controllers/template_ros2_controller/policy/parallel/dogleg-neutral-2500.onnx" ]]; then
    export WHEELBIPE_RL_MODEL_PATH="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/dogleg-neutral-2500.onnx"
  else
    export WHEELBIPE_RL_MODEL_PATH="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/V14-35-flat-and-rotation-13k.onnx"
  fi
fi
if [[ ! -f "${WHEELBIPE_RL_MODEL_PATH}" ]]; then
  echo "RL ONNX model does not exist: ${WHEELBIPE_RL_MODEL_PATH}" >&2
  echo "Set WHEELBIPE_RL_MODEL_PATH to a real .onnx file, or unset it to use the bundled smoke-test policy." >&2
  exit 1
fi

controller_params=""
prefix="wheelbipe_V14"
if [[ "${robot_variant}" == dogleg ]]; then
  prefix="dogleg"
  controller_params="${repository_root}/src/controllers/template_ros2_controller/config/dogleg_controller_parameters.yaml"
elif [[ "${robot_variant}" == holepassleg_v2 ]]; then
  prefix="holepassleg_v2"
  controller_params="${repository_root}/src/controllers/template_ros2_controller/config/holepassleg_v2_controller_parameters.yaml"
elif [[ "${robot_variant}" == xiaochuan ]]; then
  prefix="xiaochuan"
  controller_params="${repository_root}/src/controllers/template_ros2_controller/config/xiaochuan_controller_parameters.yaml"
fi

if [[ "${robot_variant}" == holepassleg_v2 && "${terrain}" != flat && "${terrain}" != map ]]; then
  echo "Holepass-leg v2 supports its flat MJCF asset and the 3v3 STL map." >&2
  exit 2
fi

auto_enter_rl=true
if [[ "${backend}" == real && "${disable_dt7}" == false ]]; then
  use_dt7=true
fi
if [[ "${xbox}" == true || "${backend}" == real ]]; then
  auto_enter_rl=false
fi
if [[ "${xbox}" == true ]]; then
  use_dt7=false
fi

if [[ "${backend}" == real ]]; then
  if [[ "${robot_variant}" == xiaochuan ]]; then
    echo "Xiaochuan is configured for MuJoCo." >&2
    exit 2
  fi
  if [[ "${duration}" != 0 && "${duration}" != 0.0 ]]; then
    echo "--duration is only available for the MuJoCo backend" >&2
    exit 2
  fi
  "${repository_root}/scripts/check_real.sh" --serial-port "${real_serial_port}"
  echo "Starting REAL hardware backend in IDLE-safe mode."
  echo "Keep the robot supported, make the emergency stop reachable, then command PREPARE/RL explicitly."
fi

ros2 launch template_middleware template_bring_up.launch.py \
  backend:="${backend}" \
  prefix:="${prefix}" \
  robot_variant:="${robot_variant}" \
  terrain:="${terrain}" \
  classic_viewer:="${classic_viewer}" \
  controller_params:="${controller_params}" \
  render:="${render}" \
  run_duration:="${duration}" \
  auto_enter_rl:="${auto_enter_rl}" \
  xbox:="${xbox}" \
  use_dt7:="${use_dt7}" \
  real_serial_port:="${real_serial_port}"
