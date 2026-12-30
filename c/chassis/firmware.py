"""构建一个明确命名的 H723 镜像。只有显式传入 --flash 才会连接探针。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
GROUP = {
    "sysid-hip": "sysid", "sysid-wheel": "sysid", "sysid-passive": "sysid",
    "policy-shadow": "deploy", "prepare-test": "deploy", "prepare-shadow": "deploy",
    "takeover-shadow": "deploy", "deploy-live": "deploy",
    "policy-bench": "policy-test", "policy-usb": "policy-test", "deploy": "deploy",
}
PROBE = "ff694ad7"
MCU = "stm32h723xx"
SWD_HZ = 10_000_000


def image_path(image):
    return ROOT / "build" / GROUP[image] / (image + ".bin")


# 镜像对应的状态符号、状态字节数、LOG1 每帧字节数。
STREAMS = {
    "sysid-hip": ("hip_sysid", 512, 64),
    "sysid-passive": ("hip_sysid", 320, 48),
    "sysid-wheel": ("wheel_prbs_id", 92, 28),
}
SLOTS = 256


def stream_layout(image):
    """返回状态、流头和帧数组的 RAM 地址，不接受旧版整轮日志。"""
    from elftools.elf.elffile import ELFFile
    state, size, stride = STREAMS[image]
    addresses = []
    with image_path(image).with_suffix(".elf").open("rb") as stream:
        table = ELFFile(stream).get_section_by_name(".symtab")
        for name, length in ((state, size), ("sysid_stream", 40), ("sysid_frames", SLOTS * stride)):
            symbols = table.get_symbol_by_name(name)
            if not symbols or len(symbols) != 1 or symbols[0]["st_size"] != length:
                raise ValueError(f"不匹配的符号或尺寸 {name}")
            addresses.append(symbols[0]["st_value"])
    return tuple(addresses)


def verify_flash(target, image, binary=None):
    data = (binary or image_path(image)).read_bytes()
    if not data or bytes(target.read_memory_block8(0x08000000, len(data))) != data:
        raise RuntimeError(f"Flash 与 {image}.bin 不匹配")


def build(image, history_dir=None):
    env = os.environ.copy()
    # 兼容本机未加入 PATH 的 CubeIDE。只修改构建子进程的环境。
    plugins = sorted(Path("D:/ST").glob("STM32CubeIDE_*/STM32CubeIDE/plugins"), reverse=True)
    for tool, plugin in (("cmake", "cmake"), ("ninja", "ninja"), ("arm-none-eabi-gcc", "gnu-tools-for-stm32")):
        if not shutil.which(tool, path=env["PATH"]):
            pattern = f"com.st.stm32cube.ide.mcu.externaltools.{plugin}.*/tools/bin/{tool}.exe"
            exe = next((f for base in plugins for f in sorted(base.glob(pattern), reverse=True)), None)
            if not exe:
                raise SystemExit(f"请将 {tool} 加入 PATH")
            env["PATH"] += os.pathsep + str(exe.parent)
    cmake = shutil.which("cmake", path=env["PATH"])
    group = GROUP[image]
    configure = [cmake, "--preset", group]
    compile_args = [cmake, "--build", "--preset", group]
    binary = image_path(image)
    if history_dir is not None:
        if group == "sysid":
            raise SystemExit("辨识镜像不使用策略")
        history_dir = history_dir.resolve(strict=True)
        build_dir = history_dir / f"firmware-{group}"
        configure.extend(["-B", str(build_dir), f"-DV3_HISTORY_POLICY_DIR={history_dir.as_posix()}"])
        compile_args = [cmake, "--build", str(build_dir)]
        binary = build_dir / binary.name
    subprocess.run(configure, cwd=ROOT, env=env, check=True)
    subprocess.run([*compile_args, "--target", image], cwd=ROOT, env=env, check=True)
    if image in STREAMS:
        stream_layout(image)
    print(binary, flush=True)
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", choices=GROUP)
    parser.add_argument("--flash", action="store_true", help="构建后按扇区烧录，复位运行并读回校验")
    parser.add_argument("--probe", default=PROBE)
    parser.add_argument("--history-dir", type=Path, help="可选 V3-History 导出目录，构建至该目录的独立子目录")
    args = parser.parse_args()
    binary = build(args.image, args.history_dir)
    if args.flash:
        from pyocd.core.helpers import ConnectHelper
        subprocess.run([sys.executable, "-m", "pyocd", "load", "-M", "normal", "-u", args.probe,
                        "-t", MCU, "-f", str(SWD_HZ), "-e", "sector", "-a", "0x08000000",
                        str(binary)], cwd=ROOT, check=True)
        with ConnectHelper.session_with_chosen_probe(unique_id=args.probe, target_override=MCU,
                options={"connect_mode": "attach", "frequency": SWD_HZ}) as session:
            verify_flash(session.board.target, args.image, binary)
        print("Flash 读回一致")


if __name__ == "__main__":
    main()
