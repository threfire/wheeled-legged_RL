"""用主机 GCC 运行固件生产者，模拟探针批读，不连接控制板。"""
import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "c/chassis"))
import sysid_stream as log

SOURCE = r"""
#define main legacy_test
#if HOLEPASS_HIP_ACTIVE
#include "test_hip_active.c"
void init(void) {
    wheel_prbs_id_init();
    for(unsigned i=0;i<4;i+=2) LegToJoint(.25f, LEG_DOWN_RAD, &q[i+1], &q[i]);
    steps(12);
}
void begin_test(void) {
    hip_sysid.options[0]=40; hip_sysid.options[1]=80; hip_sysid.options[2]=1;
    hip_sysid.options[5]=850; hip_sysid.options[7]=40; hip_sysid.options[8]=200;
    run(0,12,3000,1);
}
void trip_short_leg(void) {
    steps(50);
    LegToJoint(.115f, LEG_DOWN_RAD, &q[1], &q[0]);
    q[1] -= .05f;
    step();
}
void advance(int n) { steps(n); }
#elif HOLEPASS_HIP_SYSID
#include "test_hip_sysid.c"
void init(void) { wheel_prbs_id_init(); step(1); }
void begin_test(void) { hip_sysid.duration_ms=4000; start(12); }
void advance(int n) { while(n--) step(1); }
#else
#include "wheel_prbs_id.c"
void advance(int n) {
    static wheel_prbs_feedback_t f = {.temperature=25,.age_us=123,.previous_tx=1};
    while(n--) {
        ++f.feedback_seq;
        wheel_prbs_id_update(&f,&f,1,550000,550000);
    }
}
void init(void) { wheel_prbs_id_init(); advance(3); }
#endif
"""


class Probe:
    def __init__(self, lib, image):
        self.lib = lib
        self.running = False
        self.delay = 0
        self.bad_index = False
        self.disconnect = False
        self.addresses = tuple(ct.addressof(ct.c_char.in_dll(lib, name)) for name in
                               (log.STREAMS[image][0], "sysid_stream", "sysid_frames"))
        self.state, self.head, self.frames = self.addresses

    def read_memory_block32(self, addr, count):
        if self.running and addr == self.head:
            self.lib.advance(13)
        data = ct.string_at(addr, count*4)
        if addr >= self.frames and addr < self.frames + log.SLOTS*28:
            if self.disconnect and addr > self.frames:
                raise ConnectionError("模拟断连")
            if self.delay:
                self.lib.advance(self.delay)
            if self.bad_index:
                data = data[:18] + b"\0\0" + data[20:]
        return struct.unpack(f"<{count}I", data)

    def read_memory_block8(self, addr, count):
        return ct.string_at(addr, count)

    def write_memory_block8(self, addr, data):
        ct.memmove(addr, bytes(data), len(data))


class StreamTest(unittest.TestCase):
    def exercise(self, tmp, image, flags, expected):
        src = ROOT / "c/chassis/algorithm"
        gcc = shutil.which("gcc") or "C:/msys64/ucrt64/bin/gcc.exe"
        dest = tmp / (image + (".dll" if os.name == "nt" else ".so"))
        args = [gcc, "-shared", "-O2", "-I"+str(src), "-I"+str(ROOT/"tests"), *flags]
        args += ["-Wl,--export-all-symbols"] if os.name == "nt" else ["-fPIC"]
        args += ["-x", "c", "-", str(src/"hip_sysid.c"), str(src/"leg_position.c"),
                 str(src/"leg_speed.c"), "-lm", "-o", str(dest)]
        env = dict(os.environ, PATH=str(Path(gcc).parent)+os.pathsep+os.environ["PATH"])
        subprocess.run(args, input=SOURCE.encode(), env=env, check=True)
        lib = ct.CDLL(str(dest))
        try:
            lib.init()
            probe = Probe(lib, image)
            with patch.object(log, "stream_layout", return_value=probe.addresses):
                reader = log.Reader(probe, image)

            def start():
                if image == "sysid-wheel":
                    log.start_wheel(reader, dict(profile=0, wheel_select=1, amplitude_current=100,
                        max_current=100, chip_period_ms=10, ramp_ms=100, duration_ms=10000,
                        seed=93, invert_sequence=0, start_mhz=0, end_mhz=0, start_current=0))
                else:
                    lib.begin_test()
                probe.running = True

            path = tmp / (image + ".bin")
            result = reader.capture(path, start, timeout=3)
            self.assertEqual(result["saved"], expected)
            self.assertEqual(path.stat().st_size, expected*reader.stride)
            if image == "sysid-hip":
                def trip():
                    start()
                    lib.trip_short_leg()

                partial = tmp / "short-leg.bin"
                with self.assertRaisesRegex(RuntimeError, "status=14"):
                    reader.capture(partial, trip, timeout=2)
                meta = json.loads(partial.with_suffix(".json").read_text(encoding="utf8"))
                state = bytes.fromhex(meta["final_state_hex"])
                self.assertFalse(meta["complete"])
                self.assertEqual(meta["saved"], 51)
                self.assertEqual(partial.stat().st_size, 51*64)
                self.assertEqual(struct.unpack_from("<I", state, 88)[0], 1 << 14)
                self.assertEqual(struct.unpack_from("<II", state, 368), (0, 0))
                self.assertEqual(struct.unpack_from("<HH", state, 434), (1571, 40000))
                self.assertLess(struct.unpack_from("<f", state, 240)[0], .115)
            if image == "sysid-wheel":
                frames = list(struct.iter_unpack("<IfhhhhbBHIhH", path.read_bytes()))
                self.assertEqual([r[8] for r in frames], list(range(1, 10001)))
                self.assertTrue(all(r[9] & 0xffffff == 0x1007b for r in frames))
                for name, delay, exc in [("gap", 0, ValueError), ("overrun", 300, BufferError)]:
                    probe.delay, probe.bad_index = delay, not delay
                    with self.assertRaises(exc):
                        reader.capture(tmp / (name+".bin"), start, timeout=2)
                    info = json.loads((tmp/(name+".json")).read_text(encoding="utf8"))
                    self.assertFalse(info["complete"])
                    self.assertEqual(info["saved"], 0)
                    if delay:
                        self.assertGreater(info["overrun"], 0)
                    lib.advance(10010)
                probe.delay = 0
                probe.disconnect = True
                with self.assertRaises(ConnectionError):
                    reader.capture(tmp / "partial.bin", start, timeout=2)
                info = json.loads((tmp/"partial.json").read_text(encoding="utf8"))
                self.assertGreater(info["saved"], 0)
                self.assertFalse(info["complete"])
                self.assertEqual((tmp/"partial.bin").stat().st_size, info["saved"] * 28)
        finally:
            if os.name == "nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)

    def test_stream(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(log.time, "sleep", lambda _: None):
            for image, flags, n in [
                ("sysid-hip", ["-DHOLEPASS_HIP_SYSID=1", "-DHOLEPASS_HIP_ACTIVE=1"], 3000),
                ("sysid-passive", ["-DHOLEPASS_HIP_SYSID=1"], 4000),
                ("sysid-wheel", ["-DHOLEPASS_WHEEL_PRBS_ID=1"], 10000),
            ]:
                with self.subTest(image=image):
                    self.exercise(Path(tmp), image, flags, n)


if __name__ == "__main__":
    unittest.main()
