import subprocess
from pathlib import Path
import tempfile

compiler = r"C:\msys64\ucrt64\bin\gcc.exe"
source = Path(__file__).parent / "policy" / "policy.c"
safe_source = Path(tempfile.gettempdir()) / "policy_probe.c"
safe_source.write_bytes(source.read_bytes())
output = Path(r"C:\Users\huang\AppData\Local\Temp\policy_probe.dll")
for args in ([compiler, "--version"],
             [compiler, "-v", "-O3", "-shared", "-o", str(output), str(safe_source), "-lm"],
             [compiler, "-std=c99", "-fsyntax-only", str(safe_source)]):
    result = subprocess.run(args, capture_output=True)
    print("ARGS", args)
    print("CODE", result.returncode)
    print("OUT", result.stdout.decode("utf-8", "replace")[-3000:])
    print("ERR", result.stderr.decode("utf-8", "replace")[-5000:])
