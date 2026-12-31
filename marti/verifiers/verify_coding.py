"""The worker must support isolated Python execution. Never exec in the trainer."""
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def sandbox():
    exe = shutil.which("bwrap")
    if not exe or not Path("/usr/bin/python3").exists():
        raise RuntimeError("isolated Python checker unavailable")
    args = [exe, "--unshare-all", "--die-with-parent", "--new-session",
            "--clearenv", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr"]
    for lib in ("/lib", "/lib64"):
        if Path(lib).exists():
            args += ["--ro-bind", lib, lib]
    args += ["--tmpfs", "/tmp", "--chdir", "/tmp", "--dev", "/dev",
             "/usr/bin/python3", "-I", "-B", "-c", """
import resource, sys
for key, limit in [(resource.RLIMIT_AS, 512<<20), (resource.RLIMIT_CPU, 3),
                   (resource.RLIMIT_NPROC, 0), (resource.RLIMIT_FSIZE, 0),
                   (resource.RLIMIT_NOFILE, 32), (resource.RLIMIT_CORE, 0)]:
    resource.setrlimit(key, (limit, limit))
try:
    exec(compile(sys.stdin.read(), '<submission>', 'exec'), {'__name__':'__main__'})
except BaseException:
    sys.exit(17)
"""]
    subprocess.run(args, input=b"assert True", check=True, timeout=5)
    return args


def verify_code(code: str, checker: str, timeout: float = 1.0):
    args = sandbox()
    program = f'from typing import *\n{code}\n{checker}'
    try:
        result = subprocess.run(args, input=program.encode(), timeout=timeout,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return {"correct": False, "status": "timeout"}
    if result.returncode not in (0,17):
        raise RuntimeError("checker infrastructure failure")
    return {"correct": result.returncode == 0, "status": "passed" if not result.returncode else "failed"}


def verify_answer(answer: str, checker: str, timeout: float = 1.0):
    pattern = re.compile(r'```python(.*?)```', re.DOTALL)
    matches = pattern.findall(answer)
    if matches:
        code = matches[-1]
        formatted = True
        result = verify_code(code, checker, timeout)
        correct = result['correct']
        status = result['status']
    else:
        formatted = False
        correct = False
        status = 'failed: invalid format'
    return {'formatted': formatted, 'correct': correct, 'status': status}
