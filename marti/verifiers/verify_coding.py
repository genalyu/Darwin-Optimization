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
             "/usr/bin/python3", "-I", "-B", "-S", "-c", """
import resource, sys
for key, limit in [(resource.RLIMIT_AS, 512<<20), (resource.RLIMIT_CPU, 3),
                   (resource.RLIMIT_NPROC, 0), (resource.RLIMIT_FSIZE, 0),
                   (resource.RLIMIT_NOFILE, 32), (resource.RLIMIT_CORE, 0)]:
    resource.setrlimit(key, (limit, limit))
try:
    exec(compile(sys.stdin.read(), '<submission>', 'exec'), {'__name__':'__main__'})
except BaseException:
    sys.exit(17)
# A normal early process exit must never count as completing the tests.
sys.exit(23)
"""]
    for probe, expected in ((b"assert True",23),(b"assert False",17),(b"raise SystemExit(0)",17)):
        if subprocess.run(args, input=probe, timeout=5).returncode != expected:
            raise RuntimeError("checker isolation or exit status self-test failed")
    probe = b"""
import os, resource, socket
assert not any(os.path.exists(p) for p in ('/opt/ml/output','/workspace/code','/proc/self','/root'))
assert not os.environ.get('PYTHONPATH')
assert set(name for _,name in socket.if_nameindex()) <= {'lo'}
assert os.statvfs('/usr').f_flag & os.ST_RDONLY
assert resource.getrlimit(resource.RLIMIT_NPROC)==(0,0)
assert resource.getrlimit(resource.RLIMIT_CPU)==(3,3)
assert resource.getrlimit(resource.RLIMIT_AS)==(512<<20,512<<20)
assert resource.getrlimit(resource.RLIMIT_FSIZE)==(0,0)
"""
    if subprocess.run(args,input=probe,timeout=5).returncode != 23:
        raise RuntimeError("checker filesystem, network, or resource limits not verified")
    return args


def verify_code(code: str, checker: str, timeout: float = 1.0):
    args = sandbox()
    program = f'from typing import *\n{code}\n{checker}'
    try:
        result = subprocess.run(args, input=program.encode(), timeout=timeout,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return {"correct": False, "status": "timeout"}
    if result.returncode not in (0,17,23):
        raise RuntimeError("checker infrastructure failure")
    return {"correct": result.returncode == 23, "status": "passed" if result.returncode == 23 else "failed"}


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
