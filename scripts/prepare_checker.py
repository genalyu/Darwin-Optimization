"""Unpack a checksum-pinned distro checker into the ephemeral worker directory."""
import os
from pathlib import Path
import platform
import subprocess
import sys

from pinned_source import fetch_pinned

# Debian trixie/main amd64 Packages index. Requires glibc >= 2.38.
DEB = "pool/main/b/bubblewrap/bubblewrap_0.12.0-1~deb13u1_amd64.deb"
SHA = "70aca4fa8daeacb677ec00e8063eb586f08ae3d94b1f11e684370b5524c43431"


def main(target):
    if platform.machine() != 'x86_64':
        raise RuntimeError("checker requires amd64")
    target.mkdir(parents=True,exist_ok=True)
    package = target/"checker.deb"
    for origin in ("https://deb.debian.org/debian/", "https://mirrors.cloud.tencent.com/debian/",
                   "https://mirrors.aliyun.com/debian/"):
        try:
            fetch_pinned(origin+DEB,package,SHA)
            break
        except (OSError, ValueError):
            if "aliyun.com" in origin:
                raise
    subprocess.run(["dpkg-deb","-x",str(package),str(target)],check=True)
    os.environ["PATH"] = str(target/"usr/bin")+os.pathsep+os.environ["PATH"]
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from marti.verifiers.verify_coding import sandbox, verify_code
    sandbox()
    check = verify_code("import os\nassert not os.path.exists('/opt/ml/output')",
                        "assert not os.path.exists('/workspace/code')")
    if not check["correct"]:
        raise RuntimeError("workspace isolation failed")
    print("checker ready",SHA)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
