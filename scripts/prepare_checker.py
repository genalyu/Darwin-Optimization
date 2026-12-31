"""Extract the distro checker into an ephemeral worker directory without installing globally."""
import os
from pathlib import Path
import subprocess
import sys

from pinned_source import fetch_pinned


def main(target):
    target.mkdir(parents=True,exist_ok=True)
    metadata = subprocess.check_output(["apt-cache","show","bubblewrap"],text=True)
    fields = dict(line.split(": ",1) for line in metadata.split("\n\n")[0].splitlines()
                  if ": " in line and not line.startswith(" "))
    if fields["Package"] != "bubblewrap" or not fields["Filename"].startswith("pool/"):
        raise ValueError("unexpected package metadata")
    package = target/"checker.deb"
    for origin in ("https://mirrors.cloud.tencent.com/ubuntu/", "https://mirrors.aliyun.com/ubuntu/",
                   "https://mirrors.tuna.tsinghua.edu.cn/ubuntu/", "https://archive.ubuntu.com/ubuntu/"):
        try:
            fetch_pinned(origin+fields["Filename"],package,fields["SHA256"])
            break
        except (OSError, ValueError):
            if "archive.ubuntu.com" in origin:
                raise
    subprocess.run(["dpkg-deb","-x",str(package),str(target)],check=True)
    os.environ["PATH"] = str(target/"usr/bin")+os.pathsep+os.environ["PATH"]
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from marti.verifiers.verify_coding import sandbox
    sandbox()
    print("checker ready",fields["Version"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
