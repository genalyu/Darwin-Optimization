"""Download public Qwen files and verify the upstream pinned revision before use."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

MODELS = json.loads(Path(__file__).with_name("qwen_models.json").read_text())


def verify(path, record):
    size = path.stat().st_size
    if size != record["size"]:
        raise ValueError(f"size mismatch: {path.name}")
    if "sha256" in record:
        h = hashlib.sha256()
        expected = record["sha256"]
    else:
        h = hashlib.sha1(b"blob %d\0" % size)
        expected = record["git_blob"]
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4<<20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"wrong model content: {path.name}")


def fetch(root, model, name):
    dest = root/name
    spec = model["files"][name]
    if dest.exists():
        verify(dest,spec)
        return
    repo,rev = model["repo"],model["revision"]
    for origin in (f"https://www.modelscope.cn/models/{repo}/resolve/master/",
                   f"https://hf-mirror.com/{repo}/resolve/{rev}/",
                   f"https://huggingface.co/{repo}/resolve/{rev}/"):
        partial = root/(name+".part")
        try:
            subprocess.run(["curl","-fsSL","--proto","=https","--retry","2","--connect-timeout","25",
                            "--speed-limit","1024","--speed-time","90","--max-time","7200",
                            "-o",str(partial),origin+name],check=True)
            verify(partial,spec)
            partial.replace(dest)
            return
        except (subprocess.CalledProcessError,ValueError) as exc:
            print(name, type(exc).__name__,flush=True)
        finally:
            partial.unlink(missing_ok=True)
    raise RuntimeError(f"no verified source for {name}")


def prepare(root, size, download=False, metadata_only=False):
    model = MODELS[size]
    files = model["files"]
    if download:
        root.mkdir(parents=True,exist_ok=True)
    shards = {k for k in files if k.endswith(".safetensors")}
    for name in sorted(files,key=lambda k:(k in shards,k)):
        if metadata_only and name in shards:
            continue
        if download:
            fetch(root,model,name)
        else:
            verify(root/name,files[name])
        print("verified",name,flush=True)
    index = json.loads((root/"model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != shards:
        raise ValueError("inconsistent weight index")
    allowed = set(files) | {"README.md","LICENSE",".gitattributes"}
    if any(f.is_file() and f.name not in allowed for f in root.iterdir()):
        raise ValueError("unexpected files in model directory")
    print(size,model["revision"],"metadata" if metadata_only else "complete",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("size",choices=MODELS)
    p.add_argument("root",type=Path)
    p.add_argument("--download",action="store_true")
    p.add_argument("--metadata-only",action="store_true")
    args=p.parse_args()
    prepare(args.root,args.size,args.download,args.metadata_only)
