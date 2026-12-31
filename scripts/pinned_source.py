"""Fetch public artifacts only. Never pass credentials to alternate hosts."""
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import tempfile
from email.utils import parsedate_to_datetime
import time
from urllib.request import urlopen


def rate_delay(value, attempt):
    try:
        delay = int(value)
    except (TypeError, ValueError):
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError, AttributeError):
            delay = 0
    return max(delay, min(600, 60 * 2**attempt))


def fetch_pinned(url, path, expected):
    def copy_and_hash(src, dest=None):
        h = hashlib.sha256()
        for chunk in iter(lambda:src.read(1<<20), b""):
            h.update(chunk)
            if dest is not None:
                dest.write(chunk)
        if h.hexdigest() != expected:
            raise ValueError("source checksum mismatch: "+path.name)

    if path.exists():
        with path.open("rb") as src:
            copy_and_hash(src)
        return path
    urls = [url]
    if os.getenv("USE_HF_MIRROR") == "1" and url.startswith("https://huggingface.co/datasets/"):
        urls.insert(0,url.replace("https://huggingface.co/", "https://hf-mirror.com/",1))
    if url.startswith("https://raw.githubusercontent.com/"):
        owner,repo,rev,name=url.split("/",3)[-1].split("/",3)
        if len(rev)==40:
            urls.append(f"https://cdn.jsdelivr.net/gh/{owner}/{repo}@{rev}/{name}")
    cooldown = {}
    targets = urls * (5 if path.suffix==".parquet" else 2)
    for attempt, target in enumerate(targets):
        remaining = cooldown.get(target,0) - time.monotonic()
        if remaining > 0:
            print("waiting on source", path.name, round(remaining), flush=True)
            time.sleep(remaining)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp = Path(f.name)
        try:
            with urlopen(target,timeout=35 if path.suffix!=".parquet" else 120) as src, tmp.open("wb") as dest:
                copy_and_hash(src,dest)
            tmp.replace(path)
            return path
        except (HTTPException,OSError,ValueError) as exc:
            print("source retry",path.name,attempt,type(exc).__name__,getattr(exc,"code",0),flush=True)
            if getattr(exc,"code",0) == 429:
                cooldown[target] = time.monotonic()+rate_delay(exc.headers.get("Retry-After"),attempt//len(urls))
            if attempt+1 == len(targets):
                raise
        finally:
            tmp.unlink(missing_ok=True)
