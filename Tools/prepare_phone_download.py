#!/usr/bin/env python3
"""Split a validated local pack into immutable HTTPS shards. Does not publish."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

PART = re.compile(r"[a-zA-Z0-9_.-]{1,160}\Z")

def prepare(model, out, base_url, release, mib=16, allow_candidate=False):
    base = urlsplit(base_url)
    if base.scheme != "https" or not base.hostname or base.port or base.username or base.password or base.query or base.fragment:
        raise ValueError("expect the release's HTTPS directory, with no query or credentials")
    if not PART.fullmatch(release) or release in (".","..") or len(release)>80 or not 1<=mib<=32:
        raise ValueError("invalid release or shard size")
    if model.is_symlink():
        raise ValueError("model directory must not be a symlink")
    for f in model.rglob("*"):
        if f.is_symlink():
            raise ValueError(f"symlink forbidden: {f}")
    markers = ("barbet_mlx/quantization.json", "blackbear-encoder-candidate.json")
    if any((model/x).exists() for x in markers) and not allow_candidate:
        raise ValueError("candidate package: run the quality gates first; use --allow-candidate only for internal QA")
    chosen = [model/"blackbear-native.json",model/"BlackBearEncoder.mlpackage/Manifest.json"]
    chosen += [model/"barbet_mlx"/name for name in ("config.json","tokenizer.json","model.safetensors")]
    if not all(p.is_file() for p in chosen):
        raise ValueError("incomplete BlackBear package")
    chosen += [model/name for name in ("LICENSE","NOTICE","blackbear-integrity.json",*markers) if (model/name).is_file()]
    chosen += [f for f in (model/"BlackBearEncoder.mlpackage").rglob("*") if f.is_file() and f not in chosen and not f.name.startswith(".")]
    chosen = sorted(chosen,key=lambda p:p.relative_to(model).as_posix())
    sizes = [f.stat().st_size for f in chosen]
    if len(chosen)>128 or sum(sizes)>8*1024**3 or any(n<1 or n>512*mib*1024**2 for n in sizes):
        raise ValueError("release exceeds the iOS catalogue bounds")
    out.mkdir(exist_ok=False)
    try:
        shards = out/"shards"
        shards.mkdir()
        result=[]
        for i,f in enumerate(chosen):
            path=f.relative_to(model)
            if len(path.parts)>12 or any(not PART.fullmatch(s) or s in (".","..") for s in path.parts):
                raise ValueError(f"unsupported file path: {path}")
            full=hashlib.sha256()
            parts=[]
            with f.open("rb") as stream:
                for j, data in enumerate(iter(lambda:stream.read(mib*1024**2),b"")):
                    name=f"{i:03d}-{j:04d}.part"
                    full.update(data)
                    (shards/name).write_bytes(data)
                    parts.append(dict(name=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            if sum(x["bytes"] for x in parts) != sizes[i]:
                raise ValueError(f"file changed during packaging: {path}")
            result.append(dict(path=path.as_posix(),bytes=sizes[i],sha256=full.hexdigest(),shards=parts))
        manifest=dict(format="blackbear-shards-v1",release=release,base_url=base_url.rstrip("/")+"/",files=result)
        (out/"BlackBearDownload.json").write_text(json.dumps(manifest,indent=2)+"\n")
        return manifest
    except BaseException:
        shutil.rmtree(out)
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base-url",required=True);p.add_argument("--release",required=True)
    p.add_argument("--shard-mib",type=int,default=16);p.add_argument("--allow-candidate",action="store_true")
    a=p.parse_args()
    m=prepare(a.model,a.out,a.base_url,a.release,a.shard_mib,a.allow_candidate)
    print(f'{len(m["files"])} files, {sum(x["bytes"] for x in m["files"])} bytes. Not published.')

if __name__=="__main__":
    main()
