#!/usr/bin/env python3
"""Stage a BlackBear model directly inside the product's signed resources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

FOLDER="BlackBearNative"
STAMP="blackbear-embedded.json"
BUDGET=1_500_000_000
MAXIMUM=3_900_000_000
MANIFEST={"format":"blackbear-native-v1","sample_rate":16000,"sample_count":102400,"hidden_size":1536,
          "vocab":114822,"eos_id":114690,"suffix_ids":[10,25044,13092,93,10,114659],
          "tasks":["asr_zh","asr_nan","asr_auto","asr_en","asr_ja","asr_hak","correct","qa_speech","describe"]}
CORE=("blackbear-native.json","barbet_mlx/config.json","barbet_mlx/tokenizer.json","barbet_mlx/model.safetensors")
OPTIONAL=("LICENSE","NOTICE")
HUGE_SUFFIXES=(".mlpackage", ".safetensors", ".wav", ".mp3", ".caf", ".zip",".candidate.json")
CANDIDATES=("barbet_mlx/quantization.json","blackbear-encoder-candidate.json")


def files_at(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"not a real directory: {root}")
    for entry in sorted(root.rglob("*")):
        if entry.is_symlink() or not (entry.is_dir() or entry.is_file()):
            raise ValueError(f"not a regular resource: {entry}")
        if entry.is_file():
            yield entry


def item_digest(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(4*1024*1024),b""): h.update(chunk)
        return h.hexdigest()


def payload(root):
    result=[]
    for f in files_at(root):
        rel=f.relative_to(root).as_posix()
        if rel==STAMP:
            continue
        if rel.startswith("BlackBearEncoder.mlmodelc/"):
            parts=Path(rel).parts[1:]
            if any(p.startswith(".") or p.endswith(HUGE_SUFFIXES) for p in parts):
                raise ValueError(f"unexpected compiled encoder resource: {rel}")
        elif rel not in (*CORE,*OPTIONAL):
            raise ValueError(f"unexpected embedded resource: {rel}")
        n=f.stat().st_size
        if not n: raise ValueError(f"empty embedded resource: {rel}")
        result.append(dict(path=rel,bytes=n,sha256=item_digest(f)))
    names={e["path"] for e in result}
    if not set(CORE)<=names or not any(p.startswith("BlackBearEncoder.mlmodelc/") for p in names):
        raise ValueError("embedded payload missing a required file")
    return result


def gitlike_id(entries):
    data=json.dumps(entries,ensure_ascii=True,separators=(",",":"),sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def validate(root, *, release=False, max_bytes=BUDGET):
    if not 0<max_bytes<=MAXIMUM:
        raise ValueError("model budget must be positive and leave space for the app")
    card=json.loads((root/STAMP).read_text())
    entries=payload(root)
    size=sum(e["bytes"] for e in entries)
    if (card.get("format")!="blackbear-embedded-v1" or size != card.get("model_bytes")
            or entries != card.get("files") or gitlike_id(entries) != card.get("fingerprint")):
        raise ValueError("embedded model inventory mismatch")
    if size>max_bytes:
        raise ValueError(f"model bytes {size:,} exceed budget {max_bytes:,}")
    if release and card.get("distribution_ready") is not True:
        raise ValueError("unqualified compression candidate cannot be used in Release")
    return card


def clone_or_copy(src,dst):
    if sys.platform=="darwin" and subprocess.run(["/bin/cp","-c",str(src),str(dst)],capture_output=True).returncode==0:
        return str(dst)
    return shutil.copyfile(src,dst)


def stage(source,out,compiled=None,max_bytes=BUDGET,dev_candidate=False):
    if out.exists() or out.is_symlink():
        raise ValueError("choose a new staging directory")
    # Enumerate first to reject symlinks and special files. Only whitelisted files are copied.
    for _ in files_at(source): pass
    source_card=json.loads((source/CORE[0]).read_text())
    if any(source_card.get(k)!=v for k,v in MANIFEST.items()) or not source_card.get("checkpoint"):
        raise ValueError("incompatible BlackBear manifest")
    for f in CORE:
        if not (source/f).is_file() or (source/f).stat().st_size<1:
            raise ValueError(f"missing payload: {f}")
    config=json.loads((source/"barbet_mlx/config.json").read_text())
    if config.get("asrx_mlx",{}).get("quantization",{}).get("bits") not in (4,8):
        raise ValueError("unknown Barbet weight format")
    quant=config["asrx_mlx"]["quantization"]
    candidate=any((source/n).exists() for n in CANDIDATES) or quant.get("mixed_bits") is True or quant["bits"]!=8
    if candidate and not dev_candidate:
        raise ValueError("unqualified compression: use --dev-candidate only for private Debug builds")
    if not (source/"LICENSE").is_file():
        raise ValueError("copy the original applicable LICENSE into the source model pack")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bb-stage-",dir=out.parent) as td:
        tmp=Path(td)
        if compiled is None:
            package=source/"BlackBearEncoder.mlpackage"
            if not (package/"Manifest.json").is_file():
                raise ValueError("missing Core ML encoder source")
            subprocess.run(["xcrun","--sdk","iphoneos","coremlc","compile",str(package),str(tmp)],check=True)
            match=list(tmp.glob("*.mlmodelc"))
            if len(match)!=1: raise ValueError("expected a single compiled Core ML encoder")
            compiled=match[0]
        for _ in files_at(compiled): pass
        dst=tmp/"bundle"
        dst.mkdir()
        for rel in (*CORE,*OPTIONAL):
            src=source/rel
            if not src.is_file(): continue
            required=dst/rel
            required.parent.mkdir(parents=True,exist_ok=True)
            clone_or_copy(src,required)
        shutil.copytree(compiled,dst/"BlackBearEncoder.mlmodelc",copy_function=clone_or_copy)
        entries=payload(dst)
        size=sum(e["bytes"] for e in entries)
        card=dict(format="blackbear-embedded-v1",checkpoint=source_card["checkpoint"],
                  fingerprint=gitlike_id(entries), distribution_ready=not candidate,
                  model_bytes=size, files=entries)
        (dst/STAMP).write_text(json.dumps(card,indent=2,ensure_ascii=False)+"\n")
        validate(dst,max_bytes=max_bytes)
        dst.rename(out)
    return card


def measure_ipa(ipa):
    with zipfile.ZipFile(ipa) as z:
        rows=[x for x in z.infolist() if not x.is_dir() and x.filename.startswith("Payload/")]
        stamps=[x for x in rows if x.filename.count("/") == 3 and x.filename.endswith("/"+FOLDER+"/"+STAMP)]
        if len(stamps)!=1: raise ValueError("expected a single embedded model in Payload")
        marker=stamps[0]
        prefix=marker.filename.removesuffix(STAMP)
        bundle=prefix.removesuffix(FOLDER+"/")
        card=json.loads(z.read(marker))
        embedded={x.filename.removeprefix(prefix):x for x in rows if x.filename.startswith(prefix) and x.filename!=marker.filename}
        if (card.get("format")!="blackbear-embedded-v1" or set(embedded)!={x["path"] for x in card["files"]}
                or len(embedded)!=sum(x.filename.startswith(prefix) and x.filename!=marker.filename for x in rows)
                or gitlike_id(card["files"])!=card.get("fingerprint")):
            raise ValueError("IPA embedded inventory mismatch")
        for entry in card["files"]:
            obj=embedded[entry["path"]]
            if obj.file_size!=entry["bytes"]: raise ValueError("IPA embedded resource length mismatch")
            h=hashlib.sha256()
            with z.open(obj) as stream:
                for chunk in iter(lambda:stream.read(4*1024*1024),b""): h.update(chunk)
            if h.hexdigest()!=entry["sha256"]: raise ValueError("IPA embedded file hash mismatch")
        for row in rows:
            if row.filename.startswith(prefix): continue
            parts=Path(row.filename).parts
            if watch_flash(parts): continue
            if any(x.endswith((".mlmodelc",".mlpackage",".safetensors")) for x in parts):
                raise ValueError("duplicate/misplaced model in IPA")
        return dict(ipa_bytes=ipa.stat().st_size,
                    app_bytes=sum(x.file_size for x in rows if x.filename.startswith(bundle)),
                    model_bytes=sum(x.file_size for x in embedded.values()),
                    compressed_model_entry_bytes=sum(x.compress_size for x in embedded.values()),
                    fingerprint=card["fingerprint"],distribution_ready=card["distribution_ready"],
                    note="This IPA is not the App Store per-device download size.")


def watch_flash(parts):
    """The embedded Apple Watch app's own Flash model (checked by verify_store_build.verify_watch), not a BlackBear copy."""
    parts=tuple(parts)
    for i in range(len(parts)-2):
        if parts[i]=="Watch" and parts[i+1].endswith(".app") and parts[i+2] in ("FlashWatch.mlmodelc","FlashFront.mlmodelc"):
            return True
    return False


def measure(app_or_archive):
    source=app_or_archive
    if source.suffix==".ipa": return measure_ipa(source)
    if source.suffix==".xcarchive":
        candidates=list((source/"Products/Applications").glob("*.app"))
        if len(candidates)!=1: raise ValueError("expected one app in the xcarchive")
        source=candidates[0]
    root=source/FOLDER
    # Development baseline may intentionally use a higher budget; report real bytes.
    card=validate(root,max_bytes=MAXIMUM)
    total=0
    for f in files_at(source):
        total+=f.stat().st_size
        if f.relative_to(source).as_posix().startswith(FOLDER+"/"): continue
        if watch_flash(f.relative_to(source).parts): continue
        if f.suffix in (".safetensors",".mlpackage") or any(x.endswith((".mlmodelc",".mlpackage")) for x in f.relative_to(source).parts):
            raise ValueError("duplicate/misplaced model outside BlackBearNative")
    return dict(app_bytes=total,model_bytes=card["model_bytes"],fingerprint=card["fingerprint"],
                distribution_ready=card["distribution_ready"],model_share=card["model_bytes"]/total)


def qualify(root, report, max_bytes=BUDGET):
    card=validate(root,max_bytes=max_bytes)
    q=json.loads(report.read_text())
    if (q.get("gate_pass") is not True or q.get("comparison_device_verified") is not True
            or q.get("candidate_fingerprint") != card["fingerprint"] or q.get("warm_samples",0)<20):
        raise ValueError("report did not qualify this exact bundle on a physical device")
    card["distribution_ready"]=True
    card["qualification_sha256"]=item_digest(report)
    p=root/(STAMP+".tmp")
    with p.open("x") as f: json.dump(card,f,indent=2,ensure_ascii=False); f.write("\n")
    p.replace(root/STAMP)
    return card


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    s=subs.add_parser("stage");s.add_argument("--source",required=True,type=Path);s.add_argument("--out",required=True,type=Path)
    s.add_argument("--compiled-encoder",type=Path);s.add_argument("--model-budget",type=int,default=BUDGET)
    s.add_argument("--dev-candidate",action="store_true")
    v=subs.add_parser("verify");v.add_argument("root",type=Path);v.add_argument("--model-budget",type=int,default=BUDGET)
    v.add_argument("--release",action="store_true")
    m=subs.add_parser("measure");m.add_argument("app",type=Path)
    q=subs.add_parser("qualify");q.add_argument("root",type=Path);q.add_argument("report",type=Path)
    q.add_argument("--model-budget",type=int,default=BUDGET)
    a=parser.parse_args()
    if a.command=="stage": result=stage(a.source,a.out,a.compiled_encoder,a.model_budget,a.dev_candidate)
    elif a.command=="verify": result=validate(a.root,release=a.release,max_bytes=a.model_budget)
    elif a.command=="qualify": result=qualify(a.root,a.report,a.model_budget)
    else: result=measure(a.app)
    print(json.dumps({k:v for k,v in result.items() if k!="files"},ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
