#!/usr/bin/env python3
"""Make an experimental BlackBear MLX mixed-precision package without loading MLX.

Only groupwise affine quantization is used. Existing MLX integer tensors outside
the chosen FFN projections are copied byte-for-byte. Keep original ASRX intact.
"""
import argparse
import hashlib
import json
import math
import mmap
import re
import shutil
import struct
from pathlib import Path
import numpy as np

DTYPES = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "U32": "<u4"}
FFN = re.compile(r"layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)\.weight\Z")


def unique_object(pairs):
    obj = {}
    for k,v in pairs:
        if k in obj:
            raise ValueError(f"duplicate key: {k}")
        obj[k] = v
    return obj


class Tensors:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as stream:
            n, = struct.unpack("<Q", stream.read(8))
            if not 0 < n < 16 * 1024 * 1024:
                raise ValueError("unsafe safetensors header size")
            self.start = 8+n
            self.entries = json.loads(stream.read(n), object_pairs_hook=unique_object)
        expected = 0
        for k,v in sorted(self.entries.items(), key=lambda kv: kv[1].get("data_offsets",[0])[0]):
            if k == "__metadata__":
                continue
            shape = v["shape"]
            a, b = v["data_offsets"]
            if not all(type(d) is int and d >= 0 for d in shape):
                raise ValueError("invalid tensor shape")
            width = {"F64":8,"F32":4,"F16":2,"BF16":2,"U32":4,"I32":4,"I64":8,"U8":1,"I8":1,"BOOL":1}.get(v["dtype"])
            if width is None or a != expected or b-a != width*math.prod(shape):
                raise ValueError(f"invalid tensor layout: {k}")
            expected = b
        if path.stat().st_size != self.start+expected:
            raise ValueError("unexpected payload length")

    def array(self, mapped, key):
        entry = self.entries[key]
        return np.ndarray(entry["shape"], dtype=DTYPES[entry["dtype"]], buffer=mapped,
                          offset=self.start+entry["data_offsets"][0])

    def floats(self, mapped, key, rows):
        a = self.array(mapped,key)[rows]
        if self.entries[key]["dtype"] == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)


def pack_affine(rows, bits, group):
    if rows.ndim != 2 or rows.shape[1] % group or group % (32//bits):
        raise ValueError("unaligned MLX row")
    x = rows.astype(np.float32, copy=False).reshape(rows.shape[0],-1,group)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite weights")
    levels = (1<<bits)-1
    lo, hi = x.min(axis=-1),x.max(axis=-1)
    scale = (hi-lo)/levels
    # Positive uniform bins, with constant groups represented exactly by bias.
    q = np.rint((x-lo[...,None])/np.where(scale>0,scale,1)[...,None]).clip(0,levels).astype(np.uint32)
    q = q.reshape(rows.shape[0],-1,32//bits)
    packed = np.bitwise_or.reduce(q << (np.arange(32//bits,dtype=np.uint32)*bits),axis=-1)
    return packed,scale,lo


def unpack_affine(packed, scale, bias, bits, group):
    nrows, ncol = packed.shape[0], packed.shape[1]*(32//bits)
    if ncol != scale.shape[1]*group or scale.shape != bias.shape or scale.shape[0] != nrows:
        raise ValueError("invalid packed affine metadata")
    q = (packed[...,None] >> (np.arange(32//bits,dtype=np.uint32)*bits)) & ((1<<bits)-1)
    return (q.reshape(nrows,-1,group)*scale[...,None]+bias[...,None]).astype(np.float32).reshape(nrows,ncol)


def cast_parameters(x, dtype):
    if dtype == "BF16":
        v = np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
        return ((v + np.uint32(0x7FFF) + ((v >> 16) & 1)) >> 16).astype("<u2")
    return x.astype(DTYPES[dtype])


def requantize(folder, out, quantize_head=False, rows_per_chunk=128, float_reference=None):
    if not 1 <= rows_per_chunk <= 2048:
        raise ValueError("rows-per-chunk out of range")
    cfg = json.loads((folder/"config.json").read_text(),object_pairs_hook=unique_object)
    native = cfg["asrx_mlx"]
    base = native["quantization"]
    group = base["group_size"]
    if base["bits"] != 8 or base["mode"] != "affine" or group not in (32,64,128) or base.get("mixed_bits",False):
        raise ValueError("use the original uniform int8 affine ASRX as input")
    dtype = {"bfloat16":"BF16","float16":"F16","float32":"F32"}[native["dtype"]]
    src = Tensors(folder/"model.safetensors")
    reference = Tensors(float_reference) if float_reference is not None else None
    targets = {}
    for key,v in src.entries.items():
        if FFN.fullmatch(key) and v["dtype"] == "U32":
            targets[key] = 4
    if len(targets) != cfg["num_hidden_layers"]*3:
        raise ValueError("expected exactly three packed FFN projections per layer")
    if quantize_head:
        if src.entries["embed_tokens.weight"]["dtype"] not in ("BF16","F16","F32"):
            raise ValueError("expected dense tied embeddings")
        targets["embed_tokens.weight"] = 8

    changed = {}
    for key,bits in targets.items():
        v = src.entries[key]
        nrow,width = v["shape"]
        prefix = key[:-7]
        if v["dtype"] == "U32":
            width *= 4
            for suffix in (".scales",".biases"):
                g = src.entries[prefix+suffix]
                if g["dtype"] not in ("BF16","F16","F32") or g["shape"] != [nrow,width//group]:
                    raise ValueError(f"invalid input affine coefficients for {key}")
            if reference is not None and (key not in reference.entries or reference.entries[key]["shape"] != [nrow,width]
                                          or reference.entries[key]["dtype"] not in ("BF16","F16","F32")):
                raise ValueError(f"expected matching full-precision reference matrix for {key}")
        if width % group:
            raise ValueError(f"unaligned data: {key}")
        changed[key] = ("U32",[nrow,width//(32//bits)])
        for suffix in (".scales",".biases"):
            changed[prefix+suffix] = (dtype,[nrow,width//group])

    header = {}
    offset = 0
    items = sorted((set(src.entries)|set(changed))-{"__metadata__"})
    for key in items:
        if key in changed:
            ty, shape = changed[key]
            size = np.dtype(DTYPES[ty]).itemsize*math.prod(shape)
        else:
            ty, shape = src.entries[key]["dtype"],src.entries[key]["shape"]
            a,b = src.entries[key]["data_offsets"]
            size = b-a
        header[key] = {"dtype":ty,"shape":shape,"data_offsets":[offset,offset+size]}
        offset += size
    if "__metadata__" in src.entries:
        header["__metadata__"] = src.entries["__metadata__"]
    serialized = json.dumps(header,separators=(",",":")).encode()
    serialized += b" "*((-len(serialized)) % 8)
    dest = out/"model.safetensors"
    out.mkdir(exist_ok=False)
    try:
        for f in ("tokenizer.json",):
            shutil.copy2(folder/f,out/f)
        with (folder/"model.safetensors").open("rb") as stream, dest.open("w+b") as target:
            target.write(struct.pack("<Q",len(serialized))+serialized)
            target.truncate(8+len(serialized)+offset)
            base_pos = 8+len(serialized)
            with mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as mm:
                with (float_reference.open("rb") if reference else open("/dev/null","rb")) as raw:
                    full = mmap.mmap(raw.fileno(),0,access=mmap.ACCESS_READ) if reference else None
                    try:
                        for key in items:
                            if key in changed:
                                continue
                            a,b=src.entries[key]["data_offsets"]
                            target.seek(base_pos+header[key]["data_offsets"][0])
                            for i in range(a,b,8*1024*1024):
                                target.write(mm[src.start+i:src.start+min(i+8*1024*1024,b)])
                        for key,bits in sorted(targets.items()):
                            nrow = src.entries[key]["shape"][0]
                            prefix = key[:-7]
                            for start in range(0,nrow,rows_per_chunk):
                                rows = slice(start,min(nrow,start+rows_per_chunk))
                                if src.entries[key]["dtype"] != "U32":
                                    w = src.floats(mm,key,rows)
                                elif reference is not None:
                                    w = reference.floats(full,key,rows)
                                else:
                                    w = unpack_affine(src.array(mm,key)[rows],
                                                      src.floats(mm,prefix+".scales",rows),
                                                      src.floats(mm,prefix+".biases",rows),8,group)
                                packed,s,b = pack_affine(w,bits,group)
                                for name,arr in ((key,packed.astype("<u4",copy=False)),
                                    (prefix+".scales",cast_parameters(s,dtype)),(prefix+".biases",cast_parameters(b,dtype))):
                                    stride = arr.shape[1]*arr.dtype.itemsize
                                    target.seek(base_pos+header[name]["data_offsets"][0]+start*stride)
                                    target.write(arr.tobytes())
                    finally:
                        if full is not None:
                            full.close()
        base["mixed_bits"] = True
        (out/"config.json").write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+"\n")
        pack = {"quality": "candidate", "profile": "ffn-w4-" + ("tied-w8" if quantize_head else "tied-dense"),
                "source": "float-reference" if reference else "ASRX-int8-requantized",
                "group_size":group,"bytes_before":src.path.stat().st_size,"bytes_after":dest.stat().st_size,
                "reencoded_tensors":len(targets), "sha256":digest(dest)}
        (out/"quantization.json").write_text(json.dumps(pack,indent=2)+"\n")
        return pack
    except BaseException:
        shutil.rmtree(out)
        raise


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--float-reference",type=Path,help="Optional trusted full-precision decoder tensors under the same keys")
    p.add_argument("--quantize-tied-head",action="store_true",help="Experimental: int8 tied embedding and output projection")
    p.add_argument("--rows-per-chunk",type=int,default=128)
    a = p.parse_args()
    print(json.dumps(requantize(a.input,a.out,a.quantize_tied_head,a.rows_per_chunk,a.float_reference),ensure_ascii=False))


if __name__ == "__main__":
    main()
