import hashlib
import importlib.util
import json
import mmap
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

def tool(name):
    p=Path(__file__).resolve().parents[1]/"Tools"/(name+".py")
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

quant=tool("quantize_native_decoder")
release=tool("prepare_phone_download")
pace=tool("compare_phone_benchmark")

def save_tensors(path, arrays):
    header={}
    buf=bytearray()
    for key,(kind,data) in arrays.items():
        raw=data.tobytes()
        header[key]={"dtype":kind,"shape":list(data.shape),"data_offsets":[len(buf),len(buf)+len(raw)]}
        buf.extend(raw)
    h=json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q",len(h))+h+buf)

class Quantization(unittest.TestCase):
    def test_roundtrip_low_nibble_and_affine(self):
        for bits in [4,8]:
            x=(np.arange(128,dtype=np.float32) % (1<<bits)-4).reshape(2,64)
            if bits==8:
                x=x*2-0.125
            w,s,b=quant.pack_affine(x,bits,32)
            self.assertEqual(w.dtype,np.uint32)
            y=quant.unpack_affine(w,s,b,bits,32)
            self.assertLessEqual(float(np.max(np.abs(x-y))),float(s.max()/2)+1e-4)
        v=np.tile(np.arange(16,dtype=np.float32),2).reshape(1,32)
        w,_,_=quant.pack_affine(v,4,32)
        self.assertEqual(w.tolist(),[[0x76543210,0xfedcba98,0x76543210,0xfedcba98]])
        v.fill(0.125)
        w,s,b=quant.pack_affine(v,4,32)
        self.assertTrue(np.array_equal(quant.unpack_affine(w,s,b,4,32),v))

    def test_pack_preserves_non_targets_and_ties(self):
        with TemporaryDirectory() as d:
            root=Path(d); src=root/"base"; src.mkdir()
            cfg={"num_hidden_layers":1,"asrx_mlx":{"dtype":"float16","quantization":{"bits":8,"group_size":32,"mode":"affine"}}}
            (src/"config.json").write_text(json.dumps(cfg)); (src/"tokenizer.json").write_text("{}")
            rng=np.random.default_rng(2026)
            ffn=rng.normal(size=(256,128)).astype(np.float32)
            embedding=rng.normal(size=(128,128)).astype("<f2")
            unchanged=np.arange(32,dtype="<f4")
            entries={"norm.weight":("F32",unchanged),"embed_tokens.weight":("F16",embedding)}
            for p in ("gate_proj","up_proj","down_proj"):
                w,s,b=quant.pack_affine(ffn,8,32)
                k="layers.0.mlp."+p
                entries[k+".weight"]=("U32",w.astype("<u4"))
                entries[k+".scales"]=("F16",s.astype("<f2"))
                entries[k+".biases"]=("F16",b.astype("<f2"))
            save_tensors(src/"model.safetensors",entries)
            out=root/"mixed"
            report=quant.requantize(src,out,True,29)
            self.assertLess(report["bytes_after"],report["bytes_before"])
            # This only compares the file sizes of the small artificial fixture.
            self.assertGreater(1-report["bytes_after"]/report["bytes_before"],0.30)
            self.assertEqual(report["reencoded_tensors"],4)
            self.assertEqual(report["sha256"],quant.digest(out/"model.safetensors"))
            t=quant.Tensors(out/"model.safetensors")
            self.assertEqual(t.entries["layers.0.mlp.up_proj.weight"]["shape"],[256,16])
            self.assertEqual(t.entries["embed_tokens.weight"]["shape"],[128,32])
            with t.path.open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
                np.testing.assert_array_equal(t.floats(mm,"norm.weight",slice(None)),unchanged)
                h=quant.unpack_affine(t.array(mm,"embed_tokens.weight").copy(),t.floats(mm,"embed_tokens.scales",slice(None)),
                                      t.floats(mm,"embed_tokens.biases",slice(None)),8,32)
                self.assertLess(float(np.max(np.abs(h-embedding))),0.025)

class DownloadManifest(unittest.TestCase):
    def test_signed_catalogue_shards_reassemble(self):
        with TemporaryDirectory() as d:
            base=Path(d); m=base/"pack"
            (m/"BlackBearEncoder.mlpackage").mkdir(parents=True)
            (m/"barbet_mlx").mkdir()
            for name in ("blackbear-native.json","BlackBearEncoder.mlpackage/Manifest.json",
                         "barbet_mlx/model.safetensors","barbet_mlx/config.json","barbet_mlx/tokenizer.json"):
                (m/name).write_bytes(b"a"*1048593 if name.endswith(".safetensors") else b"{}")
            out=base/"release"
            r=release.prepare(m,out,"https://example.com/test/v05","internal-test",mib=1)
            for item in r["files"]:
                data=b""
                for shard in item["shards"]:
                    piece=(out/"shards"/shard["name"]).read_bytes()
                    self.assertEqual(hashlib.sha256(piece).hexdigest(),shard["sha256"])
                    data+=piece
                self.assertEqual(data,(m/item["path"]).read_bytes())
                self.assertEqual(hashlib.sha256(data).hexdigest(),item["sha256"])
            self.assertEqual(max(len(f["shards"]) for f in r["files"]),2)
            (m/"barbet_mlx/quantization.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"candidate"):
                release.prepare(m,base/"blocked","https://example.com/test/v05","internal-test",mib=1)
            with self.assertRaises(ValueError):
                release.prepare(m,base/"bad","http://example.com/test","internal-test",mib=1)

class Benchmark(unittest.TestCase):
    def test_quality_gates_detect_dimensions(self):
        fixture={"id":"base","complete":True,"rows":[]}
        trial={"id":"trial","complete":True,"rows":[]}
        for i in range(3):
            for name,ref in [("zh/a","臺北車站"),("nan/a","我來自臺灣"),("strict/keyword","沒有")]:
                def row(got,t):
                    return dict(id=name,expected=ref,audioSeconds=3,repetition=i,thermal=0,
                                timing=dict(text=got,loadSeconds=0,wallSeconds=t,firstTokenSeconds=t/2,
                                            acousticSeconds=t/3,prefillSeconds=t/4))
                fixture["rows"].append(row(ref,0.9))
                trial["rows"].append(row(ref,0.8))
        self.assertTrue(pace.compare(fixture,trial,min_warm=6)["gate_pass"])
        trial["rows"][5]["timing"]["text"]="有"
        self.assertFalse(pace.compare(fixture,trial,min_warm=6)["gate_pass"])
        trial["complete"]=False
        with self.assertRaises(ValueError):
            pace.compare(fixture,trial,min_warm=6)

if __name__=="__main__":
    unittest.main()
