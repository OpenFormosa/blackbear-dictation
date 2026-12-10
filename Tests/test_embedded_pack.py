"""Exercise the real release hook in a throwaway tree with synthetic weights."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("pack",ROOT/"Tools/package_embedded_model.py")
pack=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)


class Embedded(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory(prefix="BlackBear fixture ")
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.source=self.root/"legacy pack"
        (self.source/"barbet_mlx").mkdir(parents=True)
        self.precompiled=self.root/"encoder.mlmodelc"
        self.precompiled.mkdir()
        (self.precompiled/"coremldata.bin").write_bytes(b"compiler bytes"*256)
        (self.source/"blackbear-native.json").write_text(json.dumps({**pack.MANIFEST,"checkpoint":"blackbear-test"}))
        (self.source/"LICENSE").write_text("test license")
        (self.source/"barbet_mlx/config.json").write_text('{"asrx_mlx":{"quantization":{"bits":8}}}')
        (self.source/"barbet_mlx/tokenizer.json").write_text("{}")
        (self.source/"barbet_mlx/model.safetensors").write_bytes(bytes(range(256))*100)
        (self.source/"BlackBearEncoder.mlpackage").mkdir()
        (self.source/"BlackBearEncoder.mlpackage/Manifest.json").write_text("{}")
        (self.source/"sample.wav").write_bytes(b"fixture not for distribution")

    def test_bundle_nothing_extra_and_archive_proof(self):
        out=self.root/"stage"
        report=pack.stage(self.source,out,self.precompiled)
        self.assertEqual(len(report["fingerprint"]),64)
        self.assertFalse((out/"BlackBearEncoder.mlpackage").exists())
        self.assertFalse((out/"sample.wav").exists())
        actual=self.root/"products"
        environment={**os.environ,"CONFIGURATION":"Release","ACTION":"install",
                     "SRCROOT":str(ROOT),"TARGET_BUILD_DIR":str(actual),
                     "UNLOCALIZED_RESOURCES_FOLDER_PATH":"BlackBearLocal.app",
                     "BLACKBEAR_NATIVE_ENABLED":"YES","BLACKBEAR_EMBED_PACK":str(out)}
        subprocess.run(["bash",str(ROOT/"Tools/embed_bundle_model.sh")],check=True,env=environment,capture_output=True)
        app=actual/"BlackBearLocal.app"
        (app/"executable").write_bytes(b"app binary")
        result=pack.measure(app)
        self.assertEqual(report["model_bytes"],result["model_bytes"])
        self.assertGreater(result["app_bytes"],result["model_bytes"])
        ipa=self.root/"BlackBear.ipa"
        with zipfile.ZipFile(ipa,"w",zipfile.ZIP_DEFLATED) as z:
            for f in app.rglob("*"):
                if f.is_file(): z.write(f,"Payload/BlackBearLocal.app/"+f.relative_to(app).as_posix())
        bytes_report=pack.measure(ipa)
        self.assertEqual(bytes_report["model_bytes"],result["model_bytes"])
        self.assertLess(bytes_report["compressed_model_entry_bytes"],result["model_bytes"])
        self.assertEqual(bytes_report["fingerprint"],report["fingerprint"])
        other=app/"Elsewhere.mlmodelc"
        other.mkdir()
        (other/"compiled.bin").write_bytes(b"copy")
        with self.assertRaisesRegex(ValueError,"duplicate"):
            pack.measure(app)
        missing_env={**environment,"BLACKBEAR_EMBED_PACK":""}
        failed=subprocess.run(["bash",str(ROOT/"Tools/embed_bundle_model.sh")],env=missing_env,capture_output=True)
        self.assertNotEqual(failed.returncode,0)
        self.assertIn(b"requires BLACKBEAR_EMBED_PACK",failed.stderr)

    def test_tampered_preflight(self):
        out=self.root/"stage"
        pack.stage(self.source,out,self.precompiled)
        with self.assertRaisesRegex(ValueError,"exceed budget"):
            pack.validate(out,max_bytes=100)
        (out/"barbet_mlx/model.safetensors").write_bytes(b"x"*25600)
        with self.assertRaisesRegex(ValueError,"inventory mismatch"):
            pack.validate(out)

    def test_experimental_release_gate(self):
        (self.source/"barbet_mlx/quantization.json").write_text("{}")
        ds=self.root/"candidate"
        with self.assertRaises(ValueError): pack.stage(self.source,ds,self.precompiled)
        candidate=pack.stage(self.source,ds,self.precompiled,dev_candidate=True)
        with self.assertRaisesRegex(ValueError,"unqualified"): pack.validate(ds,release=True)
        gate=self.root/"gate.json"
        q=dict(gate_pass=True,comparison_device_verified=True,warm_samples=20,candidate_fingerprint="wrong")
        gate.write_text(json.dumps(q))
        with self.assertRaises(ValueError): pack.qualify(ds,gate)
        q["candidate_fingerprint"]=candidate["fingerprint"]
        q["comparison_device_verified"]=False
        gate.write_text(json.dumps(q))
        with self.assertRaises(ValueError): pack.qualify(ds,gate)
        q["comparison_device_verified"]=True
        gate.write_text(json.dumps(q))
        pack.qualify(ds,gate)
        self.assertTrue(pack.validate(ds,release=True)["distribution_ready"])

    def test_missing_license_and_symlink(self):
        (self.source/"LICENSE").unlink()
        with self.assertRaisesRegex(ValueError,"LICENSE"): pack.stage(self.source,self.root/"first",self.precompiled)
        (self.source/"LICENSE").symlink_to(self.precompiled/"coremldata.bin")
        with self.assertRaisesRegex(ValueError,"regular resource"): pack.stage(self.source,self.root/"second",self.precompiled)


if __name__=="__main__":
    unittest.main()
