"""The App Store archive check refuses a watch app that would not decode with the tuned CTC + 3-gram LM."""
import hashlib
import importlib.util
import json
from pathlib import Path
import plistlib
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
spec = importlib.util.spec_from_file_location("store", ROOT / "Tools/verify_store_build.py")
store = importlib.util.module_from_spec(spec)
spec.loader.exec_module(store)

PHONE = {"CFBundleIdentifier": "tw.example.blackbear", "CFBundleShortVersionString": "1.0.0",
         "CFBundleVersion": "18", "DTSDKName": "iphoneos27.0"}


def make_watch(app):
    w = app / "Watch/BlackBearWatch.app"
    (w / "FlashWatch.mlmodelc").mkdir(parents=True)
    (w / "FlashFront.mlmodelc").mkdir()
    (w / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": PHONE["CFBundleIdentifier"] + ".watchkitapp", "CFBundleShortVersionString": "1.0.0",
        "CFBundleVersion": "18", "WKCompanionAppBundleIdentifier": PHONE["CFBundleIdentifier"], "WKApplication": True,
        "NSMicrophoneUsageDescription": "在 Apple Watch 錄下短句", "DTSDKName": "watchos27.0",
        "CFBundleExecutable": "BlackBearWatch", "CFBundleDevelopmentRegion": "zh-Hant"}))
    (w / "zh-Hant.lproj").mkdir()
    (w / "PrivacyInfo.xcprivacy").write_bytes(plistlib.dumps({
        "NSPrivacyTracking": False, "NSPrivacyTrackingDomains": [], "NSPrivacyCollectedDataTypes": []}))
    for name in ("FlashVocabulary.json", "Flash-LICENSE.txt", "Flash-NOTICE.txt"):
        (w / name).write_text("x")
    (w / "FlashLM.bin").write_bytes(b"BBLM1-test")
    tok = "a" * 64
    (w / "FlashWatchManifest.json").write_text(json.dumps({
        "testOnly": False, "format": "flash-stream/1", "sampleRate": 24000, "chunkSamples": 15360,
        "neuralEngineShare": 0.998, "topK": 8, "tokenizerSHA256": tok,
        "checks": [{"speech": True, "sameText": True}]}))
    (w / "FlashLMManifest.json").write_text(json.dumps({
        "format": "BBLM/1", "order": 3, "testOnly": False, "tuned": True, "tokenizerSHA256": tok,
        "lmSHA256": hashlib.sha256(b"BBLM1-test").hexdigest(), "alpha": 0.8, "beta": 6.0}))
    return w


def edit(path, **changes):
    data = json.loads(path.read_text())
    data.update(changes)
    path.write_text(json.dumps(data))


class StoreWatchTests(unittest.TestCase):
    def check(self, app, required=True):
        return store.verify_watch(app, PHONE, check_signature=False, required=required)

    def test_release_watch_passes(self):
        with TemporaryDirectory() as d:
            make_watch(Path(d))
            result = self.check(Path(d))
            self.assertEqual(result["lm_alpha"], 0.8)
            self.assertEqual(result["bundle"], "tw.example.blackbear.watchkitapp")

    def test_missing_watch_only_allowed_when_not_required(self):
        with TemporaryDirectory() as d:
            self.assertIsNone(self.check(Path(d), required=False))
            with self.assertRaisesRegex(ValueError, "missing"):
                self.check(Path(d))

    def test_untuned_lm_only_when_accepted(self):
        with TemporaryDirectory() as d:
            make_watch(Path(d))
            edit(Path(d) / "Watch/BlackBearWatch.app/FlashLMManifest.json", tuned=False)
            result = store.verify_watch(Path(d), PHONE, check_signature=False, required=True, accept_untuned=True)
            self.assertFalse(result["lm_tuned"])
            edit(Path(d) / "Watch/BlackBearWatch.app/FlashLMManifest.json", testOnly=True)
            with self.assertRaisesRegex(ValueError, "LM"):
                store.verify_watch(Path(d), PHONE, check_signature=False, required=True, accept_untuned=True)

    def test_refuses_untuned_or_test_lm(self):
        for change in ({"tuned": False}, {"testOnly": True}, {"order": 2}, {"lmSHA256": "0" * 64},
                       {"tokenizerSHA256": "b" * 64}):
            with self.subTest(change=change), TemporaryDirectory() as d:
                w = make_watch(Path(d))
                edit(w / "FlashLMManifest.json", **change)
                with self.assertRaises(ValueError):
                    self.check(Path(d))

    def test_refuses_greedy_only_or_fixture_model(self):
        # Also the old 10.24 s full-window export (no streaming format) and an encoder kept off the Neural Engine.
        for change in ({"topK": 0}, {"testOnly": True}, {"checks": [{"speech": False, "sameText": True}]},
                       {"sampleRate": 16000}, {"format": None, "sampleLimit": 245760}, {"chunkSamples": 24000},
                       {"neuralEngineShare": 0.4}, {"neuralEngineShare": None}):
            with self.subTest(change=change), TemporaryDirectory() as d:
                w = make_watch(Path(d))
                edit(w / "FlashWatchManifest.json", **change)
                with self.assertRaises(ValueError):
                    self.check(Path(d))
        with TemporaryDirectory() as d:
            (make_watch(Path(d)) / "FlashFront.mlmodelc").rmdir()
            with self.assertRaisesRegex(ValueError, "FlashFront"):
                self.check(Path(d))
        with TemporaryDirectory() as d:
            (make_watch(Path(d)) / "TEST-ONLY").write_text("")
            with self.assertRaisesRegex(ValueError, "fixture"):
                self.check(Path(d))

    def test_refuses_version_companion_and_missing_license(self):
        cases = [("Info.plist", {"CFBundleVersion": "17"}), ("Info.plist", {"WKCompanionAppBundleIdentifier": "other"}),
                 ("Info.plist", {"DTSDKName": "watchos26.0"}), ("PrivacyInfo.xcprivacy", {"NSPrivacyTracking": True})]
        for name, change in cases:
            with self.subTest(change=change), TemporaryDirectory() as d:
                path = make_watch(Path(d)) / name
                data = plistlib.loads(path.read_bytes())
                data.update(change)
                path.write_bytes(plistlib.dumps(data))
                with self.assertRaises(ValueError):
                    self.check(Path(d))
        with TemporaryDirectory() as d:
            (make_watch(Path(d)) / "Flash-NOTICE.txt").unlink()
            with self.assertRaisesRegex(ValueError, "NOTICE"):
                self.check(Path(d))

    def test_refuses_english_fallback(self):
        # Without zh-Hant the watch shows English system text and dates next to Chinese labels.
        with TemporaryDirectory() as d:
            (make_watch(Path(d)) / "zh-Hant.lproj").rmdir()
            with self.assertRaisesRegex(ValueError, "zh-Hant"):
                self.check(Path(d))
        with TemporaryDirectory() as d:
            path = make_watch(Path(d)) / "Info.plist"
            data = plistlib.loads(path.read_bytes())
            data["CFBundleDevelopmentRegion"] = "en"
            path.write_bytes(plistlib.dumps(data))
            with self.assertRaisesRegex(ValueError, "zh-Hant"):
                self.check(Path(d))


if __name__ == "__main__":
    unittest.main()
