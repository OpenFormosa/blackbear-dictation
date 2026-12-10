import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("blackbear_tool", Path(__file__).resolve().parents[1] / "Tools" / "blackbear.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

class InterchangeTests(unittest.TestCase):
    def test_audio_identity_atomic_write_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "audio.wav"
            p.write_bytes(b"abc")
            e = tool.envelope(p, "nan", ["臺北"], [], [], [0, 1])
            self.assertEqual(e["audio_sha256"], hashlib.sha256(b"abc").hexdigest())
            self.assertEqual(e["replace_range"], [0, 1])
            output = p.with_suffix(".json")
            tool.save(output, e)
            self.assertEqual(json.loads(output.read_text()), e)
            with self.assertRaises(FileExistsError):
                tool.save(output, {"wrong": True})
            self.assertEqual(json.loads(output.read_text()), e)
            self.assertEqual(len(list(p.parent.iterdir())), 2)

    def test_malformed_model_json_retained_for_human_review(self):
        self.assertEqual(tool.parsed_text('{"transcript":"你好"}', True), ("你好", False))
        self.assertEqual(tool.parsed_text('{"fake":4}', True), ('{"fake":4}', True))
        self.assertEqual(tool.parsed_text("（沒有語音）", True), ("（沒有語音）", False))

    def test_window_boundaries(self):
        class Wave:
            size = 32000
            def __getitem__(self, s):
                return s.start, s.stop
        self.assertEqual(list(tool.windows(Wave(), .5, 3, 1)),
                         [(.5, 1.5, (8000, 24000)), (1.5, 2.0, (24000, 32000))])
        with self.assertRaises(ValueError):
            list(tool.windows(Wave(), 3, None, 1))

if __name__ == "__main__":
    unittest.main()
