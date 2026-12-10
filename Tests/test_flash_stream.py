"""The watch's streaming schedule (Tools/flash_stream.py) reproduces Flash's original full-clip frame plan.

`reference_plan` is an independent port of blackbear_flash.model.frame_plan + attention_geometry for 24 kHz audio.
Every step of every stream must give each emitted frame exactly the keys, and key distances, that the full clip gives
it, whether or not the recording has ended yet: that is what makes the streamed frames final.
"""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import flash_stream as fs  # noqa: E402


def reference_plan(n):
    """(ends, allowed[q, k], distance[q, k]) of the encoder frames of an n-sample clip, as the original model has them."""
    win, hop, step = 600, 240, 15360
    n_full = max(0, (n - win) // hop + 1)
    n_frames = n_full + 1 if n > 0 else 0
    k = np.arange(n_frames)
    start = k * hop
    end = np.minimum(start + win, n)
    complete = (end - start) == win
    regular = complete & (end <= (n // step) * step)
    chunk = np.where(regular, -(-end // step), n // step + 1)
    end, chunk = end[::2], chunk[::2]
    allowed = (chunk[None, :] <= chunk[:, None]) & (end[None, :] >= end[:, None] - 61440)
    distance = np.where(allowed, np.abs(end[:, None] - end[None, :]), 0)
    return end, allowed, distance


class StreamGeometryTests(unittest.TestCase):
    LENGTHS = [1, 599, 600, 700, 2400, 15000, 15239, 15240, 15359, 15360, 15361, 30719, 30720, 45959, 46000, 61439,
               61440, 76800, 92039, 100000, 245760, 300000] + list(np.random.default_rng(5).integers(1, 400000, 40))

    def test_every_step_matches_the_full_clip(self):
        for raw in self.LENGTHS:
            n = fs.usable(int(raw))
            end, allowed, distance = reference_plan(n)
            frames = len(end)
            self.assertEqual(frames, fs.frame_count(n))
            seen = []
            last = fs.steps(n) - 1
            for s in range(last + 1):
                g = fs.geometry(s, n if s == last else None)
                q = 32 * s - 1 + np.arange(fs.FRAMES)
                keys = 32 * s - 1 - fs.LEFT + np.arange(fs.KEYS)
                valid_q = (q >= 0) & (q < frames)
                np.testing.assert_array_equal(g["frame_valid"].reshape(-1) == 1, valid_q, f"n={n} step={s}")
                mask = g["attn_mask"].reshape(fs.KEYS, fs.FRAMES) == 0
                delta = np.rint(g["attn_delta"].reshape(fs.KEYS, fs.FRAMES).astype(np.float64) * fs.RATE)
                for j in np.nonzero(valid_q)[0]:
                    f = q[j]
                    seen.append(f)
                    # Nothing the full clip lets this frame see lies outside the step's 160-key window ...
                    outside = np.ones(frames, bool)
                    inside = keys[(keys >= 0) & (keys < frames)]
                    outside[inside] = False
                    self.assertFalse(allowed[f, outside].any(), f"n={n} frame={f} needs a key outside the window")
                    # ... and inside it, the same keys at the same distances.
                    m = np.nonzero((keys >= 0) & (keys < frames))[0]
                    np.testing.assert_array_equal(mask[m, j], allowed[f, keys[m]], f"n={n} step={s} frame={f}")
                    np.testing.assert_array_equal(delta[m, j], distance[f, keys[m]], f"n={n} step={s} frame={f}")
            self.assertEqual(seen, list(range(frames)), f"n={n}: every frame exactly once, in order")

    def test_usable_drops_at_most_5ms_and_only_the_tail(self):
        for n in range(0, 4 * fs.CHUNK, 37):
            u = fs.usable(n)
            self.assertLessEqual(n - u, 120)
            self.assertEqual(u // fs.CHUNK, n // fs.CHUNK)
            if u:
                self.assertLessEqual(fs.frame_count(u) - 1, 32 * (fs.steps(u) - 1) + 30)

    def test_swift_fixture_is_current(self):
        stored = json.loads((ROOT / "Tests/flash_stream_geometry.json").read_text())
        self.assertEqual(stored, fs.geometry_fixture(),
                         "regenerate: python3 Tools/flash_stream.py --write-fixture Tests/flash_stream_geometry.json")


if __name__ == "__main__":
    unittest.main()
