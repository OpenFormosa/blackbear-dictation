import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
import watch_lm as lm  # noqa: E402

SENTENCES = [[5, 6, 7], [5, 6, 8], [5, 9], [6, 7, 7, 5], [10], [5, 6, 7, 11], [12, 6, 7], [5, 6, 7]] * 3 + [[13, 14]]


class WatchLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.models = {}
        for name, prune in {"full": (1, 1), "pruned": (2, 3)}.items():
            est = lm.estimate([np.asarray(s) for s in SENTENCES], *prune)
            path = Path(cls.dir.name) / f"{name}.bin"
            lm.write_binary(est, path)
            cls.models[name] = lm.TokenTrigram(path)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_every_context_is_a_distribution(self):
        words = [w for w in range(1, lm.TOKENS)] + [lm.EOS]
        for name, model in self.models.items():
            for u, v in [(-1, lm.BOS), (lm.BOS, 5), (5, 6), (6, 7), (9, 9), (14, 13), (-1, 4000)]:
                total = sum(math.exp(model.score(u, v, w)) for w in words)
                self.assertAlmostEqual(total, 1.0, delta=3e-3, msg=f"{name} context {(u, v)}")

    def test_seen_continuations_beat_unseen(self):
        model = self.models["full"]
        self.assertGreater(model.score(5, 6, 7), model.score(5, 6, 9))
        self.assertGreater(model.score(-1, lm.BOS, 5), model.score(-1, lm.BOS, 14))
        self.assertGreater(model.score(6, 7, lm.EOS), model.score(6, 7, 13))

    def test_normalize_matches_ctc_targets(self):
        self.assertEqual(lm.normalize("今天，天氣「很好」。我們 去 公館！OK, fine"),
                         ["今天天氣很好", "我們去公館", "OK fine"])
        self.assertEqual(lm.normalize("ＡＢＣ　１２３"), ["ABC 123"])

    def test_beam_without_lm_matches_greedy(self):
        rng = np.random.default_rng(7)
        frames, k = 60, 4
        logits = rng.uniform(-1, 1, size=(frames, 20))
        logits[np.arange(frames), rng.integers(0, 20, frames)] += 6   # one dominant label per frame
        logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        ids = np.argsort(-logp, axis=1)[:, :k]
        top = np.take_along_axis(logp, ids, 1)
        out = lm.beam_search(ids, top, logp[:, 0], frames, None, 0.0, 0.0, beam=1, blank_skip=0.0)
        self.assertEqual(out, lm.greedy(ids[:, 0], frames))

    def test_lm_moves_ambiguous_frame_to_likely_token(self):
        # Frame 2 is a near tie between 7 (follows "5 6" in the corpus) and 9 (never after "5 6").
        model = self.models["full"]
        frames = 5
        ids = np.array([[5, 0, 6, 7], [0, 5, 6, 7], [6, 0, 7, 9], [9, 7, 0, 6], [0, 7, 9, 6]])
        lp = np.log(np.array([[.9, .05, .03, .02], [.9, .05, .03, .02], [.9, .05, .03, .02],
                              [.5, .45, .03, .02], [.9, .05, .03, .02]]))
        blank = np.array([lp[t][list(ids[t]).index(0)] for t in range(frames)])
        plain = lm.beam_search(ids, lp, blank, frames, None, 0, 0, beam=8, blank_skip=0.0)
        fused = lm.beam_search(ids, lp, blank, frames, model, 1.0, 0.5, beam=8, blank_skip=0.0)
        self.assertEqual(plain, [5, 6, 9])
        self.assertEqual(fused, [5, 6, 7])


if __name__ == "__main__":
    unittest.main()
