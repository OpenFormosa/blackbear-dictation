"""Recordings of the tuning prompts become a labelled held-out set, or are refused when they do not line up."""
from array import array
import contextlib
import importlib.util
import io
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prep", ROOT / "Tools/prepare_watch_tune_set.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)
RATE = 24000


def audio(parts, seed=7):
    """parts: ("speech" | "pause", seconds). Speech is loud noise; pauses keep a quiet noise floor."""
    rng = random.Random(seed)
    out = array("h")
    for kind, seconds in parts:
        level = 8000 if kind == "speech" else 30
        out.extend(max(-32768, min(32767, int(rng.gauss(0, level)))) for _ in range(int(seconds * RATE)))
    return out


def save(path, samples, rate=RATE):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())


@unittest.skipUnless(shutil.which("afconvert"), "needs macOS afconvert")
class PrepareTuneSetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.prompts = self.dir / "prompts.tsv"
        self.prompts.write_text("a1\t今天天氣很好\na2\t記得買牛奶回家\na3\t下午開會\n", encoding="utf-8")
        self.empty_corpus = self.dir / "corpus.txt"
        self.empty_corpus.write_text("", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, *args):
        quiet = io.StringIO()
        with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            prep.main(["--prompts", str(self.prompts), "--corpus", str(self.empty_corpus), *args])

    def test_session_split_at_pauses(self):
        session = self.dir / "session.wav"
        save(session, audio([("pause", .8), ("speech", 1.6), ("pause", 1.0), ("speech", 2.0), ("pause", 1.2),
                             ("speech", 1.0), ("pause", .8)]))
        out = self.dir / "out"
        self.run_tool("--session", str(session), "--out", str(out))
        self.assertEqual((out / "dev.tsv").read_text(encoding="utf-8").splitlines(),
                         ["a1\t今天天氣很好", "a2\t記得買牛奶回家", "a3\t下午開會"])
        for pid, speech in (("a1", 1.6), ("a2", 2.0), ("a3", 1.0)):
            with wave.open(str(out / f"{pid}.wav")) as w:
                self.assertEqual((w.getframerate(), w.getnchannels()), (RATE, 1))
                self.assertAlmostEqual(w.getnframes() / RATE, speech + .3, delta=.12)

    def test_session_with_extra_sentence_is_refused(self):
        session = self.dir / "session.wav"
        parts = [("pause", .5)]
        for _ in range(4):
            parts += [("speech", 1.5), ("pause", 1.0)]
        save(session, audio(parts))
        with self.assertRaises(SystemExit):
            self.run_tool("--session", str(session), "--out", str(self.dir / "out"))
        self.assertFalse((self.dir / "out").exists())

    def test_skipped_sentence_caught_by_speaking_rate(self):
        # Two sentences read as one: a2's clip holds 7 s of speech for 7 syllables... and a1 is too short.
        session = self.dir / "session.wav"
        save(session, audio([("pause", .5), ("speech", .4), ("pause", 1.0), ("speech", 7.0), ("pause", 1.0),
                             ("speech", 1.0), ("pause", .5)]))
        with self.assertRaises(SystemExit):
            self.run_tool("--session", str(session), "--out", str(self.dir / "out"))

    def test_clips_by_id_and_resampled(self):
        clips = self.dir / "clips"
        clips.mkdir()
        save(clips / "a2.wav", audio([("pause", .2), ("speech", 1.8), ("pause", .2)]), rate=RATE)
        save(clips / "a3.wav", audio([("speech", 1.0)])[::2], rate=RATE // 2)
        save(clips / "notes.wav", audio([("speech", 1.0)]))
        out = self.dir / "out"
        self.run_tool("--clips", str(clips), "--out", str(out))
        self.assertEqual((out / "dev.tsv").read_text(encoding="utf-8").splitlines(),
                         ["a2\t記得買牛奶回家", "a3\t下午開會"])
        with wave.open(str(out / "a3.wav")) as w:
            self.assertEqual(w.getframerate(), RATE)

    def test_prompt_in_lm_corpus_is_refused(self):
        self.empty_corpus.write_text("記得買牛奶回家。\n", encoding="utf-8")
        clips = self.dir / "clips"
        clips.mkdir()
        save(clips / "a1.wav", audio([("speech", 1.5)]))
        with self.assertRaises(SystemExit):
            self.run_tool("--clips", str(clips), "--out", str(self.dir / "out"))

    def test_shipped_prompts_are_held_out_and_short(self):
        rows = prep.read_prompts(ROOT / "Tests/watch_tune_prompts.tsv")
        self.assertGreaterEqual(len(rows), 50)
        self.assertTrue(all(len(prep.normalize(text)) <= 20 for _, text in rows))
        corpus = ROOT / ".build/watch-work/corpus-cv"
        if corpus.exists():
            seen = prep.corpus_lines([corpus])
            self.assertFalse([pid for pid, text in rows if prep.normalize(text) in seen])


if __name__ == "__main__":
    unittest.main()
