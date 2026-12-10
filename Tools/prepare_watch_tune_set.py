#!/usr/bin/env python3
"""Turn real recordings of Tests/watch_tune_prompts.tsv into the held-out set Tools/tune_watch_lm.py reads.

Two ways to record (any format afconvert reads: m4a, wav, caf, aiff, mov):
  --session FILE   one long recording, prompts read in order with a pause (about 1 s) between sentences;
                   repeat --session for several files, each continues where the previous one stopped.
  --clips DIR      one file per prompt, named by its id (w01.m4a, w02.wav, ...).

Writes OUT/<id>.wav (24 kHz mono 16-bit) and OUT/dev.tsv. Prompts found in the LM corpus are refused, and
a session whose pauses do not line up with the prompts is refused rather than silently mislabelled.
Uses only the standard library and macOS afconvert.
"""
import argparse
from array import array
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave

RATE = 24000
MAX_SECONDS = 10.24
FRAME = RATE // 50  # 20 ms


def normalize(text):
    return re.sub(r"[\s，。！？、；：,.!?;:「」『』\"']", "", text)


def read_prompts(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pid, text = line.split("\t")[:2]
            rows.append((pid.strip(), text.strip()))
    if len({pid for pid, _ in rows}) != len(rows):
        raise SystemExit("duplicate prompt ids")
    return rows


def corpus_lines(paths):
    lines = set()
    for p in paths:
        for f in sorted(p.glob("*.txt")) if p.is_dir() else [p]:
            lines.update(normalize(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip())
    return lines


def to_pcm(src, tmp):
    """Any audio afconvert reads -> 24 kHz mono int16 samples."""
    out = Path(tmp) / (src.stem + ".wav")
    subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE}", "-c", "1", str(src), str(out)],
                   check=True, capture_output=True)
    with wave.open(str(out)) as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{src}: conversion did not give 24 kHz mono 16-bit")
        samples = array("h", w.readframes(w.getnframes()))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def write_wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        data = array("h", samples)
        if sys.byteorder != "little":
            data.byteswap()
        w.writeframes(data.tobytes())


def frame_db(samples):
    out = []
    for i in range(0, len(samples) - FRAME + 1, FRAME):
        chunk = samples[i:i + FRAME]
        energy = sum(s * s for s in chunk) / FRAME
        out.append(10 * math.log10(energy / 32768 ** 2 + 1e-12))
    return out


def segments(samples, min_gap=0.6, min_speech=0.25, pad=0.15):
    """Speech regions separated by pauses of at least min_gap seconds, as (start, end) sample indices."""
    db = frame_db(samples)
    if not db:
        return []
    ordered = sorted(db)
    floor, peak = ordered[len(ordered) // 10], ordered[-1]
    threshold = max(floor + 12, peak - 45)
    voiced = [d > threshold for d in db]
    runs, start = [], None
    for i, v in enumerate(voiced + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i])
            start = None
    gap = round(min_gap * 50)
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    merged = [r for r in merged if (r[1] - r[0]) / 50 >= min_speech]
    out = []
    for i, (a, b) in enumerate(merged):
        lo = 0 if i == 0 else (merged[i - 1][1] + a) // 2
        hi = len(db) if i == len(merged) - 1 else (b + merged[i + 1][0]) // 2
        a, b = max(lo, a - round(pad * 50)), min(hi, b + round(pad * 50))
        out.append((a * FRAME, min(len(samples), b * FRAME)))
    return out


def check_rate(pid, text, seconds):
    """Characters per second far from normal speech usually means a skipped or merged sentence."""
    units = len(re.findall(r"[㐀-鿿]", text)) + len(re.findall(r"[A-Za-z]+", text)) * 2
    rate = units / max(seconds, 1e-3)
    return None if 1.5 <= rate <= 9 else f"{pid}: {seconds:.1f} s for {units} syllables ({rate:.1f}/s)"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    p.add_argument("--prompts", type=Path, default=root / "Tests/watch_tune_prompts.tsv")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--session", type=Path, action="append")
    src.add_argument("--clips", type=Path)
    p.add_argument("--start", help="first prompt id read in the first session (default: the first prompt)")
    p.add_argument("--corpus", type=Path, action="append",
                   help="LM corpus file or folder; prompts found in it are refused (default: .build/watch-work/corpus-cv)")
    p.add_argument("--min-gap", type=float, default=0.6, help="shortest pause between sentences, seconds")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        p.error("choose a new or empty output folder")

    prompts = read_prompts(a.prompts)
    corpus = a.corpus or [c for c in [root / ".build/watch-work/corpus-cv"] if c.exists()]
    seen = corpus_lines(corpus)
    leaked = [pid for pid, text in prompts if normalize(text) in seen]
    if leaked:
        p.error("prompts also in the LM corpus (not held out): " + ", ".join(leaked))

    pairs = []  # (id, text, samples)
    with tempfile.TemporaryDirectory() as tmp:
        if a.clips:
            files = {f.stem: f for f in a.clips.iterdir() if f.is_file() and not f.name.startswith(".")}
            for pid, text in prompts:
                if pid in files:
                    pairs.append((pid, text, to_pcm(files[pid], tmp)))
            unknown = sorted(set(files) - {pid for pid, _ in prompts})
            if unknown:
                print("ignored files without a prompt id: " + ", ".join(unknown), file=sys.stderr)
        else:
            ids = [pid for pid, _ in prompts]
            at = ids.index(a.start) if a.start else 0
            for session in a.session:
                samples = to_pcm(session, tmp)
                found = segments(samples, a.min_gap)
                if at + len(found) > len(prompts):
                    p.error(f"{session.name}: {len(found)} sentences found but only {len(prompts) - at} prompts left; "
                            "a cough or long pause may have split a sentence (try --min-gap 0.9)")
                for s, e in found:
                    pid, text = prompts[at]
                    pairs.append((pid, text, samples[s:e]))
                    at += 1
    if not pairs:
        p.error("no recordings matched the prompts")

    problems = []
    for pid, text, samples in pairs:
        seconds = len(samples) / RATE
        if not 0.3 <= seconds <= MAX_SECONDS:
            problems.append(f"{pid}: {seconds:.1f} s (must be 0.3 to {MAX_SECONDS} s)")
        elif (warning := check_rate(pid, text, seconds)):
            problems.append(warning)
    if problems:
        p.error("recordings do not line up with the prompts:\n  " + "\n  ".join(problems) +
                "\nRe-record the listed sentences, or for a session try a different --min-gap.")

    a.out.mkdir(parents=True, exist_ok=True)
    lines = []
    for pid, text, samples in pairs:
        write_wav(a.out / f"{pid}.wav", samples)
        lines.append(f"{pid}\t{text}")
        print(f"{pid}\t{len(samples) / RATE:4.1f} s\t{text}")
    (a.out / "dev.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(pairs)} clips in {a.out}. Listen to a few before tuning: a shifted session mislabels every clip after it.")


if __name__ == "__main__":
    main()
