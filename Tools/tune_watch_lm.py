#!/usr/bin/env python3
"""Tune the watch's CTC + 3-gram fusion weights on held-out speech, using the exact Core ML models the watch runs,
streamed 640 ms at a time as on the watch (Tools/flash_stream.py). --package is FlashWatch.mlpackage; FlashFront.mlpackage
must sit next to it (Tools/export_flash_watch.py --keep-package).

    python Tools/tune_watch_lm.py --package .build/WatchFlash/FlashWatch.mlpackage \
        --vocabulary .build/WatchFlash/FlashVocabulary.json --lm .build/WatchLM \
        --set dev.tsv --audio-dir clips/ [--write] [--parity-out Tests/fixtures/flash-beam.json]

dev.tsv: one clip per line, `id<TAB>reference text` (extra columns ignored); clips are <id>.wav, mono, any rate.
Reports character error rate (punctuation and spaces removed) for greedy CTC and for every
(alpha, beta) pair. --write stores the best pair in FlashLMManifest.json. Never tune on the LM's own training text.
"""
import argparse
import base64
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flash_stream as fs  # noqa: E402
import watch_lm as lm  # noqa: E402

RATE = fs.RATE


def edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def plain(text: str) -> str:
    return "".join("".join(lm.normalize(text)).split())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--vocabulary", type=Path, required=True)
    p.add_argument("--lm", type=Path, required=True)
    p.add_argument("--set", type=Path, required=True)
    p.add_argument("--audio-dir", type=Path, required=True)
    p.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0")
    p.add_argument("--betas", default="-1,0,0.5,1,1.5,2,3")
    p.add_argument("--beam", type=int, default=10)
    p.add_argument("--write", action="store_true")
    p.add_argument("--parity-out", type=Path, help="write clip scores + reference decodes for the Swift check")
    a = p.parse_args()

    import coremltools as ct
    import soundfile as sf
    from scipy.signal import resample_poly

    vocab = [base64.b64decode(t) for t in json.loads(a.vocabulary.read_text())]
    model = lm.TokenTrigram(a.lm / "FlashLM.bin")
    manifest_path = a.lm / "FlashLMManifest.json"
    manifest = json.loads(manifest_path.read_text())
    front_path = a.package.with_name("FlashFront.mlpackage")
    if not front_path.exists():
        p.error(f"{front_path} missing: export with --keep-package")
    front = ct.models.MLModel(str(front_path), compute_units=ct.ComputeUnit.CPU_ONLY)
    encoder = ct.models.MLModel(str(a.package), compute_units=ct.ComputeUnit.CPU_AND_NE)
    step = fs.coreml_step(front, encoder)

    def text(tokens):
        return bytes(b for t in tokens for b in vocab[t]).decode(errors="replace").strip()

    clips = []
    for line in a.set.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cid, ref = line.split("\t")[:2]
        y, sr = sf.read(a.audio_dir / f"{cid}.wav", dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != RATE:
            g = math.gcd(sr, RATE)
            y = resample_poly(y, RATE // g, sr // g).astype(np.float32)
        ids, logp, blank, _ = fs.stream(step, y)
        clips.append({"id": cid, "ref": plain(ref), "frames": len(ids), "frame_ids": ids[:, 0],
                      "ids": ids, "logp": logp, "blank": blank})
    chars = sum(len(c["ref"]) for c in clips)

    def cer(decode) -> float:
        return sum(edits(plain(text(decode(c))), c["ref"]) for c in clips) / max(chars, 1)

    greedy = cer(lambda c: lm.greedy(c["frame_ids"], c["frames"]))
    plain_beam = cer(lambda c: lm.beam_search(c["ids"], c["logp"], c["blank"], c["frames"], None, 0, 0, a.beam))
    grid = []
    for alpha in map(float, a.alphas.split(",")):
        for beta in map(float, a.betas.split(",")):
            score = cer(lambda c: lm.beam_search(c["ids"], c["logp"], c["blank"], c["frames"], model, alpha, beta, a.beam))
            grid.append((score, alpha, beta))
            print(f"alpha={alpha:<4} beta={beta:<4} CER={score:.4f}", flush=True)
    best = min(grid, key=lambda g: (g[0], abs(g[1] - 0.4), abs(g[2] - 1.0)))
    report = {"clips": len(clips), "characters": chars, "greedyCER": round(greedy, 4),
              "beamNoLMCER": round(plain_beam, 4), "bestCER": round(best[0], 4), "alpha": best[1], "beta": best[2],
              "beam": a.beam}
    print(json.dumps(report, indent=2))
    if a.write:
        manifest.update({"alpha": best[1], "beta": best[2], "beam": a.beam, "tuned": True,
                         "tuning": {**report, "set": a.set.name}})
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    if a.parity_out:
        settings = {"alpha": manifest["alpha"], "beta": manifest["beta"], "beam": manifest["beam"]}
        cases = []
        for c in clips[:6]:
            f = c["frames"]
            cases.append({"id": c["id"], "frames": f, "k": int(c["ids"].shape[1]),
                          "ids": c["ids"][:f].reshape(-1).tolist(),
                          "logp": [float(x) for x in c["logp"][:f].reshape(-1)],
                          "blank": [float(x) for x in c["blank"][:f]],
                          "plain": lm.beam_search(c["ids"], c["logp"], c["blank"], f, None, 0, 0, settings["beam"]),
                          "fused": lm.beam_search(c["ids"], c["logp"], c["blank"], f, model, settings["alpha"],
                                                  settings["beta"], settings["beam"])})
        probes = [[u, v, w] for u, v, w in [(-1, lm.BOS, 643), (lm.BOS, 643, 5027), (643, 5027, 1160),
                                            (5027, 1160, lm.EOS), (17, 4000, 8191), (-1, 4000, 1)]]
        a.parity_out.parent.mkdir(parents=True, exist_ok=True)
        a.parity_out.write_text(json.dumps({"settings": settings, "cases": cases,
                                            "scores": [[u, v, w, model.score(u, v, w)] for u, v, w in probes]}))


if __name__ == "__main__":
    main()
