#!/usr/bin/env python3
"""Build the token 3-gram LM that the Apple Watch decoder fuses with BlackBear Flash CTC.

    python Tools/build_watch_lm.py --tokenizer /path/flash/tokenizer.json \
        --corpus zh_tw_sentences.txt [--corpus more.jsonl --jsonl-field text] \
        --corpus-note "source and licence of the text" --out .build/WatchLM

Writes FlashLM.bin (see Tools/watch_lm.py for the layout) and FlashLMManifest.json. The manifest carries the
fusion weights the watch uses (alpha, beta, beam); set them with Tools/tune_watch_lm.py on held-out speech, not by
hand. --test-only marks a development LM; Tools/embed_watch_flash.sh refuses to put it in a Release build.
"""
import argparse
import json
import math
import random
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watch_lm as lm  # noqa: E402


def perplexity(model: lm.TokenTrigram, sentences) -> float:
    total, count = 0.0, 0
    for s in sentences:
        u, v = -1, lm.BOS
        for w in list(map(int, s)) + [lm.EOS]:
            total += model.score(u, v, w)
            count += 1
            u, v = v, w
    return math.exp(-total / max(count, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", type=Path, required=True, help="Flash tokenizer.json (CTC vocabulary)")
    p.add_argument("--corpus", type=Path, action="append", required=True)
    p.add_argument("--jsonl-field", help="read this (dotted) field from JSON lines instead of plain text")
    p.add_argument("--corpus-note", default="", help="where the text comes from and under which licence")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prune2", type=int, default=1, help="keep bigrams seen at least this often")
    p.add_argument("--prune3", type=int, default=1, help="keep trigrams seen at least this often")
    p.add_argument("--alpha", type=float, default=0.4)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--beam", type=int, default=10)
    p.add_argument("--dev-fraction", type=float, default=0.02, help="held-out sentences for the perplexity report")
    p.add_argument("--max-mb", type=float, default=24.0)
    p.add_argument("--arpa", action="store_true", help="also write FlashLM.arpa for inspection")
    p.add_argument("--test-only", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new output directory")
    if not a.test_only and not a.corpus_note.strip():
        p.error("--corpus-note is required for an LM meant for release")

    lines = lm.read_corpus(a.corpus, a.jsonl_field)
    sentences = lm.encode(lines, a.tokenizer)
    if len(sentences) < 20:
        p.error("corpus too small: fewer than 20 usable sentences")
    rng = random.Random(3)
    order = list(range(len(sentences)))
    rng.shuffle(order)
    n_dev = max(1, int(len(sentences) * a.dev_fraction)) if a.dev_fraction > 0 else 0
    dev = [sentences[i] for i in order[:n_dev]]
    train = [sentences[i] for i in order[n_dev:]]
    est = lm.estimate(train, a.prune2, a.prune3)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as stage:
        stage = Path(stage)
        lm.write_binary(est, stage / "FlashLM.bin")
        size = (stage / "FlashLM.bin").stat().st_size
        if size > a.max_mb * 1e6:
            p.error(f"LM is {size / 1e6:.1f} MB; raise --prune2/--prune3 to fit --max-mb {a.max_mb}")
        model = lm.TokenTrigram(stage / "FlashLM.bin")
        if a.arpa:
            lm.write_arpa(est, stage / "FlashLM.arpa")
        manifest = {
            "testOnly": a.test_only, "format": "BBLM/1", "order": 3, "units": "flash-ctc-byte-bpe-8192",
            "tokenizerSHA256": lm.sha256(a.tokenizer), "lmSHA256": lm.sha256(stage / "FlashLM.bin"),
            "sizeBytes": size, "corpus": [{"name": c.name, "sha256": lm.sha256(c)} for c in a.corpus],
            "corpusNote": a.corpus_note, "sentences": est.sentences, "tokens": est.tokens,
            "ngrams": [int((est.uni_logp > lm.FLOOR).sum()), len(est.bi_keys), len(est.tri_keys)],
            "prune": [a.prune2, a.prune3], "discounts": est.discounts,
            "devSentences": len(dev), "devPerplexity": round(perplexity(model, dev), 2) if dev else None,
            "alpha": a.alpha, "beta": a.beta, "beam": a.beam, "tuned": False,
        }
        (stage / "FlashLMManifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        a.out.mkdir()
        for f in stage.iterdir():
            shutil.move(str(f), a.out / f.name)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
