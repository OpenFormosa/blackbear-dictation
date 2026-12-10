#!/usr/bin/env python3
"""Convert an approved local OpenFormosa Flash checkpoint to the watch's streaming Core ML models.

Flash's encoder is chunk-causal, so the watch decodes while it records: one fixed-shape step per 640 ms of audio, with
per-layer key/value and convolution caches (Tools/flash_stream.py). Two compiled models come out:
  FlashFront.mlmodelc  FP32 log-Mel front end, CPU: audio [1, 16440] + mel_valid -> mel [1, 128, 1, 67] (FP16)
  FlashWatch.mlmodelc  FP16 encoder + CTC head for the Neural Engine, INT8 weights: mel + geometry + 12 caches ->
                       top_ids / top_logprobs [1, 8, 1, 32], blank_logprob [1, 1, 1, 32] and the updated caches.

Gates (all must pass; results go into FlashWatchManifest.json):
  1. streaming == the original model: running every step in PyTorch matches one full pass of FlashModel over the same
     audio (max logit difference 0.005), at chunk-boundary lengths and on every quality clip;
  2. Neural Engine: Core ML's compute plan on this Mac puts at least 95% of the encoder's estimated cost on the
     Neural Engine (the watch's compiler is the same family; it still has to be measured on the watch);
  3. FP16 + INT8: the Core ML stream may change a CTC frame only where FP32 itself is a near-tie (top-1 minus top-2
     logit below 0.25); speech clips never decode to nothing; at least one speech clip keeps the PyTorch text.

Use --fixture only to exercise conversion with random weights. Fixture output cannot be embedded.
The source repository and exported checkpoint are separate: pass the repository via --flash-source,
and its authorized local weights/config/tokenizer directory via --model.
"""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flash_stream as fs  # noqa: E402

RATE = fs.RATE
TOPK = fs.TOPK
FORMAT = "flash-stream/1"
MAX_SECONDS = 60
# FP16/INT8 may flip a CTC frame only where FP32 itself is a near-tie (top-1 minus top-2 logit below this);
# on Flash these flips were all under 0.1. A flip on a confident frame means a broken conversion.
TIE_MARGIN = 0.25
STREAM_TOLERANCE = 0.005
NEURAL_ENGINE_SHARE = 0.95
SOURCE_REVISION = "4d58f2e8e5a93c6669bde1f778c990de0b4b35c4"
MODEL_SOURCE_SHA256 = "968a29eb91e74f756db11f82e82d9fa196efe2b5a16ede917af9914ad9d0dbc6"
# Lengths that cross every chunk-boundary case of the stream schedule (see flash_stream.usable / geometry).
BOUNDARY_LENGTHS = [700, 4800, 15000, 15239, 15240, 15359, 15360, 15361, 30720, 45959, 46000, 88920, 245760, 300000]


def vocab_bytes(tokenizer_path):
    cfg = json.loads(tokenizer_path.read_text())
    if cfg["model"]["type"] != "BPE" or cfg["decoder"]["type"] != "ByteLevel":
        raise ValueError("This exporter requires the Flash byte-level BPE tokenizer.")
    letters = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapping = {chr(b): b for b in letters}
    mapping.update({chr(256 + i): b for i, b in enumerate(x for x in range(256) if x not in letters)})
    special = {token["id"] for token in cfg.get("added_tokens", []) if token["special"]}
    result = [b""] * 8192
    vocab = cfg["model"]["vocab"]
    if set(vocab.values()) != set(range(8192)):
        raise ValueError("Flash BPE vocabulary must cover frame IDs 0 to 8191.")
    for token, i in vocab.items():
        if i and i not in special:
            result[i] = bytes(mapping[c] for c in token)
    return result


def collapse(ids, vocab):
    out = bytearray()
    last = 0
    for i in ids:
        i = int(i)
        if i and i != last:
            out.extend(vocab[i])
        last = i
    return out.decode(errors="replace").strip()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def neural_engine_share(compiled):
    """Fraction of the model's estimated cost Core ML would run on this Mac's Neural Engine."""
    import coremltools as ct
    from coremltools.models.compute_device import MLNeuralEngineComputeDevice
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(path=str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
    total = ane = 0.0
    off = {}

    def visit(block):
        nonlocal total, ane
        for op in block.operations:
            for inner in op.blocks:
                visit(inner)
            cost = plan.get_estimated_cost_for_mlprogram_operation(op)
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if cost is None or usage is None:
                continue
            total += cost.weight
            if isinstance(usage.preferred_compute_device, MLNeuralEngineComputeDevice):
                ane += cost.weight
            else:
                off[op.operator_name] = off.get(op.operator_name, 0) + 1
    visit(plan.model_structure.program.functions["main"].block)
    return (ane / total if total else 0.0), off


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flash-source", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path)
    mode.add_argument("--fixture", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quality-audio", action="append", type=Path, default=[])
    p.add_argument("--lm", type=Path, help="Tools/build_watch_lm.py output, to report LM-fused transcripts")
    p.add_argument("--keep-package", action="store_true",
                   help="also keep FlashFront.mlpackage and FlashWatch.mlpackage (Tools/tune_watch_lm.py needs them)")
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a new output directory")
    if not args.fixture and not args.quality_audio:
        p.error("provide at least one short, consented speech clip using --quality-audio")

    if digest(args.flash_source / "src/blackbear_flash/model.py") != MODEL_SOURCE_SHA256:
        p.error(f"use Flash encoder source from revision {SOURCE_REVISION}")
    sys.path.insert(0, str(args.flash_source / "src"))
    from blackbear_flash.model import FlashConfig, FlashModel, load_config
    import coremltools as ct

    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(34)
    if args.fixture:
        cfg = FlashConfig()
        model = FlashModel(cfg)
        for param in model.parameters():
            param.data.add_(0.02 * torch.randn_like(param))
        model.prompts["zh"] = torch.randn(12, cfg.conditioner_dim)
        vocab = [b""] * 8192
    else:
        cfg, _ = load_config(args.model)
        model = FlashModel(cfg).load_flash(args.model / "model.safetensors")
        vocab = vocab_bytes(args.model / "tokenizer.json")
    if cfg != FlashConfig():
        p.error("unsupported Flash shape; this port is for the released 4-block CTC model")
    model.eval().requires_grad_(False)
    front, encoder = fs.StreamFront(model).eval(), fs.StreamFlash(model).eval()

    rng = np.random.default_rng(34)
    examples = [(rng.uniform(-0.01, 0.01, n).astype(np.float32), False) for n in BOUNDARY_LENGTHS]
    for wav in args.quality_audio:
        import soundfile as sf
        from scipy.signal import resample_poly
        y, sr = sf.read(wav, dtype="float32", always_2d=True)
        g = math.gcd(sr, RATE)
        x = resample_poly(y.mean(axis=1), RATE // g, sr // g).astype(np.float32)
        if not 2400 <= len(x) <= MAX_SECONDS * RATE:
            p.error(f"each quality sample must be 0.1 to {MAX_SECONDS} seconds")
        examples.append((np.clip(x, -1, 1), True))

    # Gate 1: the step-by-step stream equals one full pass of the original model.
    checks = []
    with torch.inference_mode():
        for wave, speech in examples:
            logits = []
            fs.stream(fs.torch_step(front, encoder, logits), wave)
            n = fs.usable(len(wave))
            keep = np.concatenate([(q >= 0) & (q < fs.frame_count(n))
                                   for q in (32 * s - 1 + np.arange(fs.FRAMES) for s in range(fs.steps(n)))])
            streamed = np.concatenate(logits)[keep]
            ref, lengths = model(torch.from_numpy(wave[:n])[None], torch.tensor([n]), RATE, ["zh"])
            ref = ref[0, :int(lengths[0])].numpy()
            distance = float(np.abs(streamed - ref).max()) if ref.size else 0.0
            if streamed.shape != ref.shape or distance > STREAM_TOLERANCE:
                # Band-limited synthetic speech (e.g. 22.05 kHz TTS) leaves near-zero Mel bins whose log
                # amplifies FP32 error; real microphones have a noise floor, so give such clips one (~-80 dBFS).
                raise RuntimeError(f"streaming differs from the full model at {len(wave)} samples: "
                                   f"max logit diff {distance}"
                                   + ("" if not speech else "; if this is synthetic audio, add a -80 dBFS noise floor"))
            top2 = np.sort(ref, axis=-1)[:, -2:]
            checks.append((wave, speech, ref.argmax(-1), top2[:, 1] - top2[:, 0], distance))

    # Conversion: FP32 front end; FP16 encoder in the Neural Engine layout, INT8 convolution weights.
    # INT8 is storage compression: the Neural Engine computes in FP16.
    example = {"audio": np.zeros((1, fs.WINDOW), np.float32), "mel": np.zeros((1, 128, 1, fs.MELS), np.float32),
               **fs.geometry(0), **fs.empty_caches()}

    def tensor(name):
        return torch.from_numpy(example[name].astype(np.float32))
    with torch.inference_mode():
        traced_front = torch.jit.trace(front, tuple(tensor(n) for n in fs.FRONT_INPUTS), check_trace=False)
        traced_encoder = torch.jit.trace(encoder, tuple(tensor(n) for n in fs.ENCODER_INPUTS), check_trace=False)
    front_ml = ct.convert(traced_front, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                          inputs=[ct.TensorType(name=n, shape=example[n].shape, dtype=np.float32)
                                  for n in fs.FRONT_INPUTS],
                          outputs=[ct.TensorType(name="mel", dtype=np.float16)],
                          compute_precision=ct.precision.FLOAT32, skip_model_load=True)
    encoder_ml = ct.convert(traced_encoder, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                            inputs=[ct.TensorType(name=n, shape=example[n].shape, dtype=np.float16)
                                    for n in fs.ENCODER_INPUTS],
                            outputs=[ct.TensorType(name="top_ids", dtype=np.int32),
                                     ct.TensorType(name="top_logprobs", dtype=np.float16),
                                     ct.TensorType(name="blank_logprob", dtype=np.float16)]
                            + [ct.TensorType(name=n + "_out", dtype=np.float16) for n in fs.CACHES],
                            compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    quant = ct.optimize.coreml
    int8 = quant.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
    encoder_ml = quant.linear_quantize_weights(encoder_ml, quant.OptimizationConfig(op_type_configs={"conv": int8}))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as stage:
        stage = Path(stage)
        mac = stage / "mac"
        mac.mkdir()
        for name, ml in (("FlashFront", front_ml), ("FlashWatch", encoder_ml)):
            ml.save(str(stage / f"{name}.mlpackage"))
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(stage / f"{name}.mlpackage"), str(mac)],
                           check=True, capture_output=True)

        # Gate 2: the encoder runs on the Neural Engine.
        share, off = neural_engine_share(mac / "FlashWatch.mlmodelc")
        if share < NEURAL_ENGINE_SHARE:
            raise RuntimeError(f"only {share:.1%} of the encoder runs on the Neural Engine (off it: {off}); "
                               "export on an Apple silicon Mac, and keep the encoder free of FP32 and rank-2/3 ops")

        # Gate 3: FP16 + INT8 on the Neural Engine changes only near-tie frames.
        front_run = ct.models.MLModel(str(stage / "FlashFront.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
        encoder_run = ct.models.MLModel(str(stage / "FlashWatch.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
        step = fs.coreml_step(front_run, encoder_run)
        lm, lm_settings, watch_lm = None, None, None
        if args.lm:
            import watch_lm
            lm = watch_lm.TokenTrigram(args.lm / "FlashLM.bin")
            lm_settings = json.loads((args.lm / "FlashLMManifest.json").read_text())
        report = []
        step_millis = []
        for wave, speech, ref, margin, distance in checks:
            timed = []

            def timed_step(inputs):
                started = time.monotonic()
                out = step(inputs)
                timed.append((time.monotonic() - started) * 1000)
                return out
            ids, logp, blank, n = fs.stream(timed_step, wave)
            step_millis += timed[1:]
            frames = len(ref)
            if ids.shape != (frames, TOPK) or logp.shape != (frames, TOPK) or blank.shape != (frames,):
                raise RuntimeError("Core ML returned invalid top-k CTC scores")
            if np.any(np.diff(logp, axis=-1) > 1e-3) or np.any(logp > 1e-3) or np.any(ids < 0) or np.any(ids >= 8192):
                raise RuntimeError("top-k CTC ln-probabilities must be sorted, at most 0, with valid token IDs")
            text = collapse(ref, vocab)
            greedy = collapse(ids[:, 0], vocab)
            flips = np.nonzero(ids[:, 0] != ref)[0]
            entry = {"samples": len(wave), "usableSamples": n, "speech": speech, "frames": frames,
                     "streamMaxLogitDiff": round(distance, 6),
                     "frameAgreement": float(np.mean(ids[:, 0] == ref)) if frames else 1.0,
                     "sameText": greedy == text, "flips": int(len(flips)),
                     "maxFlipMargin": float(margin[flips].max()) if len(flips) else 0.0,
                     "macMillis": round(float(np.sum(timed)))}
            if lm is not None:
                tokens = watch_lm.beam_search(ids, logp, blank, frames, lm, lm_settings["alpha"],
                                              lm_settings["beta"], lm_settings["beam"])
                entry["lmText"] = bytes(b for t in tokens for b in vocab[t]).decode(errors="replace").strip()
                entry["greedyText"] = greedy
            report.append(entry)
            if speech and not text:
                raise RuntimeError("PyTorch produced no transcript for a speech clip; use clear, consented speech")
            if speech and not greedy:
                raise RuntimeError("the Core ML stream decoded a speech clip to nothing")
            if entry["maxFlipMargin"] >= TIE_MARGIN:
                raise RuntimeError(f"FP16/INT8 changed a confident CTC frame (FP32 margin {entry['maxFlipMargin']:.3f})")
        if not args.fixture and not any(e["speech"] and e["sameText"] for e in report):
            raise RuntimeError("no speech clip kept the exact PyTorch transcript after FP16/INT8 conversion")

        for name in ("FlashFront", "FlashWatch"):
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(stage / f"{name}.mlpackage"), str(stage),
                            "--platform", "watchos", "--deployment-target", "11.0"], check=True, capture_output=True)
        (stage / "FlashVocabulary.json").write_text(json.dumps([base64.b64encode(t).decode() for t in vocab]))
        if not args.fixture:
            for name in ("LICENSE", "NOTICE"):
                shutil.copyfile(args.flash_source / name, stage / ("Flash-" + name + ".txt"))
        else:
            (stage / "TEST-ONLY").touch()
        information = {"testOnly": args.fixture, "format": FORMAT, "sourceRevision": SOURCE_REVISION,
                       "modelSHA256": None if args.fixture else digest(args.model / "model.safetensors"),
                       "tokenizerSHA256": None if args.fixture else digest(args.model / "tokenizer.json"),
                       "sampleRate": RATE, "chunkSamples": fs.CHUNK, "windowSamples": fs.WINDOW,
                       "framesPerChunk": fs.FRAMES, "leftFrames": fs.LEFT, "convFrames": fs.CONV, "topK": TOPK,
                       "computePrecision": "fp16-ane+fp32-frontend", "neuralEngineShare": round(share, 4),
                       "macStepMillis": round(float(np.median(step_millis)), 2) if step_millis else None,
                       "outputs": ["top_ids", "top_logprobs", "blank_logprob"], "checks": report}
        (stage / "FlashWatchManifest.json").write_text(json.dumps(information, indent=2, ensure_ascii=False) + "\n")
        args.out.mkdir()
        names = ["FlashFront.mlmodelc", "FlashWatch.mlmodelc", "FlashVocabulary.json", "FlashWatchManifest.json"]
        names += ["TEST-ONLY"] if args.fixture else ["Flash-LICENSE.txt", "Flash-NOTICE.txt"]
        names += ["FlashFront.mlpackage", "FlashWatch.mlpackage"] if args.keep_package else []
        for name in names:
            shutil.move(stage / name, args.out / name)
    print(json.dumps(information, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
