#!/usr/bin/env python3
"""Export the upstream CPU BlackBear acoustic/decoder boundary for iOS parity tests."""
import argparse
import json
import os
import subprocess
from pathlib import Path
import sys
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream-src", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="A new directory (not overwritten).")
    p.add_argument("--audio", required=True, action="append", type=Path, help="Local WAV; use synthetic or explicitly cleared fixtures.")
    p.add_argument("--language", default="zh", choices=["zh", "nan", "auto", "ja", "hak", "en"])
    p.add_argument("--hotword", default="臺北車站")
    p.add_argument("--draft", default="今天下午三點在台北車展開會。")
    p.add_argument("--tokens", type=int, default=96)
    args = p.parse_args()
    src = args.upstream_src.resolve(strict=True)
    model = args.model.resolve(strict=True)
    if not (model / "acoustic.safetensors").is_file():
        p.error("Use an already downloaded checkpoint, not a repo ID.")
    if not 4 <= args.tokens <= 256:
        p.error("tokens must be between 4 and 256")
    sys.path.insert(0, str(src))
    import torch
    from safetensors.torch import save_file
    from blackbear_ice.api import BlackBearASR, CORRECT, HOTWORDS, LANGUAGE_TASK, TRANSCRIBE, load_audio
    from blackbear_ice.training.twtrain import TASKS
    from blackbear import envelope

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    bb = BlackBearASR.from_pretrained(str(model), device="cpu", decoder="torch")
    core = bb.core
    tokenizer = core.ice.tokenizer
    head = core.ice.barbet.lm_head
    traces: list[int] = []
    def capture(_module: Any, _input: Any, logits: torch.Tensor) -> None:
        traces.append(int(logits[..., :len(tokenizer)].float().argmax(dim=-1).item()))

    tasks = set(LANGUAGE_TASK.values()) | {"correct", "qa_speech", "describe"}
    tensors: dict[str, torch.Tensor] = {}
    cond = {}
    with torch.inference_mode():
        for task in sorted(tasks):
            x, fields = TASKS[task]
            packet = core.conditioner(x or "", fields)
            cond[task] = packet
            tensors[f"conditioning.{task}"] = packet.acoustic_tokens.detach().float().cpu().contiguous()
    cases = []
    h = head.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            task = LANGUAGE_TASK[args.language]
            prompt = TRANSCRIBE[task]
            specs = [
                ("transcribe", task, prompt),
                ("hotwords", task, prompt + HOTWORDS.format(args.hotword)),
                ("correct", "correct", CORRECT.format(args.draft)),
                ("keyword", "qa_speech", f"這段音訊有沒有提到「{args.hotword}」？"),
                ("describe", "describe", "這段音訊是什麼語言？"),
            ]
            for i, raw in enumerate(args.audio):
                path = raw.resolve(strict=True)
                wave = load_audio(path)
                if not 0 < wave.size <= 320_000:
                    p.error("Use short audio fixtures of at most 20 seconds.")
                origin = envelope(path, args.language, [], [], [])["audio_sha256"]
                used = {}
                for label, task, instruction in specs:
                    name = f"clip{i}.{label}"
                    if task not in used:
                        a = bb._audio_embeddings(wave, task).detach().float().cpu().contiguous()
                        if not torch.isfinite(a).all().item() or a.ndim != 3:
                            raise ValueError("Invalid official audio embedding.")
                        used[task] = (a, f"clip{i}.audio.{task}")
                        tensors[used[task][1]] = a
                    a, key = used[task]
                    traces.clear()
                    answer = bb._decode(a, instruction, max_new_tokens=args.tokens)
                    prefix = core.prefix(instruction)
                    assert traces and len(traces) <= args.tokens
                    cases.append({"name": name, "audio": key, "audio_sha256": origin,
                                  "task": task, "instruction": instruction, "prefix_ids": prefix, "greedy_ids_raw": list(traces),
                                  "text": answer, "seconds": wave.size / 16000})
                    print(name, tuple(a.shape), len(traces), answer)
                # Compare the available stateful encoder with the actual published batched path.
                task = specs[0][1]
                a, _ = used[task]
                pcm = torch.from_numpy(wave.copy()).float() / 32768
                state = core.encoder.initial_state(source_rate=16000)
                all_chunks = []
                for start in range(0, wave.size, 10240):
                    all_chunks.extend(core.encoder.encode_chunk(pcm[start:start + 10240], state, cond[task],
                                                                is_final=start + 10240 >= wave.size))
                state_h = torch.cat([s.h12.values for s in all_chunks], dim=1)
                state_audio = (core.bridge.layers(state_h) * core.bridge.scale).float().cpu().contiguous()
                tensors[f"clip{i}.stateful.{task}"] = state_audio
                diff = None
                if state_audio.shape == a.shape:
                    diff = (state_audio - a).abs().max().item()
                cases[-len(specs)]["stateful_comparison"] = {"shape": list(state_audio.shape), "max_abs": diff}
                print("stateful check", tuple(a.shape), tuple(state_audio.shape), diff)
    finally:
        h.remove()
    repo_revision = subprocess.check_output(["git", "-C", str(src.parent), "rev-parse", "HEAD"], text=True).strip()
    args.out.mkdir(parents=False, exist_ok=False)
    save_file(tensors, str(args.out / "native-reference.safetensors"))
    meta = {"schema": 1, "checkpoint": model.name, "upstream_commit": repo_revision,
            "decoder": "official-torch-fp32-cpu", "projected_audio_hz": 12.5,
            "sample_rate": 16000, "max_new_tokens": args.tokens, "suffix_ids": core.suffix,
            "eos_id": tokenizer.eos_token_id, "vocab": len(tokenizer),
            "torch": torch.__version__, "cases": cases}
    (args.out / "native-reference.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
