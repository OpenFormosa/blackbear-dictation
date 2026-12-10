#!/usr/bin/env python3
"""Local-only BlackBear runner and BlackBearLocal interchange writer."""
from __future__ import annotations
import argparse, hashlib, json, os, re, subprocess, sys, tempfile
from pathlib import Path
from typing import Callable

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
LANGS = ("zh", "nan", "auto", "en", "ja", "hak")
NO_SPEECH = {"", "（沒有語音）", "(沒有語音)", "沒有語音"}
QUESTIONS = {
    "language": "這段音訊是什麼語言？",
    "pitch": "說話者的音高大約多少？",
    "speaker": "這段音訊有幾位說話者？有沒有人同時說話？",
    "emotion": "說話者的情緒是什麼？",
    "environment": "錄音的環境聽起來是什麼樣？",
}

def envelope(audio: Path, language: str, words: list[str], rows: list, findings: list, replace_range=None) -> dict:
    with audio.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    return {"schema": 1, "engine": "BlackBear-ASR", "audio_sha256": h,
            "language": language, "glossary": words, "rows": rows, "findings": findings,
            "replace_range": replace_range}

def save(path: Path, data: dict) -> None:
    path = path.resolve()
    if not path.parent.is_dir():
        raise ValueError("Output directory does not exist.")
    # Complete the write before publishing the name. Never clobber an existing result.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

def open_audio(audio: Path, tmp: Path):
    # Copy only the first audio track to a private temp file. No URI inputs.
    import numpy as np
    import soundfile as sf
    wav = tmp / "audio.wav"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                    "-protocol_whitelist", "file,pipe", "-i", str(audio),
                    "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", str(wav)], check=True)
    samples, sr = sf.read(wav, dtype="int16")
    if sr != 16000 or samples.ndim != 1 or not samples.size:
        raise ValueError("No readable mono audio.")
    return np.asarray(samples, dtype=np.int16)

def parsed_text(value: str, as_json: bool) -> tuple[str, bool]:
    text = value.strip()
    if not as_json or text in NO_SPEECH:
        return text, False
    try:
        v = json.loads(text)
        if not isinstance(v, dict) or not isinstance(v.get("transcript"), str):
            raise TypeError
        return v["transcript"].strip(), False
    except (ValueError, TypeError):
        return text, True

def windows(wave, start: float, end: float | None, seconds: int):
    length = wave.size / 16000
    end = length if end is None else min(end, length)
    if not (0 <= start < end):
        raise ValueError("Range is outside the audio file.")
    i, n = round(start * 16000), round(end * 16000)
    stride = seconds * 16000
    while i < n:
        j = min(n, i + stride)
        yield i / 16000, j / 16000, wave[i:j]
        i = j

def load(args):
    if args.model:
        model = args.model.expanduser().resolve(strict=True)
        if not (model / "acoustic.safetensors").is_file() or not (model / "barbet").is_dir():
            raise ValueError("Specify a fully downloaded local OpenFormosa snapshot, not a remote model name.")
        if args.upstream_src:
            sys.path.insert(0, str(args.upstream_src.expanduser().resolve(strict=True)))
        from blackbear_ice.api import BlackBearASR
        return "upstream", BlackBearASR.from_pretrained(str(model), decoder=args.decoder, device=args.device)
    if args.cmd != "transcribe":
        raise ValueError("This mode requires --model and the official BlackBear package (--upstream-src if needed).")
    if not args.bundle or not args.asrx_src:
        raise ValueError("Provide a local --model, or both --bundle and --asrx-src.")
    if args.json_response or args.instruction:
        raise ValueError("JSON model response and arbitrary instructions need the official model runtime.")
    sys.path.insert(0, str(args.asrx_src.expanduser().resolve(strict=True)))
    # CPU is a useful parity fallback in a sandbox without Metal devices.
    if args.device == "cpu":
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
    from asrx_runtime.blackbear.runtime import BlackBearRuntime
    return "asrx", BlackBearRuntime(args.bundle.expanduser().resolve(strict=True), device=args.device)

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="Fully downloaded official BlackBear-ASR snapshot folder.")
    p.add_argument("--upstream-src", type=Path, help="Root src directory of the official BlackBear-ASR checkout.")
    p.add_argument("--bundle", type=Path, help="Pre-exported ASRX BlackBear folder; transcription only.")
    p.add_argument("--asrx-src", type=Path, help="Folder containing the asrx_runtime package.")
    p.add_argument("--decoder", choices=["torch", "mlx"], default="torch")
    p.add_argument("--device", choices=["cpu", "mps"], default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("transcribe", "correct", "ask", "stream", "overlap"):
        a = sub.add_parser(c)
        a.add_argument("audio", type=Path)
        a.add_argument("--language", choices=LANGS, default="zh")
        a.add_argument("--start", type=float, default=0)
        a.add_argument("--end", type=float)
        if c != "stream":
            a.add_argument("--out", type=Path, required=True, help="New interchange JSON file; never overwrites.")
        if c in ("transcribe", "overlap"):
            a.add_argument("--window", type=int, choices=range(5, 61), default=25, metavar="5–60")
        if c == "transcribe":
            a.add_argument("--hotword", action="append", default=[])
            a.add_argument("--no-punctuation", action="store_true")
            g = a.add_mutually_exclusive_group()
            g.add_argument("--json-response", action="store_true")
            g.add_argument("--instruction")
        if c == "correct":
            a.add_argument("--draft", type=Path, required=True)
        if c == "ask":
            g = a.add_mutually_exclusive_group(required=True)
            g.add_argument("--question")
            g.add_argument("--preset", choices=QUESTIONS)
            g.add_argument("--keyword")
    return p

def main() -> int:
    args = parser().parse_args()
    try:
        audio = args.audio.expanduser().resolve(strict=True)
        if not audio.is_file():
            raise ValueError("Only a local regular audio/video file is accepted.")
        if getattr(args, "out", None) and args.out.exists():
            raise ValueError("Output already exists. Use a new path.")
        with tempfile.TemporaryDirectory(prefix="blackbear-local-") as d:
            wave = open_audio(audio, Path(d))
        backend, model = load(args)
        words = list(dict.fromkeys(w.strip() for w in getattr(args, "hotword", []) if w.strip()))[:10]
        rows, findings = [], []
        if args.cmd in ("correct", "ask", "stream"):
            selected = list(windows(wave, args.start, args.end, 61))
            if len(selected) != 1 or selected[0][1] - selected[0][0] > 60:
                raise ValueError("Select a single audio passage no longer than 60 seconds via --start and --end.")
            start, end, pcm = selected[0]
            if args.cmd == "stream":
                for event in model.stream(pcm, sample_rate=16000, language=args.language):
                    print(json.dumps(event, ensure_ascii=False), flush=True)
                return 0
            if args.cmd == "ask":
                q = args.question or QUESTIONS.get(args.preset) or f"這段音訊有沒有提到「{args.keyword}」？"
                value = model.ask(pcm, q, sample_rate=16000)
                findings.append({"question": q, "answer": value, "start": start})
            else:
                draft = args.draft.read_text(encoding="utf-8").strip()
                if not draft or len(draft) > 4000:
                    raise ValueError("Paste a draft with at most 4,000 characters for the selected audio passage.")
                value = model.transcribe(pcm, sample_rate=16000, language=args.language, draft=draft)
                if value.strip() not in NO_SPEECH:
                    rows.append({"start": start, "end": end, "text": value.strip(), "flagged": True})
        else:
            for start, end, pcm in windows(wave, args.start, args.end, args.window):
                if args.cmd == "overlap":
                    value = model.transcribe(pcm, sample_rate=16000, language=args.language, instruction=
                        "這段音訊有多位說話者，請依照開始說話的順序，分別寫出每個人說的話。")
                    json_response, flagged = False, True
                elif backend == "asrx":
                    value, _ = model.transcribe_pcm(pcm, language=args.language, hotwords=words,
                                                    punctuation=not args.no_punctuation)
                    json_response, flagged = False, True
                else:
                    value = model.transcribe(pcm, sample_rate=16000, language=args.language, hotwords=words,
                        punctuation=not args.no_punctuation, json_output=args.json_response, instruction=args.instruction)
                    json_response, flagged = args.json_response, True
                text, bad_json = parsed_text(value, json_response)
                if text not in NO_SPEECH:
                    speakers = re.findall(r"(?m)^\s*((?:說話者|發言人)[一二三四五0-9]+)\s*[:：]\s*(.+)$", text) if args.cmd == "overlap" else []
                    if speakers and len(speakers) == len([line for line in text.splitlines() if line.strip()]):
                        rows.extend({"start": start, "end": end, "text": speech, "speaker": name, "flagged": True}
                                    for name, speech in speakers)
                    else:
                        rows.append({"start": start, "end": end, "text": text, "flagged": flagged or bad_json})
        clipped = (args.start > 0 or args.end is not None) and args.cmd != "ask"
        bounds = [round(args.start * 16000) / 16000, min(wave.size, round(args.end * 16000) if args.end is not None else wave.size) / 16000] if clipped else None
        save(args.out, envelope(audio, args.language, words, rows, findings, bounds))
        print(args.out.resolve())
        return 0
    except (ValueError, OSError, ImportError, subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"BlackBear local: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
