#!/usr/bin/env python3
"""Stage a native model pack from already-exported weights, without uploading or downloading."""
import argparse
import json
import shutil
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", required=True, type=Path, help=".mlpackage from export_coreml_encoder.py")
    p.add_argument("--decoder", required=True, type=Path, help="barbet_mlx folder from your ASRX bundle")
    p.add_argument("--reference", required=True, type=Path, help="native-reference.json matching the encoder and decoder")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--source-asrx", type=Path, help="Original ASRX folder for a derived decoder")
    p.add_argument("--experimental", action="store_true", help="Explicitly stage an unqualified candidate")
    args = p.parse_args()
    ref = json.loads(args.reference.read_text())
    if not (args.encoder / "Manifest.json").is_file():
        p.error("Use the 6.4 s encoder ML package.")
    original = args.source_asrx or args.decoder.parent
    candidate = args.decoder / "quantization.json"
    if candidate.is_file() and not (args.experimental and args.source_asrx):
        p.error("A derived decoder requires --experimental plus its original --source-asrx directory.")
    encoder_candidate = args.encoder.with_name(args.encoder.name+".candidate.json")
    if encoder_candidate.is_file() and not args.experimental:
        p.error("Staging an encoder candidate requires --experimental.")
    asrx = json.loads((original / "blackbear_manifest.json").read_text())
    if asrx["source_revision"] != ref["checkpoint"]:
        p.error("The encoder/decoder revisions do not match.")
    args.out.mkdir(exist_ok=False)
    try:
        shutil.copytree(args.encoder, args.out / "BlackBearEncoder.mlpackage")
        dec = args.out / "barbet_mlx"
        dec.mkdir()
        for name in ["config.json", "model.safetensors", "tokenizer.json"]:
            shutil.copy2(args.decoder / name, dec / name)
        if candidate.is_file():
            shutil.copy2(candidate, dec / candidate.name)
        if encoder_candidate.is_file():
            shutil.copy2(encoder_candidate,args.out/"blackbear-encoder-candidate.json")
        manifest = {"format": "blackbear-native-v1", "checkpoint": ref["checkpoint"],
            "sample_rate": 16000, "sample_count": 102400, "hidden_size": 1536,
            "vocab": ref["vocab"], "eos_id": ref["eos_id"], "suffix_ids": ref["suffix_ids"],
            "tasks": ["asr_zh","asr_nan","asr_auto","asr_en","asr_ja","asr_hak","correct","qa_speech","describe"]}
        (args.out / "blackbear-native.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for license_files in ("LICENSE", "NOTICE"):
            if (original / license_files).is_file():
                shutil.copy2(original / license_files, args.out / license_files)
    except BaseException:
        shutil.rmtree(args.out)
        raise
    print(args.out)

if __name__ == "__main__":
    main()
