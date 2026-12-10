#!/bin/bash
# Rebuilds the Apple Watch model (.build/WatchFlash) and 3-gram LM (.build/WatchLM) from local inputs.
# Downloads nothing: every input must already be on this Mac. The old assets are replaced only after
# every step succeeded, so an interrupted run never leaves a half-built model for Xcode to embed.
#
#   Tools/rebuild_watch_assets.sh --flash-source DIR --quality-audio a.wav [--quality-audio b.wav ...] \
#     --corpus sentences.txt --corpus-note "source and licence" \
#     --tune-set dev.tsv --tune-audio clips/            # release: tuned, embeddable in Release
#   Tools/rebuild_watch_assets.sh ... --tune-later       # licensed LM, untuned: Release refuses it until
#                                                        # Tools/tune_watch_lm.py --write runs on human speech
#   Tools/rebuild_watch_assets.sh ... --test-only        # development only; Release always refuses it
#
# Environment: PYTHON (torch, coremltools, safetensors, soundfile, scipy; default python3),
# BLACKBEAR_ASR_SRC (BlackBear-ASR source root, used by Flash's export_flash.py),
# BLACKBEAR_SNAPSHOT (full BlackBear-ASR weights; default: the Hugging Face cache for the shipped checkpoint).
set -euo pipefail
cd "$(dirname "$0")/.."
checkpoint=8c9f25b321a0ca21955b1c51c81c36a612fb7dcf
py="${PYTHON:-python3}"
flash="" corpus=() note="" tune_set="" tune_audio="" test_only=0 tune_later=0 audio=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --flash-source) flash="$2"; shift 2;;
    --quality-audio) audio+=(--quality-audio "$2"); shift 2;;
    --corpus) corpus+=(--corpus "$2"); shift 2;;
    --corpus-note) note="$2"; shift 2;;
    --tune-set) tune_set="$2"; shift 2;;
    --tune-audio) tune_audio="$2"; shift 2;;
    --test-only) test_only=1; shift;;
    --tune-later) tune_later=1; shift;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
die() { echo "error: $*" >&2; exit 1; }
[[ -f "$flash/scripts/export_flash.py" && -f "$flash/src/blackbear_flash/model.py" ]] ||
  die "--flash-source must be the BlackBear Flash source tree (scripts/export_flash.py, src/blackbear_flash)."
[[ -f "$flash/LICENSE" && -f "$flash/NOTICE" ]] || die "the Flash source tree has no LICENSE/NOTICE."
[[ ${#audio[@]} -gt 0 ]] || die "give at least one consented speech clip with --quality-audio."
[[ ${#corpus[@]} -gt 0 && -n "$note" ]] || die "give --corpus and --corpus-note (source and licence)."
if [[ $test_only == 0 && $tune_later == 0 ]]; then
  [[ -f "$tune_set" && -d "$tune_audio" ]] ||
    die "a release LM must be tuned: give --tune-set and --tune-audio (held-out human speech), or use --tune-later / --test-only."
fi
snapshot="${BLACKBEAR_SNAPSHOT:-$HOME/.cache/huggingface/hub/models--OpenFormosa--blackbear-asr/snapshots/$checkpoint}"
[[ -f "$snapshot/acoustic.safetensors" ]] || die "BlackBear-ASR weights not found at $snapshot (set BLACKBEAR_SNAPSHOT)."
[[ -d "${BLACKBEAR_ASR_SRC:-}/src" ]] || die "set BLACKBEAR_ASR_SRC to the BlackBear-ASR source root."

work="$PWD/.build/watch-work"
new="$work/rebuild-$$"
mkdir -p "$work"
trap 'rm -rf "${new:?}"' EXIT
mkdir "$new"

echo "1/4 Flash weights from checkpoint $checkpoint"
weights="$work/flash-release"
if [[ ! -f "$weights/model.safetensors" ]]; then
  PYTHONPATH="$BLACKBEAR_ASR_SRC/src:$BLACKBEAR_ASR_SRC/third_party/mamba_ssm_triton${PYTHONPATH:+:$PYTHONPATH}" \
    HF_HUB_OFFLINE=1 "$py" "$flash/scripts/export_flash.py" --source "$snapshot" --stages 1 --out "$new/flash-release"
  rm -rf "${weights:?}"; mv "$new/flash-release" "$weights"
fi

echo "2/4 3-gram LM"
lm_flags=(--tokenizer "$weights/tokenizer.json" "${corpus[@]}" --corpus-note "$note" --out "$new/WatchLM")
[[ $test_only == 1 ]] && lm_flags+=(--test-only)
PYTHONDONTWRITEBYTECODE=1 "$py" Tools/build_watch_lm.py "${lm_flags[@]}"

echo "3/4 Core ML export and Mac parity check"
PYTHONDONTWRITEBYTECODE=1 "$py" Tools/export_flash_watch.py --flash-source "$flash" --model "$weights" \
  "${audio[@]}" --lm "$new/WatchLM" --keep-package --out "$new/WatchFlash"

if [[ $test_only == 0 && $tune_later == 0 ]]; then
  echo "4/4 Tune alpha/beta on held-out speech"
  PYTHONDONTWRITEBYTECODE=1 "$py" Tools/tune_watch_lm.py --package "$new/WatchFlash/FlashWatch.mlpackage" \
    --vocabulary "$new/WatchFlash/FlashVocabulary.json" --lm "$new/WatchLM" \
    --set "$tune_set" --audio-dir "$tune_audio" --write --parity-out "$new/parity.json"
else
  echo "4/4 Skipped tuning: Release refuses this LM until it is tuned on held-out human speech."
fi

for item in WatchFlash WatchLM; do
  rm -rf ".build/$item.old"
  [[ -e ".build/$item" ]] && mv ".build/$item" ".build/$item.old"
  mv "$new/$item" ".build/$item"
done
[[ -f "$new/parity.json" ]] && mv "$new/parity.json" "$work/parity.json"
rm -rf .build/WatchFlash.old .build/WatchLM.old
echo "Done. Check: BLACKBEAR_WATCH_LM=.build/WatchLM/FlashLM.bin BLACKBEAR_WATCH_PARITY=$work/parity.json Tools/run_local_qa.sh --logic-only"
