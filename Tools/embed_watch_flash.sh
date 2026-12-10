#!/bin/bash
set -euo pipefail
model="$SRCROOT/.build/WatchFlash"
lm="$SRCROOT/.build/WatchLM"
bundle="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH"
files=(FlashFront.mlmodelc FlashWatch.mlmodelc FlashVocabulary.json FlashWatchManifest.json Flash-LICENSE.txt Flash-NOTICE.txt)
lm_files=(FlashLM.bin FlashLMManifest.json)
require="${BLACKBEAR_REQUIRE_WATCH_MODEL:-NO}"
# "require" means the model must be present (any build that embeds the watch app); "release" additionally
# demands a release-grade LM. Debug builds of an embedding iPhone app must still build before LM tuning.
release=NO
if [[ "${CONFIGURATION:-Debug}" == Release || "${ACTION:-build}" == install ]]; then release=YES; fi
if [[ ! -f "$model/FlashWatchManifest.json" ]]; then
    # Only remove our generated, individually named assets; do not leave a stale model in an incremental build.
    for item in "${files[@]}" "${lm_files[@]}"; do rm -rf "$bundle/$item"; done
    if [[ "$require" == YES ]]; then
        echo "error: Export approved BlackBear Flash weights to .build/WatchFlash first."
        exit 1
    fi
    echo "warning: Watch development build has no Flash model; do not distribute."
    exit 0
fi
if [[ -e "$model/TEST-ONLY" ]]; then
    echo "error: Refusing to embed fixture weights."
    exit 1
fi
/usr/bin/ruby -rjson -e '
m=JSON.parse(File.read(ARGV[0]))
abort("error: Invalid Flash artifact manifest (re-export the streaming model with Tools/export_flash_watch.py)") unless m["testOnly"] == false &&
m["modelSHA256"].to_s.match?(/\A[0-9a-f]{64}\z/) &&
m["format"] == "flash-stream/1" && m["sampleRate"] == 24000 && m["chunkSamples"] == 15360 &&
m["neuralEngineShare"].to_f >= 0.95 &&
m.fetch("checks").any? { |e| e["speech"] == true && e["sameText"] == true }
' "$model/FlashWatchManifest.json"
[[ -d "$model/FlashWatch.mlmodelc" && -d "$model/FlashFront.mlmodelc" ]] || { echo "error: Compiled Flash model missing."; exit 1; }
mkdir -p "$bundle"
for item in "${files[@]}"; do
    [[ -e "$model/$item" ]] || { echo "error: Missing Flash artifact: $item"; exit 1; }
    /usr/bin/ditto "$model/$item" "$bundle/$item"
done

# CTC + 3-gram LM: needs the model's top-k outputs and an LM built on the same tokenizer.
if [[ ! -f "$lm/FlashLMManifest.json" ]]; then
    for item in "${lm_files[@]}"; do rm -rf "$bundle/$item"; done
    if [[ "$require" == YES ]]; then
        echo "error: Build and tune the watch 3-gram LM into .build/WatchLM first (Tools/build_watch_lm.py, Tools/tune_watch_lm.py)."
        exit 1
    fi
    echo "warning: No watch 3-gram LM in .build/WatchLM; this build decodes with greedy CTC only."
    exit 0
fi
/usr/bin/ruby -rjson -rdigest -e '
m=JSON.parse(File.read(ARGV[0])); f=JSON.parse(File.read(ARGV[1])); release=ARGV[3] == "YES"; untuned_ok=ARGV[4] == "YES"
abort("error: Invalid watch LM manifest") unless m["format"] == "BBLM/1" && m["order"] == 3 &&
  Digest::SHA256.file(ARGV[2]).hexdigest == m["lmSHA256"] &&
  (0..4).cover?(m["alpha"]) && (-5..10).cover?(m["beta"]) && (1..64).cover?(m["beam"])
abort("error: The Flash export has no top-k CTC outputs; re-export with Tools/export_flash_watch.py.") unless f["topK"].to_i > 0
tok=f["tokenizerSHA256"]
if tok.nil?
  abort("error: Flash manifest lacks tokenizerSHA256; re-export before release.") if release
  warn("warning: cannot confirm the LM and Flash model share a tokenizer (re-export to record it).")
elsif tok != m["tokenizerSHA256"]
  abort("error: The watch LM was built with a different tokenizer than the Flash model.")
end
if release
  abort("error: Refusing to embed a test-only watch LM in a release build.") if m["testOnly"] != false
  if m["tuned"] != true
    # v1.0 ships the untuned LM by an explicit release decision; it must be asked for explicitly.
    abort("error: Tune alpha/beta on held-out speech (Tools/tune_watch_lm.py --write) before release, " \
          "or build with BLACKBEAR_ACCEPT_UNTUNED_LM=YES to ship the development alpha/beta.") unless untuned_ok
    warn("warning: Shipping the watch LM with development alpha/beta (not tuned on human speech).")
  end
elsif m["testOnly"] != false
  warn("warning: Embedding a test-only watch LM; do not distribute this build.")
elsif m["tuned"] != true
  warn("warning: The watch LM is not tuned on human speech yet; Release builds will refuse it.")
end
' "$lm/FlashLMManifest.json" "$model/FlashWatchManifest.json" "$lm/FlashLM.bin" "$release" "${BLACKBEAR_ACCEPT_UNTUNED_LM:-NO}"
for item in "${lm_files[@]}"; do
    /usr/bin/ditto "$lm/$item" "$bundle/$item"
done
