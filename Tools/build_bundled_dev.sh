#!/bin/bash
# Build a private signed .app and an IPA from an existing licensed pack.
# No deployment, publishing, automatic provisioning changes or model uploads.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${BLACKBEAR_SOURCE_PACK:?Set to an absolute path to your authorized BlackBear pack}"
: "${BLACKBEAR_OUTPUT_DIR:?Set to a new absolute output directory}"
: "${DEVELOPMENT_TEAM:?Set to your existing team ID}"
build_id="${BLACKBEAR_TEST_BUNDLE_ID:-com.example.blackbearlocal.qa}"
budget="${BLACKBEAR_MODEL_BUDGET_BYTES:-2700000000}"
[[ "$(uname -s)" == Darwin ]] || { echo "macOS with Xcode is required." >&2; exit 1; }
[[ "$BLACKBEAR_OUTPUT_DIR" == /* && "$BLACKBEAR_SOURCE_PACK" == /* ]] || {
  echo "Use absolute source and output paths." >&2; exit 1;
}
[[ ! -e "$BLACKBEAR_OUTPUT_DIR" ]] || { echo "Output directory already exists." >&2; exit 1; }
case "$build_id" in
  com.example.blackbearlocal) echo "Use a separate QA bundle ID, not the production app." >&2; exit 1;;
  *.*) ;;
  *) echo "Invalid QA bundle ID." >&2; exit 1;;
esac
mkdir -p "$(dirname "$BLACKBEAR_OUTPUT_DIR")"
mkdir "$BLACKBEAR_OUTPUT_DIR"
out="$BLACKBEAR_OUTPUT_DIR"
pack="$out/EmbeddedBlackBear"
command -v xcodebuild >/dev/null
python3 Tools/package_embedded_model.py stage --source "$BLACKBEAR_SOURCE_PACK" --out "$pack" --model-budget "$budget"
if ! xcodebuild -project BlackBearLocal.xcodeproj -scheme BlackBearLocal -configuration Debug \
    -destination 'generic/platform=iOS' -derivedDataPath "$out/DerivedData" \
    PRODUCT_BUNDLE_IDENTIFIER="$build_id" DEVELOPMENT_TEAM="$DEVELOPMENT_TEAM" CODE_SIGN_STYLE=Automatic \
    BLACKBEAR_EMBED_PACK="$pack" BLACKBEAR_MODEL_BUDGET_BYTES="$budget" build >"$out/xcodebuild.log" 2>&1; then
  grep -E 'error:|BUILD FAILED' "$out/xcodebuild.log" >&2 || true
  exit 1
fi
app="$out/DerivedData/Build/Products/Debug-iphoneos/BlackBearLocal.app"
codesign --verify --strict "$app"
python3 Tools/package_embedded_model.py measure "$app" > "$out/app-size.json"
python3 - "$app" "$out/BlackBearLocal-QA.ipa" <<'PY'
import sys,zipfile
from pathlib import Path
app,ipa=map(Path,sys.argv[1:])
with zipfile.ZipFile(ipa,"x",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in sorted(app.rglob("*")):
        if p.is_symlink(): raise ValueError(f"Unexpected symlink in signed app: {p}")
        if p.is_file(): z.write(p,arcname="Payload/"+app.name+"/"+p.relative_to(app).as_posix())
PY
python3 Tools/package_embedded_model.py measure "$out/BlackBearLocal-QA.ipa" > "$out/ipa-size.json"
cat "$out/ipa-size.json"
