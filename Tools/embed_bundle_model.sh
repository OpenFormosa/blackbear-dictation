#!/bin/bash
set -euo pipefail
: "${TARGET_BUILD_DIR:?Xcode target required}"
: "${UNLOCALIZED_RESOURCES_FOLDER_PATH:?Xcode resources path required}"
dest="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/BlackBearNative"
pack="${BLACKBEAR_EMBED_PACK:-}"
budget="${BLACKBEAR_MODEL_BUDGET_BYTES:-1500000000}"
release=0
if [[ "${CONFIGURATION:-Debug}" == Release || "${ACTION:-build}" == install ]]; then
  release=1
fi
if [[ -z "$pack" ]]; then
  if [[ "$release" == 1 ]]; then
    echo "error: A signed model-bundled build requires BLACKBEAR_EMBED_PACK. Run Tools/package_embedded_model.py stage." >&2
    exit 1
  fi
  # Only an earlier build product at this exact app-owned location is removed.
  if [[ -d "$dest" ]]; then rm -rf -- "$dest"; fi
  echo "BlackBear development build without an embedded model."
  exit 0
fi
[[ "${BLACKBEAR_NATIVE_ENABLED:-NO}" == YES ]] || {
  echo "error: Build the native MLX target first with Tools/bootstrap_native.sh." >&2; exit 1;
}
case "$pack" in
  /*) ;;
  *) echo "error: BLACKBEAR_EMBED_PACK must be an absolute staging path." >&2; exit 1;;
esac
[[ ! -e "$dest" || ! "$pack" -ef "$dest" ]] || { echo "error: Model staging path cannot be the app product itself." >&2; exit 1; }
if [[ "$release" == 1 ]]; then
  python3 "$SRCROOT/Tools/package_embedded_model.py" verify "$pack" --model-budget "$budget" --release
else
  python3 "$SRCROOT/Tools/package_embedded_model.py" verify "$pack" --model-budget "$budget"
fi
rm -rf -- "$dest"
mkdir -p -- "$dest"
if [[ "$(uname -s)" == Darwin ]]; then
  /bin/cp -cR "$pack/." "$dest/"
else
  cp -R -- "$pack/." "$dest/"
fi
