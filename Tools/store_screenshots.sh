#!/bin/bash
# App Store screenshots from the simulator into AppStore/screenshots:
#   iPhone 6.9" (1320x2868, status bar at 9:41) and Apple Watch 46 mm (416x496; watchOS simulators
#   refuse status bar overrides, so the watch shows the time the shot was taken).
# The content is the BLACKBEAR_UI_STORE demo library, which exists only in Debug simulator builds.
# Usage: Tools/store_screenshots.sh [--set DEVICE_SET_PATH]
# Build first:
#   xcodebuild -project BlackBearLocal.xcodeproj -scheme BlackBearLocal -configuration Debug \
#     -destination 'generic/platform=iOS Simulator' -derivedDataPath .build/sim-dd build
set -euo pipefail
cd "$(dirname "$0")/.."
SETARGS=()
if [[ "${1:-}" == "--set" ]]; then SETARGS=(--set "${2:?device set path}"); fi
sim() { xcrun simctl "${SETARGS[@]+"${SETARGS[@]}"}" "$@"; }

PRODUCTS=.build/sim-dd/Build/Products
PHONE_APP=$PRODUCTS/Debug-iphonesimulator/BlackBearLocal.app
WATCH_APP=$PHONE_APP/Watch/BlackBearWatch.app
[[ -d $WATCH_APP ]] || WATCH_APP=$PRODUCTS/Debug-watchsimulator/BlackBearWatch.app
if [[ ! -d $PHONE_APP || ! -d $WATCH_APP ]]; then
  echo "Build the Debug simulator app first (see the top of this script)." >&2
  exit 1
fi
OUT=AppStore/screenshots
mkdir -p "$OUT"
BID=com.example.blackbearlocal

# A device with this name, or a new one of this type on the newest runtime of this OS.
device() { # name type os
  local id runtime
  id=$(sim list -j devices | python3 -c '
import json, sys
for devices in json.load(sys.stdin)["devices"].values():
    for d in devices:
        if d["name"] == sys.argv[1] and d.get("isAvailable"):
            print(d["udid"]); sys.exit()' "$1")
  if [[ -z $id ]]; then
    runtime=$(sim list -j runtimes | python3 -c '
import json, sys
ids = [r["identifier"] for r in json.load(sys.stdin)["runtimes"] if r["name"].startswith(sys.argv[1] + " ") and r.get("isAvailable")]
print(ids[-1] if ids else "")' "$3")
    [[ -n $runtime ]] || { echo "No $3 simulator runtime installed." >&2; exit 1; }
    id=$(sim create "$1" "$2" "$runtime")
  fi
  echo "$id"
}
PHONE=$(device "BlackBear Store iPhone" "${PHONE_TYPE:-com.apple.CoreSimulator.SimDeviceType.iPhone-18-Pro-Max}" iOS)
WATCH=$(device "BlackBear Store Watch" "${WATCH_TYPE:-com.apple.CoreSimulator.SimDeviceType.Apple-Watch-Series-12-46mm}" watchOS)
for d in "$PHONE" "$WATCH"; do sim bootstatus "$d" -b >/dev/null; done
sim ui "$PHONE" appearance light
sim status_bar "$PHONE" override --time 9:41 --dataNetwork wifi --wifiMode active --wifiBars 3 \
  --cellularMode notSupported --batteryState discharging --batteryLevel 100
sim install "$PHONE" "$PHONE_APP"
sim install "$WATCH" "$WATCH_APP"

shot() { # device file: simctl's progress notes stay quiet unless the capture fails
  local log
  log=$(sim io "$1" screenshot "$2" 2>&1) || { echo "$log" >&2; return 1; }
  echo "$2"
}
phone() { # file wait extra-env...
  local file=$1 wait=$2; shift 2
  sim terminate "$PHONE" "$BID" >/dev/null 2>&1 || true
  env SIMCTL_CHILD_BLACKBEAR_UI_FIXTURE=1 SIMCTL_CHILD_BLACKBEAR_UI_STORE=1 "$@" \
    xcrun simctl "${SETARGS[@]+"${SETARGS[@]}"}" launch "$PHONE" "$BID" >/dev/null
  sleep "$wait"
  shot "$PHONE" "$OUT/$file"
}
OPEN=SIMCTL_CHILD_BLACKBEAR_UI_OPEN=大稻埕老街訪談
phone iphone-1-home.png 7
phone iphone-2-live.png 7 SIMCTL_CHILD_BLACKBEAR_LIVE_UI_FIXTURE=1
phone iphone-3-transcript.png 7 "$OPEN"
phone iphone-4-proofread.png 8 "$OPEN" SIMCTL_CHILD_BLACKBEAR_UI_SHEET=edit
phone iphone-5-export.png 8 "$OPEN" SIMCTL_CHILD_BLACKBEAR_UI_SHEET=export
sim terminate "$PHONE" "$BID" >/dev/null 2>&1 || true

# The watch shows its last dictation from these files (see WatchApp/BlackBearWatchApp.swift).
container=$(sim get_app_container "$WATCH" "$BID.watchkitapp" data)
folder="${container:?}/Library/Application Support/BlackBearWatch"
mkdir -p "$folder"
clear_watch() { rm -f "${folder:?}/draft.txt" "${folder:?}/draft.decoder" "${folder:?}/pending.wav"; }
watch() { # file
  sim terminate "$WATCH" "$BID.watchkitapp" >/dev/null 2>&1 || true
  sim launch "$WATCH" "$BID.watchkitapp" >/dev/null
  sleep 5
  shot "$WATCH" "$OUT/$1"
}
clear_watch
watch watch-1-start.png
printf '%s' '明天早上九點記得打電話給王老師' > "$folder/draft.txt"
printf '%s' 'ctc+3gram' > "$folder/draft.decoder"
watch watch-2-result.png
sim terminate "$WATCH" "$BID.watchkitapp" >/dev/null 2>&1 || true
clear_watch
