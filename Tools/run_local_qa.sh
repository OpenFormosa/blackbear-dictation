#!/bin/bash
# Repeatable checks for the local BlackBear app. Never installs on a physical device.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
output="$(mktemp -d "$PWD/.build/paid-qa.XXXXXXXX")"
echo "QA output: $output"

swiftc Core/Transcript.swift Tests/CoreChecks.swift -o "$output/core-check"
"$output/core-check"
swiftc App/LiveCapture.swift App/AudioIssue.swift Tests/CameraPCMChecks.swift -o "$output/camera-pcm-check"
"$output/camera-pcm-check"
swiftc -parse-as-library WatchApp/FlashCTC.swift WatchApp/FlashBeamSearch.swift Core/WatchPacket.swift Tests/WatchFlashChecks.swift -o "$output/watch-flash-check"
"$output/watch-flash-check"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s Tests -p 'test_*.py'

if [[ "${1:-}" == "--logic-only" ]]; then exit 0; fi

udid='^[[:xdigit:]]{8}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{12}$'
if ! [[ "${1:-}" =~ $udid ]]; then
    echo "Specify a paired simulator UDID (not a physical device), or --logic-only." >&2
    echo "Optional second UDID: the paired Apple Watch simulator, for the watch UI and monkey tests." >&2
    exit 2
fi
id="$1"
if ! xcrun simctl list devices available | grep -F "($id)" > /dev/null; then
    echo "No accessible simulator matched $id. Check Xcode's simulator storage; the UI suite did not run." >&2
    exit 3
fi
xcodebuild -project BlackBearLocal.xcodeproj -scheme BlackBearLocal -configuration Debug \
    -destination "platform=iOS Simulator,id=$id" -derivedDataPath .build/releaseqa \
    -disableAutomaticPackageResolution -parallel-testing-enabled NO \
    -resultBundlePath "$output/UserJourneys.xcresult" test | tee "$output/xcode.log"

# Apple Watch: dictation through the bundled Flash model + 3-gram LM, then the watch monkey.
watch="${2:-}"
if [[ -n "$watch" ]]; then
    if ! [[ "$watch" =~ $udid ]] || ! xcrun simctl list devices available | grep -F "($watch)" > /dev/null; then
        echo "No accessible watch simulator matched $watch; the watch suite did not run." >&2
        exit 3
    fi
    clip=.build/watch-work/lm-dev/audio/dev01.wav
    ref="$(awk -F'\t' '$1=="dev01"{print $2}' .build/watch-work/lm-dev/dev-ref.tsv 2>/dev/null || true)"
    TEST_RUNNER_BLACKBEAR_WATCH_CLIP="$( [[ -f $clip ]] && echo "$PWD/$clip" )" TEST_RUNNER_BLACKBEAR_WATCH_REF="$ref" \
    TEST_RUNNER_BLACKBEAR_EXPECT_PHONE="${BLACKBEAR_EXPECT_PHONE:-0}" \
    xcodebuild -project BlackBearLocal.xcodeproj -scheme BlackBearWatch -configuration Debug \
        -destination "platform=watchOS Simulator,id=$watch" -derivedDataPath .build/releaseqa \
        -disableAutomaticPackageResolution -parallel-testing-enabled NO \
        -resultBundlePath "$output/Watch.xcresult" test | tee "$output/watch-xcode.log"
fi
