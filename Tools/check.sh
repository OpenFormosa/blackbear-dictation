#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
swiftc -parse-as-library Core/Transcript.swift Tests/CoreChecks.swift -o .build/core-check
.build/core-check
swiftc -parse-as-library WatchApp/FlashCTC.swift WatchApp/FlashBeamSearch.swift Core/WatchPacket.swift Tests/WatchFlashChecks.swift -o .build/watch-flash-check
.build/watch-flash-check
python3 -m unittest discover -s Tests -p 'test_*.py'
xcodebuild -project BlackBearLocal.xcodeproj -scheme BlackBearLocal -destination 'generic/platform=iOS' -derivedDataPath "$PWD/.build/ios" CODE_SIGNING_ALLOWED=NO build
