#!/bin/bash
# Builds the Core ML speech recognizer helper used by `main.py --asr coreml`.
# Needs Xcode (or the Command Line Tools with Swift 6). Output: native/stasr/.build/release/stasr
# The first build downloads FluidAudio 0.18.3 and takes a few minutes.
set -euo pipefail
cd "$(dirname "$0")"
swift build -c release --product stasr
echo "Built: $(pwd)/.build/release/stasr"
echo "Next: .venv/bin/python main.py --asr-prepare   (downloads the models once and pre-compiles them for the Neural Engine)"
