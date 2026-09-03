#!/usr/bin/env bash
set -euo pipefail

AUDIO_DIR="${1:?usage: bash eval.sh /path/to/audio-dir}"
python3 request_concurrent.py --audio-dir "${AUDIO_DIR}" --output output.json --concurrency 16
