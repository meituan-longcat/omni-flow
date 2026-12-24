#!/bin/bash
set -euo pipefail

pip3 install librosa
if [[ "${1:-}" == "--forced-aligner" ]]; then
  # Optional Japanese/Korean word segmentation; serving uses SGLang.
  # Korean also needs korean_dict_path pointing to the upstream dictionary.
  pip3 install nagisa soynlp
fi
