"""Validate local checkpoints and prepare the launcher's alignment configuration."""

import argparse
import json
import os
from pathlib import Path

import yaml


def checkpoint(root, *, aligner=False):
    root = Path(root)
    for filename in ("config.json", "preprocessor_config.json", "tokenizer_config.json"):
        if not (root / filename).is_file():
            raise ValueError(f"Required checkpoint file missing: {root / filename}")
    config = json.loads((root / "config.json").read_text())
    model_type = str(config.get("thinker_config", {}).get("model_type", ""))
    if aligner != ("forced_aligner" in model_type):
        raise ValueError(f"Wrong checkpoint type for {'aligner' if aligner else 'ASR'}: {root}")
    if not (root / "tokenizer.json").is_file():
        for filename in ("vocab.json", "merges.txt"):
            if not (root / filename).is_file():
                raise ValueError(f"Tokenizer file missing: {root / filename}")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards:
            raise ValueError(f"Empty checkpoint index: {index}")
        for shard in shards:
            if not (root / shard).is_file():
                raise ValueError(f"Checkpoint shard missing: {root / shard}")
    elif not (root / "model.safetensors").is_file():
        raise ValueError(f"No safetensors weights found: {root}")


def prepare(config_path):
    config = yaml.safe_load(Path(config_path).read_text())
    enabled = os.environ.get("OMNI_FLOW_FORCED_ALIGNER_ENABLED", "1").lower()
    if enabled not in ("1", "0", "true", "false", "yes", "no"):
        raise ValueError("OMNI_FLOW_FORCED_ALIGNER_ENABLED must be a boolean")
    enabled = enabled in ("1", "true", "yes")
    checkpoint(os.environ["OMNI_FLOW_MODEL_ROOT"])
    aligner = config["audio_encoder"]["backend_params"]["forced_aligner"]
    aligner["enabled"] = enabled
    if enabled:
        aligner["model_path"] = os.environ["OMNI_FLOW_FORCED_ALIGNER_MODEL_ROOT"]
        checkpoint(aligner["model_path"], aligner=True)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    try:
        config = prepare(args.config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Qwen3-ASR launch validation failed: {error}\n")
    aligner = config["audio_encoder"]["backend_params"]["forced_aligner"]
    print(f"Qwen3-ASR model: {os.environ['OMNI_FLOW_MODEL_ROOT']}")
    print(f"Forced aligner: {aligner['model_path'] if aligner['enabled'] else 'disabled'}")
    if args.output:
        Path(args.output).write_text(yaml.safe_dump(config, sort_keys=False))
    print("Qwen3-ASR checkpoint layout validation passed.")


if __name__ == "__main__":
    main()
