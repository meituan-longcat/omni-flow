"""Run pip check with explicit, runtime-tested OmniFlow compatibility exceptions.

Upstream METADATA is preserved. Raw ``pip check`` still reports these exceptions;
this is OmniFlow's installation gate, not a claim that upstream pins are satisfied.
Every other error and every failed compatibility probe remains fatal.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

from packaging.specifiers import SpecifierSet


def compatibility_exception(line: str) -> str | None:
    # Upstream's py3-none wheel retains a cp36-cp36m tag inside WHEEL.
    # The probe verifies that exact packaging defect and exercises its C API.
    if line == "decord 0.6.0 is not supported on this platform":
        return "decord"
    patterns = (
        (
            "descript-audiotools",
            r"descript-audiotools 0\.7\.2 has requirement protobuf<3\.20,>=3\.9\.2, "
            r"but you have protobuf ([0-9.]+)\.",
            ">=6.30,<7",
        ),
        (
            "qwen-tts",
            r"qwen-tts 0\.1\.1 has requirement transformers==4\.57\.3, "
            r"but you have transformers ([0-9.]+)\.",
            ">=5.3,<6",
        ),
    )
    for name, pattern, supported in patterns:
        match = re.fullmatch(pattern, line)
        if match and match[1] in SpecifierSet(supported):
            return name
    return None


def probe(name: str) -> None:
    # Each probe runs in a fresh interpreter. In particular, Qwen's shim must
    # not change the Transformers modules used by another package's probe.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if name == "qwen-tts":
        from omni_flow.examples.qwen3_tts.compat import (
            apply_qwen_tts_transformers_compatibility_patches,
            register_qwen3_tts_hf_config,
        )
        apply_qwen_tts_transformers_compatibility_patches()
        import qwen_tts
        from transformers import AutoConfig

        register_qwen3_tts_hf_config()
        assert qwen_tts.Qwen3TTSModel and qwen_tts.Qwen3TTSTokenizer
        assert AutoConfig.for_model("qwen3_tts").model_type == "qwen3_tts"
    elif name == "decord":
        from importlib.metadata import distribution
        import tempfile

        import decord
        import numpy as np
        from omni_flow.compute_flow.decoder.vae_decoder.video_io import write_rgb_video

        dist = distribution("decord")
        tags = [line for line in dist.read_text("WHEEL").splitlines() if line.startswith("Tag:")]
        assert dist.version == "0.6.0"
        assert tags == ["Tag: cp36-cp36m-manylinux2010_x86_64"]
        assert {file.name for file in dist.files if str(file).endswith(".so")} == {"libdecord.so"}
        with tempfile.TemporaryDirectory(prefix="omni-decord-check-") as tmp:
            path = Path(tmp) / "probe.mp4"
            frames = np.stack([np.full((32, 32, 3), value, dtype=np.uint8) for value in (32, 128, 224)])
            write_rgb_video(path, frames, 5)
            reader = decord.VideoReader(str(path), ctx=decord.cpu(0))
            assert len(reader) == 3
            assert abs(reader.get_avg_fps() - 5) < 0.01
            decoded = reader.get_batch([2, 0, 2]).asnumpy()
            assert decoded.shape == (3, 32, 32, 3)
            assert np.abs(decoded.astype(float) - frames[[2, 0, 2]]).max() <= 4
    elif name == "descript-audiotools":
        import tempfile
        import torch
        from audiotools import AudioSignal
        from audiotools.ml import BaseModel
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from torch.utils.tensorboard import SummaryWriter

        assert BaseModel is not None
        audio = torch.zeros(1, 1, 2048)
        with tempfile.TemporaryDirectory(prefix="omni-audiotools-check-") as tmp:
            path = Path(tmp) / "probe.wav"
            AudioSignal(audio, sample_rate=24000).write(path)
            restored = AudioSignal(path)
            assert restored.audio_data.shape == audio.shape
            writer = SummaryWriter(tmp)
            try:
                writer.add_scalar("compat/protobuf", 1.25, 1)
                writer.add_audio("compat/audio", audio[0], 1, sample_rate=24000)
            finally:
                writer.close()
            events = EventAccumulator(tmp).Reload()
            assert events.Scalars("compat/protobuf")[0].value == 1.25
    else:
        raise ValueError(f"Unknown compatibility probe: {name}")
    print(f"Runtime compatibility probe passed: {name}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=("qwen-tts", "descript-audiotools", "decord"))
    args = parser.parse_args()
    if args.probe:
        probe(args.probe)
        return 0
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True,
    )
    if result.stdout:
        print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr, flush=True)
    if result.returncode == 0:
        return 0
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    accepted = [compatibility_exception(line) for line in lines]
    if result.returncode != 1 or result.stderr.strip() or not lines or not all(accepted):
        print("Dependency check failed: unresolved errors outside the compatibility policy.", file=sys.stderr)
        return 1
    for name in sorted(set(accepted)):
        checked = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--probe", name])
        if checked.returncode:
            print(f"Compatibility exception rejected: {name} failed its runtime probe.", file=sys.stderr)
            return 1
    print("OmniFlow dependency gate passed with explicit compatibility exceptions: "
          + ", ".join(sorted(set(accepted))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
