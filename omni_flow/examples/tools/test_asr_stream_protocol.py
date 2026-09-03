from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys

import pytest

from omni_flow.examples.tools.asr_stream_protocol import (
    ASRStreamProtocolError,
    parse_stream,
    validate_frames,
)


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ([b"not-json\n", b'{"kind":"finish","data":{}}\n'], "invalid NDJSON"),
        ([b"[]\n", b'{"kind":"finish","data":{}}\n'], "must be an object"),
        ([b'{"kind":"mystery","data":{}}\n', b'{"kind":"finish","data":{}}\n'], "unknown frame kind"),
        ([b'{"kind":"error","data":"bad"}\n', b'{"kind":"finish","data":{}}\n'], "server error"),
        ([b'{"kind":"wait","data":{}}\n'], "exactly one finish"),
        ([b'{"kind":"finish","data":{}}\n', b'{"kind":"finish","data":{}}\n'], "exactly one finish"),
        ([b'{"kind":"finish","data":{}}\n', b'{"kind":"wait","data":{}}\n'], "terminate the stream"),
    ],
)
def test_parse_stream_fails_closed(lines, message):
    with pytest.raises(ASRStreamProtocolError, match=message):
        parse_stream(lines)


def test_validate_frames_rejects_non_object_and_unknown_kind():
    with pytest.raises(ASRStreamProtocolError, match="must be an object"):
        validate_frames([[], {"kind": "finish", "data": {}}])
    with pytest.raises(ASRStreamProtocolError, match="unknown frame kind"):
        validate_frames([
            {"kind": "unknown", "data": {}},
            {"kind": "finish", "data": {}},
        ])


def test_command_filter_withholds_bad_stream_even_if_finish_is_valid():
    script = Path(__file__).resolve().with_name("asr_stream_protocol.py")
    completed = subprocess.run(
        [sys.executable, str(script)],
        input='not-json\n{"kind":"finish","data":{}}\n',
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "invalid NDJSON" in completed.stderr


def test_command_filter_emits_only_complete_validated_stream():
    script = Path(__file__).resolve().with_name("asr_stream_protocol.py")
    completed = subprocess.run(
        [sys.executable, str(script)],
        input=(
            '{"kind":"wait","data":{"output_text":"hello"}}\n'
            '{"kind":"finish","data":{"full_output_text":"hello"}}\n'
        ),
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.count("\n") == 2
    assert '"kind":"finish"' in completed.stdout


@pytest.mark.parametrize(
    "relative_script",
    [
        "llama_moe_asr/request.sh",
        "qwen3_asr/request.sh",
        "whisper_asr/request.sh",
    ],
)
def test_raw_asr_request_shell_rejects_bad_line_before_valid_finish(
    tmp_path, relative_script
):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_curl = fake_bin / "curl"
    fake_curl.write_text(
        "#!/bin/sh\nprintf '%s\\n' \"$FAKE_CURL_RESPONSE\"\n",
        encoding="utf-8",
    )
    fake_curl.chmod(0o755)
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"offline protocol fixture")
    examples = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment.update({
        "PATH": f"{fake_bin}{os.pathsep}{environment['PATH']}",
        "OMNI_CI_PYTHON": sys.executable,
        "FAKE_CURL_RESPONSE": (
            'not-json\n{"kind":"finish",'
            '"data":{"full_output_text":"looks valid"}}'
        ),
    })
    completed = subprocess.run(
        ["bash", str(examples / relative_script), str(audio)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "invalid NDJSON" in completed.stderr
