"""An interrupted CI process must never leave a successful gate receipt."""

import os
from pathlib import Path
import signal
import shutil
import subprocess
import time

import pytest


def copy_build_policy(checkout):
    root = Path(__file__).resolve().parents[4]
    (checkout / "docker").mkdir(parents=True, exist_ok=True)
    for source in (root / "docker").glob("*build*.sh"):
        shutil.copyfile(source, checkout / "docker" / source.name)
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(root / name, checkout / name)
    (checkout / "omni_flow/utils/native_runtime").mkdir(parents=True, exist_ok=True)
    (checkout / "omni_flow/utils/native_sdk").mkdir(parents=True, exist_ok=True)
    manifest = checkout / "omni_flow/data_flow/Cargo.toml"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('[package]\nname="fixture"\nversion="0.1.0"\n')


@pytest.mark.parametrize("second", ["0", "-1", "gpu1"])
def test_two_device_gate_rejects_invalid_selection_before_hardware(tmp_path, second):
    script=Path(__file__).resolve().parents[2] / "scripts/ci_native_device.sh"
    artifact=tmp_path / "gate"
    result=subprocess.run(["bash",str(script),str(artifact)],
        env=dict(os.environ,OMNI_FLOW_V2_CUDA_DEVICE="0",OMNI_FLOW_V2_CUDA_SECOND_DEVICE=second),
        capture_output=True,text=True,timeout=5)
    assert result.returncode==2
    assert "distinct second CUDA ordinal" in result.stderr
    assert not artifact.exists()


@pytest.mark.parametrize("second,device_exit", [(None,0),("1",0),("1",9)])
@pytest.mark.parametrize("add_source", [False,True])
def test_two_device_gate_runs_explicitly_and_propagates_failure(tmp_path,second,device_exit,add_source):
    # Stub hardware/build/output checks only. Execute the real shell to prove
    # opt-in routing and aggregate failure receipts, not hardware correctness.
    source=Path(__file__).resolve().parents[2] / "scripts/ci_native_device.sh"
    checkout=tmp_path / "checkout"
    script=checkout / "omni_flow/data_flow/scripts/ci_native_device.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(source,script)
    copy_build_policy(checkout)
    commands=tmp_path / "bin"
    commands.mkdir()
    stubs={
        "cargo": '#!/bin/bash\nprintf "%s\\n" "$*" >> "$CI_COMMAND_LOG"\n'
                 'if [[ "$CI_ADD_SOURCE" == 1 ]]; then touch "$CI_NEW_SOURCE"; fi\n'
                 'if [[ "$*" == *real_two_device_copy_topologies_and_concurrent_sentinels* ]]; then exit "$CI_DEVICE_EXIT"; fi\n',
        "rg": '#!/bin/bash\nif [[ "$1" == --files ]]; then exec "$CI_REAL_RG" "$@"; fi\nexit 0\n',
        "nvidia-smi": '#!/bin/bash\nexit 0\n',
    }
    for name,body in stubs.items():
        command=commands / name
        command.write_text(body)
        command.chmod(0o700)
    artifact=tmp_path / "gate"
    command_log=tmp_path / "commands.log"
    env=dict(os.environ,PATH=f"{commands}:{os.environ['PATH']}",
        OMNI_FLOW_V2_CUDA_DEVICE="0",CI_COMMAND_LOG=str(command_log),CI_DEVICE_EXIT=str(device_exit),
        CI_REAL_RG=shutil.which("rg"),CI_ADD_SOURCE=str(int(add_source)),CI_NEW_SOURCE=str(checkout / "omni_flow/data_flow/new_test.rs"))
    env.pop("OMNI_FLOW_V2_CUDA_SECOND_DEVICE",None)
    if second is not None:
        env["OMNI_FLOW_V2_CUDA_SECOND_DEVICE"]=second
    result=subprocess.run(["bash",str(script),str(artifact)],env=env,
        capture_output=True,text=True,timeout=10)
    calls=command_log.read_text().splitlines()
    assert len(calls)==(1 if second is None else 2)
    if second is not None:
        assert "--exact --ignored --test-threads=1" in calls[1]
        assert "real_two_device_copy_topologies_and_concurrent_sentinels" in calls[1]
    assert (artifact / "two-device-not-run.txt").exists()==(second is None)
    expected_exit=device_exit or int(add_source)
    assert result.returncode==expected_exit, result.stdout+result.stderr
    assert (artifact / "exit-code.txt").read_text().strip()==str(expected_exit)
    assert (artifact / "completed.txt").exists()==(expected_exit==0)
    if add_source and device_exit==0:
        assert "Source inventory changed" in result.stderr


@pytest.mark.parametrize("gate", ["sdk", "device", "transfer", "kernels"])
def test_terminated_build_is_not_a_completed_gate(tmp_path, gate):
    name = f"ci_native_{gate}.sh"
    script = Path(__file__).resolve().parents[2] / "scripts" / name
    if gate == "sdk":
        # Source hashing is exercised separately below. Keep this signal test
        # independent of the size and I/O speed of the live checkout.
        checkout = tmp_path / "checkout"
        isolated = checkout / "omni_flow/data_flow/scripts" / name
        isolated.parent.mkdir(parents=True)
        shutil.copyfile(script, isolated)
        copy_build_policy(checkout)
        (checkout / "sglang/python").mkdir(parents=True)
        script = isolated
    commands = tmp_path / "bin"
    commands.mkdir()
    entered = tmp_path / "build-entered"
    cargo = commands / "cargo"
    cargo.write_text('#!/bin/bash\n: > "$CI_BUILD_ENTERED"\nexec sleep 60\n')
    cargo.chmod(0o700)
    # Hardware/SDK probes are isolated command stubs: this test exercises the
    # real shell lifecycle and signal trap, not CUDA or transfer correctness.
    for name, output in {
        "nvidia-smi": "",
        "ldd": "",
        "nm": "\n".join(f"0 T {symbol}" for symbol in (
            "createTransferEngine", "registerLocalMemory", "submitTransfer",
            "getTransferStatus", "omniFlowCompletionABI", "omniFlowTransportABI",
            "omniFlowSliceCounts")),
    }.items():
        command = commands / name
        command.write_text(f"#!/bin/bash\nprintf '%s\\n' '{output}'\n")
        command.chmod(0o700)
    library = tmp_path / "transfer.so"
    library.touch()
    artifact = tmp_path / "gate"
    env = dict(os.environ, PATH=f"{commands}:{os.environ['PATH']}",
               CI_BUILD_ENTERED=str(entered), OMNI_FLOW_V2_CUDA_DEVICE="0",
               OMNI_FLOW_V2_TRANSFER_LIBRARY=str(library),
               OMNI_FLOW_V2_TRANSFER_PROTOCOL="tcp", OMNI_FLOW_V2_NATIVE_DEVICE_TESTS="0",
               OMNI_FLOW_V2_PYTHON=str(cargo) if gate == "kernels" else "python3")
    with (tmp_path / "output.log").open("w") as log:
        process = subprocess.Popen(["bash", str(script), str(artifact), "cpu"],
                                   env=env, stdout=log, stderr=log,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + 20
            while not entered.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert entered.exists(), (tmp_path / "output.log").read_text()
            os.killpg(process.pid, signal.SIGTERM)
            assert process.wait(timeout=10) != 0
            assert (artifact / "exit-code.txt").read_text().strip() == "143"
            assert not (artifact / "completed.txt").exists()
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)


@pytest.mark.parametrize("add_source", [False, True])
@pytest.mark.parametrize("mode", ["cpu", "cuda", "full"])
def test_completed_gate_requires_unchanged_source_inventory(tmp_path, add_source, mode):
    # Exercise the real gate control flow, with trivial build/test commands in
    # an isolated checkout. This tests receipts, not native runtime behavior.
    source = Path(__file__).resolve().parents[2] / "scripts/ci_native_sdk.sh"
    checkout = tmp_path / "checkout"
    script = checkout / "omni_flow/data_flow/scripts/ci_native_sdk.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(source, script)
    copy_build_policy(checkout)
    (checkout / "sglang/python").mkdir(parents=True)
    commands = tmp_path / "bin"
    commands.mkdir()
    cargo = commands / "cargo"
    cargo.write_text(
        '#!/bin/bash\nmkdir -p "$CARGO_TARGET_DIR/release" "$CARGO_TARGET_DIR/daemon-release"\n'
        'touch "$CARGO_TARGET_DIR/daemon-release/omni-data-flow-v2" '
        '"$CARGO_TARGET_DIR/release/libomni_flow_data_flow_v2_native.so"\n'
    )
    python = commands / "ci-python"
    python.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$*" >> "$CI_COMMAND_LOG"\n'
        'if [[ "$1" == -m && "$CI_ADD_SOURCE" == 1 ]]; then\n'
        '  touch sglang/python/new_hook.py\nfi\nexit 0\n'
    )
    cargo.chmod(0o700)
    python.chmod(0o700)
    artifact = tmp_path / "gate"
    command_log = tmp_path / "commands.log"
    library = tmp_path / "transfer.so"
    library.touch()
    env = dict(os.environ, PATH=f"{commands}:{os.environ['PATH']}",
               OMNI_FLOW_V2_PYTHON=str(python), OMNI_FLOW_V2_BUILD_PROFILE="release",
               CARGO_TARGET_DIR=str(tmp_path / "target"),
               OMNI_FLOW_V2_TRANSFER_LIBRARY=str(library), CI_COMMAND_LOG=str(command_log),
               CI_ADD_SOURCE=str(int(add_source)))
    result = subprocess.run(["bash", str(script), str(artifact), mode],
                            env=env, capture_output=True, text=True, timeout=20)
    calls = command_log.read_text().splitlines()
    for suite in ("client", "model", "grants", "kv_sequence",
                  "page_forward", "resources", "handoff", "media", "diffusion"):
        matches = [call for call in calls if f"test_native_{suite}.py " in call]
        assert len(matches) == 1, calls
        call = matches[0]
        cuda_suite = suite in {"client", "model", "grants", "page_forward", "resources", "diffusion"}
        assert ("--cuda" in call) == (mode != "cpu" and cuda_suite)
        assert ("--tcp" in call) == (mode == "full" and suite in {"resources", "media"})
    assert any("test_native_preload.py " in call for call in calls) == (mode == "full")
    pytest_calls=[call for call in calls if call.startswith("-m pytest -q ")]
    assert len(pytest_calls)==2, calls
    for target in ("test_terminal_output_fields.py", "test_request_cache_forward_errors.py",
                   "test_request_cache_schedule_buffers.py", "test_request_cache_direct_inputs.py",
                   "test_generation_emission.py",
                   "omni_flow/compute_flow/diffusion", "test_terminal_output_fields.py"):
        assert target in pytest_calls[1], pytest_calls
    assert (artifact / "exit-code.txt").read_text().strip() == str(result.returncode)
    assert (artifact / "completed.txt").exists() is not add_source
    if add_source:
        assert result.returncode != 0
        assert "Source inventory changed" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
