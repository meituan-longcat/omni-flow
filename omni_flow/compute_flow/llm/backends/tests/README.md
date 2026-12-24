# Backend migration tests

- `sglang/`: SGLang adapter, scheduler integration, and engine contracts.
- This directory: shared backend contracts, native MM/PD fixtures, and `run_llm_backend_gpu.py`, which supports SGLang retained generation.

Run tests in the shared SGLang virtual environment. The native extension stage and engine source paths must be supplied by the test launcher. Environment preparation belongs in launchers rather than product code.

Example, from the repository root after configuring that environment:

```sh
"$PYTHON" -m pytest --noconftest --import-mode=importlib -q omni_flow/compute_flow/llm/backends/tests/sglang/test_sglang_*.py
```

GPU runners require explicit model/native-library arguments; consult `--help`. Kernel numerical checks retain their original tolerances and GPU requirements. Moving a test does not establish new GPU or model validation evidence. Upstream tests using upstream private fixtures remain with their engine; migration-only standalone tests belong here.

## Test ownership

The former `compute_flow/backends` package now lives under
`compute_flow/llm/backends`. The LLM router accepts SGLang;
Entry and shared numerical components continue to reuse SGLang utilities.

- `mm/` tests the LLM side of native request preparation, request-cache handoff
  and output callbacks.
- `sglang/` contains engine integration probes, including the
  standalone `--library` / `--daemon` probes formerly under Data Flow.
- `native_mm_fixture.py` reuses Data Flow's real daemon harness; native MM
  allocation, transport and lifecycle tests remain in `data_flow/v2/tests`.
- `native_backend_fixture.py` is the scripted-engine fixture, not a substitute
  for native IO or physical-completion verification.
