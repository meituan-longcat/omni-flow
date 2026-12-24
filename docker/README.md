# Environment installation

## SGLang 1.0.0 / CUDA 12.9 image definition

The primary CUDA 12.9 Python 3.12 image definition:

- `docker/Dockerfile`: Shared OmniFlow + SGLang `1.0.0` runtime (`/opt/sglang-cu129`,
  `/etc/sglang/sglang.env`, `/opt/sglang-cu129/.env`), unified on Mooncake `0.3.14`
  (both `mooncake-transfer-engine==0.3.14` and the patched standalone C++
  `libtransfer_engine.so`), multi-SM CUDA 12.9 kernels (`sglang-kernel==0.4.11`,
  `sgl-fa3==0.1.0`, `sgl-flash-mla==1.0.5`, `sgl-deep-gemm==0.2.9`,
  `sgl-deep-ep==0.1.2.post1`, `flashinfer==0.7.4`, `flash-attn==2.8.3.post2`,
  `apex==0.1`, `torchao==0.18.0`, `ray==2.60.0`).

`docker/Dockerfile` builds the
pinned CUDA 12.9 environment, then uses the checkout and shared native domain
builder to install OmniFlow. No local virtualenv or prebuilt wheel is copied. On a builder configured to authenticate to the internal Git repositories
from `RUN` instructions:

```bash
docker build -f docker/Dockerfile \
  -t omni-flow:sglang100-cu129 .

```

The default Python environment is `/opt/sglang-cu129` (Python 3.12, aligned with SGLang’s default series,
Torch 2.14.1 from conda-forge, CUDA 12.9), reusing the base CUDA toolkit.
The image uses its installed GCC 14 toolchain. Workers inherit the default
Python environment unless an interpreter is explicitly selected at startup.
Runtime compiler settings are also included in `/etc/sglang/sglang.env`, because
CUDA JIT compilation continues after the image has been built.

This is still a build candidate: full image construction and the complete migration
CI have not been accepted. The default SGLang source pin includes the published
OmniFlow integration and tensor all-reduce conversion fix. Package/import checks
and selected model regressions do not replace full image and integration acceptance.

### Matched multi-rank control build

The GPU image enables `OMNI_FLOW_BUILD_TORCH_COLLECTIVE=1` in the shared
`docker/build_native.sh` SDK build. It binds `OMNI_FLOW_TORCH_PREFIX` to the
installed Conda prefix `/opt/sglang-cu129`, including its C++ headers and libraries.
Local source builds can enable the same capability and must explicitly select
this prefix when Torch headers are installed outside the Python package.
`OMNI_FLOW_PYBIND11_INCLUDE_DIR` selects headers matching the loaded Torch registry.

`OMNI_FLOW_TORCH_COLLECTIVE_INSTALL_DIR` installs the compiled collective library
at a permanent absolute path embedded in the SDK. The image uses
`/opt/omni-flow-native/lib` and loads its ABI after removing the Cargo build cache.
This import check is separate from the actual TP2 Gloo and model regression gates.

### Compiler and runtime checks

OmniFlow Rust components dynamically link `libtcmalloc_minimal` for their default
CPU heap, including extensions and standalone clients/daemons. The image installs
`gperftools-devel`; source-build hosts need the equivalent development package
and the runtime library. This does not change CUDA or MM resource-pool allocation.
Native wheels use the Linux platform tag and retain that external dependency;
the shared build wrapper skips auditwheel repair so wheels cannot bundle separate
tcmalloc copies. These wheels are for the matching deployment environment.

The image compiles a C++20 `std::bit_cast` probe (including Torch headers) with
nvcc before dependency builds, then compiles a cuBLAS header probe after SDK
header installation. These checks use the configured GCC host compiler and fail
the build when that toolchain/header combination is unusable.

After `build_native.sh all`, import checks cover the Lance, MiniCPM-o and
PersonaPlex extensions as well as the shared native modules.
`OMNI_FLOW_NATIVE_LIBRARY` points to a verified symlink to the actual installed
Data Flow extension, including wheels that wrap their extension in a package.
The image sets `RAY_enable_worker_prestart=0` and
`RAY_prestart_worker_first_driver=0` to avoid eager worker import bursts; workers
are still created on demand with the declared resource and concurrency budgets.
These environment defaults can be overridden when launching a container.

These additions are a reviewed collaboration checkpoint. Local virtualenv
compiler/import checks do not validate the image: clean image construction,
base-entrypoint behavior, runtime JIT and all example CI inside the resulting
container remain required. No complete image build has been accepted.

### CUDA 12.9 build coverage

The image carries the previously exercised virtualenv build steps directly:
SGLang (including its Rust extensions), sglang-kernel with FA3, DeepEP,
DeepGEMM's TVM-FFI extension, TorchVision, TorchAudio, TorchCodec,
FlashAttention 2, Apex and TorchAO are built from pinned upstream sources
against the selected Torch/CUDA ABI. FlashInfer uses its matching cu129 JIT
cache; its startup JIT still requires the SDK. Missing cuBLAS development
headers are downloaded from NVIDIA's pinned CUDA 12.9 redistribution with
SHA-256 verification, without replacing the selected runtime libraries.

The native domain build includes the shared SentencePiece encoder:
`sentencepiece`/`sentencepiece-sys` 0.14.0 statically build the vendored C++
0.2.1 engine with GCC 14 and CMake 4.4.5. It needs no system SentencePiece
or protobuf compiler. Cargo's lockfile pins the Rust dependencies, and
`MAX_JOBS` also bounds the CMake build. Redis is source-built at the pinned
version; the patched Mooncake transfer library is rebuilt in the image.
Ray and Python/Rust tokenizers are pinned in the same installation flow.

Image construction records conda packages, pip packages, RPM versions, source
revisions and wheel/header hashes under `/opt`. A successful local component
build does not establish a successful clean image build: that gate remains
pending, as does the final complete model regression.

## Local installation

```bash
bash docker/install.sh                 # shared packages, then all example installers
bash docker/install.sh --no-examples   # shared packages only
bash docker/install.sh --list-examples # list example installers without installing
source omni_flow/deploy/create_env.sh
omni-flow --help
python -m pip check
```

The installer selects `PYTHON` (default `python3`), installs `setup.py` in editable
mode, builds the Rust control-flow runtime, installs Redis, and runs smoke checks. Existing compatible
Python packages are reused. A TorchAudio wheel with the wrong CUDA version is
replaced with one matching Torch; `OMNI_FLOW_TORCH_INDEX_URL` overrides its index.
Without system write permission, pip uses the current user's site-packages.
Redis smoke-check failures stop installation after cleaning up the owned child process.

Video CI also installs `imageio-ffmpeg` through `setup.py`. Cosmos3 input
preparation uses its portable executable when `ffmpeg` is absent from `PATH`;
an explicit `--ffmpeg` override must resolve successfully. The Docker image
installs `ffmpeg` in its default environment through conda-forge.

The installer discovers `omni_flow/examples/*/install.sh` and runs each from its
own directory. It stops at the first failure and reports the example name.
`OMNI_FLOW_INSTALL_ALL_EXAMPLES=0` also disables example installation.
`install.sh` builds the Control Flow runtime (`omni_flow/control_flow`),
preprocessing extension (`omni_flow/compute_flow/preprocess/native`), V2 Data Flow
client extension (`omni_flow/utils/native_sdk`), and MM daemon. There is
no implicit Python runtime/tokenization fallback. Building these components does
not imply complete model or cluster acceptance.

## Shared and model-specific packages

Common audio, configuration, ONNX, diagnostics, Mooncake, and Triton client dependencies
are declared in `setup.py`. The eight original example installers are now:

| Example | Remaining installation |
| --- | --- |
| qwen3_asr | Removed; librosa is in setup.py |
| fish_speech_s2_pro | Descript codec packages and model import probe |
| minicpmo_4_5 | s3tokenizer and stepaudio2-minicpmo |
| qwen3_tts | qwen-tts, compatibility probe, and optional system SoX |
| longcat_next | Model-specific FlashAttention wheel and CUDA validation |

The shared dependencies include pytest and pytest-asyncio for example CI and
repository tests. LongCat-Next preserves the selected Torch runtime and probes
FlashAttention execution when a CUDA device is available; the cu129 runtime has
passed this probe. Fish Speech's Descript packages
have legacy protobuf metadata and retain their explicit `--no-deps` installation.
Qwen-TTS 0.1.1 likewise pins Transformers 4.57.3 upstream; OmniFlow applies its
existing Transformers 5.x shim. Shared dependencies, including Accelerate 1.12.0,
are installed by setup.py before these examples. Their installers try the internal
index first and public PyPI separately when needed.
The shared environment checks do not claim all model-specific installers or model
inference have been validated.

The final installer, Triton installer, and Dockerfile use
`python docker/check_dependencies.py`. This runs `pip check` and rejects every
error except these explicit, runtime-checked compatibility combinations:

- descript-audiotools 0.7.2 with protobuf >=6.30,<7: audio I/O and a real TensorBoard
  protobuf write/read probe must pass.
- qwen-tts 0.1.1 with Transformers >=5.3,<6: the existing shim, package imports,
  and HF config registration must pass. Processor/tokenizer checks were also run
  with the mounted checkpoint against Transformers 5.3.0 and 5.6.0.
- decord 0.6.0: its public `py3-none` wheel retains a Python 3.6 ABI tag inside
  `WHEEL`. The gate verifies that exact metadata and native-library layout, then
  checks video decoding, frame rate, and repeated/out-of-order frame selection.

Upstream package metadata and the shared protobuf version are preserved. Raw
`pip check` still reports the applicable declared conflicts when these packages are
installed; the OmniFlow gate prints them and the verified exceptions explicitly.
This is not a blanket suppression of pip failures or a substitute for model CI.

## Triton in the shared Python environment

```bash
bash docker/install_triton_server.sh
# Or include it in the main installation:
OMNI_FLOW_INSTALL_TRITON=1 bash docker/install.sh --no-examples
```

The internal Triton r23.02/Python 3.12 installer supports Ubuntu 22.04 and MTOS
22.03 on x86_64. It uses `PYTHON_BIN` (default `python3.12`) for client packages
and the embedded backend; it does not create a virtual environment. Install the
shared OmniFlow dependencies first. At launch, the wrapper selects the default
`python3` on `PATH`, or `OMNI_FLOW_PYTHON_BIN` when explicitly set, and resolves
that interpreter's library and import paths. No developer virtualenv path is
saved as the runtime default.

Triton requires the NumPy 1.x ABI. `setup.py` therefore pins NumPy 1.26.4 and
OpenCV below 4.12, whose newer releases require NumPy 2.x. Existing protobuf 6.x
and gRPC are preserved; the clients' old gRPC extras are replaced with explicit
compatible runtime dependencies.

The runtime prefix defaults to `/opt/tritonserver` when writable, otherwise
`~/.local/omni-flow/tritonserver`; override it with `TRITON_INSTALL_PATH`.
A complete existing runtime is reused when `tritonserver` is executable and
both Triton clients import in the selected Python environment. Set
`TRITON_FORCE_REINSTALL=1` to replace it explicitly; an incomplete prefix is
repaired instead of being silently accepted.
A `tritonserver` command link is published after inference verification passes.
MTOS reuses installed libraries and extracts missing RE2/libb64/DCGM libraries
locally. Redis likewise supports a rootless installation under
`~/.local/omni-flow/redis`; its MTOS build needs curl, tar, make and gcc.

## Package indexes and Docker

Internal PyPI is tried first, then public PyPI separately if resolution fails.
Use `OMNI_FLOW_PYPI_INDEX_URL` and `OMNI_FLOW_PYPI_FALLBACK_INDEX_URL` to override;
set the latter to an empty string to disable public fallback. For external
traffic, use `OMNI_FLOW_HTTP_PROXY` / `OMNI_FLOW_HTTPS_PROXY`. Internal `no_proxy`
domains should use suffixes such as `.example.internal`, not shell wildcards.

Build from the repository root with a working Docker/BuildKit builder:

```bash
docker build -f docker/Dockerfile -t omni-flow:ci .
```

The root `.dockerignore` excludes local CI artifacts, Git metadata, Python test
caches and Rust build outputs. Source files, model configurations, CI fixtures,
baseline media and example installer wheels remain available to the build.
SGLang is fetched once from `SGLANG_REF` (default `master`); the application links to
that same source tree, and the resolved commit is printed in the build log.
Use `--build-arg SGLANG_REF=<commit>` for a reproducible revision. To refresh
`master` when its fetch layer is already cached, build with `--no-cache`.
The runtime wheel records version 0.5.22. OmniFlow
requirements come from the build context's `setup.py`, eliminating the separate
older dependency checkout. Changes to application code reuse the completed
Torch/kernel layer.

The image retains `CUDACXX`, `CUDAToolkit_ROOT`, `NVCC_CCBIN` and `CUDAHOSTCXX`
for runtime JIT compilation with GCC 14. The build compiles a CUDA C++20
`std::bit_cast` probe and loads nvJPEG without a GPU. Both Conda media-library
locations and CUDA's runtime-library directory are on `LD_LIBRARY_PATH`.
Compiler versions are recorded in `/opt/omni-cuda-toolchain.txt`.
Ray startup authentication is adapted in `omni_flow/deploy/ray_startup_env.py`,
with an offline check in `docker/verify_env.py`. Cross-host startup carries the
resolved mode and token-file path; each node must have the assigned credential
file. Ray's installed package is unchanged, and no cluster token is baked into
the image.
Automatic CPU placement first attempts GPU-local NUMA cores. If the container's
allowed CPU pool cannot satisfy that partition, the shared launcher warns and
replans within the allowed pool, retaining locality preference, SMT siblings and
the reserved CPU budget. Explicit affinity masks remain strictly validated.

Build arguments are `BASE_IMAGE`, `SGLANG_REPO`, `SGLANG_REF`,
`APEX_COMMIT`, `MAX_JOBS`, `PYTHON_VERSION` (SGLang default 3.12),
`RUST_VERSION` (1.100.0), `REDIS_VERSION` (8.10.3), `REDIS_SHA256`,
`FLASH_ATTN_CUDA_ARCHS`, and the standard proxy
arguments. The default proxy is `<your-proxy-url>`; override it for your
builder. Proxy values are not persisted as runtime ENV. Micromamba is pinned and
checksum verified. Native wheels and Conda package identities are recorded
under `/opt/*-sha256.txt`, `/opt/sglang-conda-explicit.txt` and
`/opt/sglang-pip-freeze.txt`; intermediate native build directories are removed.

The image includes Control/Entry/preprocessing, MM/client and example native
extensions, CUDA layout kernels, the patched TransferEngine SDK and Redis.
A native import check catches missing model input extensions before deployment.
Python and Rust tokenizers both use 0.23.2. Source-built Torch extensions share
Torch 2.14.1, CUDA 12.9 and the selected C++ runtime; CUDA 13 kernel wheels are
not substituted. The upstream Mooncake Python package is 0.3.13.post1; the
independently built native service SDK uses the repository's checksum-pinned
0.3.13.post1 source and applies the repository's transport patches, including
deterministic defaults for fields compared during metadata refresh. The image
records its native library and patch hashes in `/opt/omni-flow-transfer-sha256.txt`.

Runtime scripts use the default `python3` on PATH; no developer virtualenv is
selected by repository defaults. Set `OMNI_FLOW_PYTHON_BIN` at startup to select
an interpreter, or `OMNI_FLOW_LLM_PYTHON` for a worker-specific override. The
image installs all dependencies itself. Local regression overlays stay in
ignored artifacts and are not copied into the image. This host has no usable
Docker builder, so a complete image build remains unverified.
After building, run `python docker/verify_env.py --cuda` inside a GPU container,
then the selected model CI suites. Do not treat source checks as image or model
acceptance.

## Native workspace and domain builds

The first-party Rust code uses one root `Cargo.toml` and one `Cargo.lock`.
The workspace contains 49 crates. Default members select framework libraries,
not example applications or Python-only extensions.

| Group | Crates / artifacts |
| --- | --- |
| `control` | Framework-only Control/Entry Python integration, without examples |
| `data` | MM daemon and command-line tools |
| `sdk` | Shared MM/Compute Python SDK integration in `omni_flow/utils/native_sdk` |
| `compute` | Entry, graph/realtime adapters, Compute IO, LLM and preprocessing |
| `examples` | Example application bundle and 12 native business adapter wheels |
| `all` | Application bundle, preprocessing, SDK, MM binaries and business adapters |

Framework crates do not depend on examples. `examples/native_bundle` is the
application composition: it statically registers the 21 native example entries.
Both that bundle and the framework-only build publish the **same**
`omni-flow-control` distribution and `omni_flow.control_flow._native`
module; build/install exactly one composition. `all` chooses the bundle, while
`control` and `install.sh --no-examples` choose the framework-only wheel. A later
installation replaces the earlier composition. There is no import fallback from
framework code into examples, and no Rust trait object crosses a cdylib boundary.
The framework's `python` feature exposes registration to a statically linked
application; its `extension-module` feature additionally owns the standalone
`PyInit__native` symbol. The bundle enables only `python` on that dependency.

The MM/Compute Python classes are mutually connected by retained session,
sequence and cancellation owners. They remain one shared SDK cdylib rather than
creating duplicate type/registry authorities in separate libraries. Its crate
is `omni-flow-python-sdk`; `omni_flow_data_flow_v2_native` remains its public
Python import ABI. Data Flow core/daemon do not depend on this integration crate.
Future independent SDK bindings must use the existing versioned service ABI.

```bash
cargo fetch --locked
bash docker/build_native.sh all --offline
OMNI_FLOW_RUST_BUILD_MODE=fast bash docker/build_native.sh control --offline
OMNI_FLOW_RUST_BUILD_MODE=fast bash docker/build_native.sh sdk --offline
OMNI_FLOW_RUST_BUILD_MODE=fast bash docker/build_native.sh client --offline
OMNI_FLOW_RUST_BUILD_MODE=fast bash docker/build_native.sh data --offline
bash docker/build_native.sh compute
bash docker/build_native.sh examples

bash docker/rust_build.sh cargo check --locked
bash docker/rust_build.sh cargo test --locked -p omni-flow-control-core
bash docker/rust_build.sh maturin --locked \
  --manifest-path omni_flow/compute_flow/entry/preprocess/native/Cargo.toml --out /tmp/wheels
```

`client` builds the independent `omni_flow_client_native` Python bindings and both command frontends,
`omni-benchmark-client` and `omni-framework-benchmark`, without building example
extensions, the MM/Compute SDK or Data Flow daemons. `docker/install.sh` installs
the client wheel separately after the MM/Compute SDK, checks its live
HTTP/WebSocket ABI and installs both commands into the selected Python's
scripts directory, including with `--no-examples`. To rebuild only those commands
after installing matching client bindings, run `PYTHON=/path/to/python bash
docker/install_client_binaries.sh`; it honors the shared Cargo cache and
`OMNI_FLOW_RUST_BUILD_MODE` (`release`, `fast`, or `dev`).

`all` builds sequentially under one Cargo job budget, reusing linked dependencies,
and stops on the first error. Avoid `cargo test --workspace --all-features`:
PyO3 `extension-module` and embedding test binaries have different libpython
link requirements. Python integration gates load independently built extensions.
The SGLang submodule remains a separate workspace and toolchain boundary.

### Profiles

| Profile | Optimization | LTO | Codegen units | Incremental | Panic |
| --- | --- | --- | ---: | --- | --- |
| `dev` / `test` | 0, assertions enabled | off | Cargo default | yes | unwind |
| `release` | 3 | thin | 16 | no | unwind |
| `fast` | 3 | off | 16 | yes | unwind |
| `daemon-release` | inherits release | thin | 16 | no | abort |
| `daemon-fast` | inherits fast | off | 16 | yes | abort |

Development debug information uses level 1 (line/function information, fewer
variable details). Release switches the previous per-component fat LTO / single
codegen-unit configurations to shared thin LTO and 16 codegen units. Optimization
level 3, arithmetic checks and floating-point flags are not relaxed. Thin LTO
retains cross-crate optimization while enabling more parallel compiler work.
This changes generated machine code and still requires model performance CI before
production acceptance. `fast` is for development iteration, not a validated
inference-performance replacement. The installer and domain builder explicitly
use the abort profile for the MM daemon; direct daemon builds should use
`cargo build --profile daemon-release -p omni-flow-data-flow-v2 --bins`.

Cargo documents [workspace sharing](https://doc.rust-lang.org/cargo/reference/workspaces.html)
and [profile tradeoffs](https://doc.rust-lang.org/cargo/reference/profiles.html).
The unified lockfile is seeded from existing locks, without fetching newer
versions. Patch versions converge to libc 0.2.189, smallvec 1.16.2 and
zerocopy/zerocopy-derive 0.8.57; each already existed in a previous lockfile.

### CPU budget and cache

`source docker/build_env.sh` sets build-only defaults for Cargo,
CMake and PyTorch extension backends. `OMNI_FLOW_BUILD_JOBS` defaults to available
CPUs, bounded by visible cgroup v1/v2 quotas (42 here), including quotas ignored by
older `nproc`. Specific `CARGO_BUILD_JOBS`, `CMAKE_BUILD_PARALLEL_LEVEL`, and
`MAX_JOBS` overrides take precedence. Set a smaller budget on memory-limited or
shared hosts. Runtime OMP/MKL/Torch thread settings are unaffected. This budget
is also used by Redis, Triton's LevelDB and the native TransferEngine SDK build;
`OMNI_FLOW_V2_BUILD_JOBS` remains the SDK-specific override.

`rust_build_env.sh` adds a persistent Cargo target directory:
`${XDG_CACHE_HOME:-${TMPDIR:-/tmp}/omni-flow-build-$(id -u)}/omni-flow-rust/<checkout-path-hash>/target`.
It survives installer cleanup; `/tmp` can be cleared at reboot. Set
`OMNI_FLOW_RUST_CACHE_DIR` to a persistent **local SSD** directory, or set
`CARGO_TARGET_DIR` explicitly. Existing per-component installer target overrides
remain supported. Source this file before direct `cargo`/`maturin` commands to
reuse the same cache; without it, Cargo uses the root workspace's `target/`.
Domain wheel output defaults to `$CARGO_TARGET_DIR/wheels/<mode>` and can be
changed with `OMNI_FLOW_NATIVE_WHEEL_DIR`.

The canonical `docker/Dockerfile` remains Kaniko-compatible. With BuildKit,
use the cache frontend, which derives its recipe from that same Dockerfile:

```bash
python docker/build_cached_image.py -- --load -t omni-flow:local
# Inspect the exact generated recipe without running a builder.
python docker/build_cached_image.py --print
```

It mounts persistent Cargo registry/git and separately locked OmniFlow, SGLang
and libtorch radix-tree target caches. Target architecture, compiler/toolchain and Python versions
scope target cache IDs. The target cache is excluded from the resulting image;
the copied daemon binaries, installed wheels and original acceptance checks
remain unchanged. BuildKit cache mounts belong to the builder; registry cache
export alone does not transfer their contents to another builder.
Native CI retains private target defaults; callers may supply a reusable target
for a serialized lane. Root manifest/lock and actual SDK sources must be frozen
alongside binaries. SGLang's release settings and extension set are unchanged.

Both shared Rust frontends emit `target/cargo-timings/` reports. Compare cold
**target**, unchanged rebuild, and edited-source rebuild separately. Wheel
packaging and installation are outside Cargo's compile timing. Use fresh cache
paths for cold measurements instead of deleting another task's shared cache.

### Validation records

The initial isolated preprocessing experiment (before workspace merging) used
Rust 1.98.1, maturin 1.15.0, CPython 3.12 and 42 jobs on local NVMe. Cold release
compiles took 54.20/54.67 s; cold fast compiles took 16.73/16.53 s. Both unchanged
rebuilds took 0.07 s inside Cargo. This is not a whole-repository speedup claim.
The subsequent full-workspace comparison is recorded below.

The whole native compile comparison used source `5fccfb5c`, the same toolchain,
42 jobs, local NVMe targets and `--offline --locked --timings`. Each variant
started with an empty target; registry/OS caches were warm. The candidate uses
the final unified lockfile above. Commands built Control Flow (`--features python
--lib`), preprocessing (`--lib`), Data Flow Python (`--lib`), then all MM binaries
(`--bins`), in installer order. The baseline used each original manifest and
`--release`; the candidate used shared release and `daemon-release` for binaries.

| Component | Original (s) | Unified workspace (s) |
| --- | ---: | ---: |
| Control Flow | 311.23 | 97.06 |
| Preprocessing | 54.30 | 18.75 |
| Data Flow Python | 173.24 | 76.41 |
| MM binaries | 220.41 | 60.95 |
| Total | 759.18 | 253.17 |

This run reduced compile wall time by 66.7% (3.0x speedup). It combines dependency
reuse and profile changes; it does not attribute the gain to either alone. The
machine was shared, and this is one full cold-target pair, not a statistical
benchmark or a model inference performance claim. Wheel packaging/install time
is excluded. Cargo HTML timing reports and per-command logs were retained under
`/tmp/omni-build-full-{baseline,final}/cargo-timings/` and
`/tmp/omni-build-{baseline,final}-*.log` on the validation host.

Integration acceptance used latest upstream `38683325` (its diffusion migration
changes no Rust manifests or Rust sources). `cargo check --workspace --all-targets
--offline --locked` passed. Root Rust tests passed 1564 cases with 17 ignored;
the build/installer/CI policy tests passed 36 cases. All three actual maturin
wheels and all MM binaries built successfully. Control/native tokenizer/benchmark
integration passed 30 cases.

The CPU provider lane exercised 12 real daemon/extension suites: 194 cases passed
and 36 device/transport cases were skipped. The same suites were run with original
release artifacts for comparison. Compute adapter CI passed 879 cases and 347
subtests in both configurations. Data Flow Python adapter CI remains red in the
upstream baseline: both configurations have the same 34 failing and 4 erroring
test identities, with 346 passed, 2 skipped and 15 subtests passed. The causes are
obsolete adapter/mock interfaces (`NativeOperationFailed`, output wrapper and
publication helper contracts), plus tests requiring an explicit TransferEngine
library. These failures were preserved and are not reported as a successful
aggregate SDK gate. Logs are `/tmp/omni-build-sdk-ci-canonical/`,
`/tmp/omni-build-baseline-native/`, `/tmp/omni-build-baseline-adapters-final.log`,
and `/tmp/omni-build-compute-{baseline,candidate}.log` on the validation host.

Workspace dependency feature unification exposed an existing observability
assumption: Control enables `serde_json/preserve_order`, so serializing a parsed
object no longer sorts its keys. MM RPC fingerprints now explicitly sort all
nested objects before hashing. The existing reordered-payload regression test
passes with workspace-wide features; the default-disabled observability path
still returns before parsing or canonicalization.

GPU, RDMA/TransferEngine integration, model accuracy/throughput CI, full Docker
image builds and actual C++ dependency builds were not run in this validation.
The shared working checkout also contains concurrent uncommitted native bridge
and runtime migrations; this acceptance is for the frozen upstream checkout plus
this build change, not for those in-progress sources.

The supplemental dependency set is resolved after the SGLang constraints. Ray
uses 2.60.0, Redis Server 8.10.3 (checksum verified) and redis-py 8.1.0. Native
build prerequisites, Triton server/client installation, all Rust domain wheels,
preprocessing, layout kernels and the standalone Mooncake SDK are invoked by
this Dockerfile. No manual follow-up installer is required for these components.
The RPM, Conda and pip inventories record the actual build environment.

The existing Triton r23.02 Python backend uses the NumPy 1.x ABI, so NumPy remains
1.26.4, Arrow uses 25.0.1, librosa 0.11.0, SciPy 1.17.1 and OpenCV 4.11.0.86.
Arrow 26 imports reject NumPy 1 despite missing this bound from wheel metadata.
The Qwen TTS package requires accelerate 1.12.0; its Transformers 4.57.3 metadata
is covered by the repository's existing SGLang/Transformers 5 adapter and model
regression. The audiotools protobuf metadata exception is exercised by real
WAV and TensorBoard roundtrips during image construction. Other pip conflicts
fail the build. gRPC helper packages stay on 1.81.1 because newer helpers require
protobuf 7, while this application's runtime requires protobuf 6.
