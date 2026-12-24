# Shared native client

`native/` is the `omni-flow-client` Rust library. It owns HTTP(S), WS(S), gRPC,
request admission, deadlines, cancellation, physical transport drain and clocks.
It uses `omni-native-runtime`; it does not depend on examples or command-line tools.

- `benchmark/client` is only the immutable-plan benchmark CLI and report writer.
- `benchmark/framework` adapts framework load declarations to the same library.
- `bindings/` exposes live HTTP/WebSocket owners through the shared
  owned-Future and CompletionPort ABI as the independent `omni_flow_client_native` module.
- `http.py` adapts Python application values and ASGI consumers to those owners.
  There is no Python socket client, request executor or transport fallback.
- Batch input preparation, native process launch and synchronous content observation
  also belong to this directory. Model quality scoring and CI report formatting
  remain in examples/CI.

Build from the repository root using the selected Python virtual environment:

```sh
cargo fetch --locked
cargo build --locked --release -p omni-flow-client-python -p omni-benchmark-client -p omni-framework-benchmark
cargo test --locked -p omni-flow-client
```

The client binding is installed through its own `docker/install.sh` wheel step;
`docker/build_native.sh client` builds the client binding and both CLI adapters. OpenSSL
headers/libraries and trusted CA certificates are required for native TLS. The
repository Docker image already provides them. Cargo honors the caller's proxy;
proxy addresses are environment configuration, not repository defaults.

Live HTTP requires explicit timeout and connection capacity declarations where
application-specific limits are needed. `TCPConnector(ssl=False)` is an explicit
probe policy; ordinary HTTP and all WebSocket callers verify certificates. HTTP
redirects strip authentication/cookies across origins. HTTP responses retain their
status and full body, including non-2xx bodies. Streams preserve raw bytes.

Live response `started_ns`/`drained_ns` use Rust `CLOCK_MONOTONIC`, including native
capacity wait and consumer backpressure until transport drain. They are probe
latency, not interchangeable with benchmark `rust-client-send-to-drain-v1`.
Unstarted/undrained values are absent. Batch preparation, warmup and report writing
retain their separate timing boundaries.

Cancellation stops native IO and awaits its actual socket/driver owner. Observer
cancellation alone does not acknowledge drain. HTTP body delivery and WebSocket
messages are backpressured; WebSocket control frames and heartbeat run in Rust.
