# Shared Redis management

This directory owns Redis connection discovery and deployment lifecycle for the
whole application. Resource groups and roles do not define Redis cluster boundaries.
Independent Ray clusters may join the same service. A service name and credentials
must agree across those launches; existing business namespaces remain independent.

Source installation and standalone Docker startup default to Redis **8.10.3**,
pinned with its source checksum in `version.sh`. Override
`OMNI_FLOW_REDIS_VERSION` and `OMNI_FLOW_REDIS_SHA256` together for a custom
source build. The standalone Docker image tag follows the selected version. See the [official release notes](https://github.com/redis/redis/releases/tag/8.10.3).
Rebuild deployment images or rerun `bash docker/install_redis.sh` to install it.
Existing running processes and externally managed Redis services are not upgraded
by a code update. Roll out binaries and restart members under operational control,
retaining persistent state and Sentinel quorum; qualify the rollout on real hosts.

## Ownership modes

| `--redis-mode` | Lifecycle | Connection |
| --- | --- | --- |
| `remote` | Never starts/stops/reconfigures external Redis | Direct endpoint or Sentinel seeds |
| `resource` | Each launch contributes its selected physical nodes to the shared topology | Sentinel-discovered primary |
| `local` | One managed loopback instance on the selected physical node | Direct connection |

An explicit mode wins. Without a mode, a loopback address defaults to `local`,
other addresses or Sentinel seeds to `remote`. `0.0.0.0` and `::` are bind addresses,
not client endpoints. `local` rejects deployments spanning multiple physical nodes.
Use explicit `remote` for a pre-existing localhost proxy or shared external service.
With no Redis options, the default is `local` at `127.0.0.1:6379`.
Native sharded Redis Cluster is not implemented: `remote` accepts a normal Redis
endpoint/proxy or a Sentinel topology, not arbitrary Cluster startup nodes.

## Joining across independent resource groups

First creation on the deployment containing the initial primary:

```bash
bash omni_flow/deploy/launch/start.sh \
  --graph-config graph.py --resource-config resources-a.yaml \
  --redis-mode resource --redis-service my-application \
  --redis-master-ip 10.0.0.1 --redis-bootstrap
```

Set `REDIS_PASSWORD` consistently in the launch environment. On subsequent launches
(including different Ray clusters), omit `--redis-bootstrap`. Once surviving
Sentinel seeds are passed via `--redis-sentinel`, `--redis-master-ip` is optional:

```bash
bash omni_flow/deploy/launch/start.sh \
  --graph-config graph.py --resource-config resources-b.yaml \
  --redis-mode resource --redis-service my-application \
  --redis-master-ip 10.0.0.1 \
  --redis-sentinel 10.0.0.2:26379 --redis-sentinel 10.0.0.3:26379
```

The initial IP is a bootstrap seed, not a permanent leader. Each launch discovers
only its own assigned physical nodes using Ray, then those nodes actively join the
current Redis primary. Sentinel discovers replicas and peer Sentinels. No network
scan or global Ray membership is required. A brand-new node needs a reachable seed;
an initial IP that has already failed cannot discover the network by itself.
Existing nodes retain Sentinel state and clients learn additional peers.
New members wait briefly for the bootstrap seed during concurrent launches.
When restarting an owned member, it first queries Sentinel seeds for a live primary
and reconciles `replicaof` in `redis.conf` before starting if another primary is
already active, preventing a former master from booting briefly as a second master.
On an all-member restart where no live primary is reachable, owned members fall
back to their persisted Redis role so Sentinel discovery does not deadlock.

Node-local state defaults to `~/.local/state/omni-flow/redis/<service>/<port>`;
`--redis-state-dir` changes the root. Use durable, node-local storage. Redis and
Sentinel configuration rewrites are retained. Never delete state to restart a
service. Ports, addresses, credentials and service identity must remain compatible
with existing state. Services outlive individual resource-group launches; launch
shutdown deliberately does not stop shared Redis daemons. Cleanup of shared state
requires separate operational ownership.

Resource mode requires authenticated TCP reachability between participating nodes,
and installed Redis binaries on every assigned physical node. Each distinct
assigned node contributes one Redis and one Sentinel; two nodes form a primary
and replica. At least three independent physical failure domains are required
for HA. It configures AOF, `noeviction`, and a minimum of one healthy
replica for writes. Before starting application roles the launcher waits up to 60s
for agreeing Sentinel views and quorum, synchronized assigned members, and a
write acknowledged by at least one replica. Two-node readiness does not promise
continued writes or failover after losing either machine. The separate
`wait_for_ha` check still requires three Sentinels and two synchronized replicas. Start independent groups
concurrently during first formation; on timeout the daemons remain available for
other groups to join, and the application launch can be retried. Three local test
IP aliases exercise protocols but do not provide physical HA.

## Shared implementation

* `src/lib.rs`: typed direct/Sentinel configuration, bounded async discovery,
  background topology observation, learned seeds, connection generations, and
  startup-only synchronous access. Request IO stays in native Rust. There is no
  local forwarding proxy and no per-command Sentinel lookup.
* `src/python.rs`: optional thin PyO3 startup-command adapter, registered by the
  existing Control Flow native extension. It uses the same Rust connector.
* Control Flow and Data Flow keep their own pool capacity, command batching and
  physical IO ownership rules, and use the shared connector for every connection.
  A failed/retired socket is not recycled; uncertain writes are never replayed.
* `deployment.py`: node ownership, bootstrap/join and readiness. Python runs only
  in deployment; it does not implement request-time election or failover.
* `tooling.py` / `__main__.py`: administrative and diagnostic access using the same
  topology configuration. No automatic mutation retry. `server` delegates to the
  installed Redis binary; `client` supports the common `-h/-p/-n/-a` command form.
* `owned.py`: existing run-owned CI lifecycle and strict PID ownership checks.
  `omni_flow.ci.managed_redis` remains an import-compatible alias.
* `start_standalone.sh`: existing standalone/Docker provisioning options. The
  original `deploy/start_redis.sh` is a compatibility entry point. Port occupation
  is an error, not authorization to kill another process; metadata uses noeviction.
* `install.sh` and `smoke.py`: Redis installation and isolated installation checks.
  Docker entry points delegate here.
* `tests/`: deployment/default-mode, real Sentinel failover and full restart,
  CI-owned lifecycle, installation and native startup tests. Redis-specific tests
  previously located under launch, CI and Docker are maintained here.

Business metadata commands, batching and schema tests stay with Control Flow and
Data Flow; they consume this library rather than defining another topology manager.

Deployment passes `OMNI_FLOW_REDIS_CONNECTION` explicitly to each role/MM actor.
The value is a legacy Redis URL or a typed JSON connection config, e.g.:

```json
{"topology":"sentinel","endpoints":["redis://host-a:26379","redis://host-b:26379"],"service":"my-application","db":0,"password":"<secret>"}
```

Do not log the config: it can contain credentials. Sentinel URL credentials and
Redis node credentials may differ. Rust endpoints in this build use TCP; TLS and
sharded Cluster require separate support. The existing explicit
`OMNI_FLOW_V2_METADATA_REDIS_URL` override still takes precedence for intentionally
separate Data Flow metadata services.

## Consistency and failure limits

Sentinel provides topology discovery and automatic failover, not consensus-backed
metadata durability. Asynchronous replication can lose acknowledged writes.
AOF and minimum-replica settings reduce exposure but do not eliminate this window.
Observed session revision rollback is rejected with a metadata quarantine error;
it is not silently accepted as a cache refresh. This check only covers locally
observed revisions, not all lost writes or revision reuse after failover.
Do not infer ownership, leases or current session visibility from a structured
cache hit. Existing source-generation checks, physical pins, session revision
validation and uncertain-write handling remain required. This change does not
implement a lossless metadata reconciliation protocol or promise uninterrupted
in-flight requests during failover. Compute/role recovery after a machine failure
is separate from Redis recovery. Isolated old-primary behavior and application
metadata rollback need end-to-end fault-injection qualification before production HA.

## Verification

```bash
cargo test -p omni-redis-connection
cargo build -p omni-redis-connection --example failover_probe
PYTHONPATH="$PWD" \
OMNI_FLOW_TEST_REDIS_BIN=/path/to/redis/bin \
OMNI_FLOW_TEST_REDIS_PROBE="$PWD/target/debug/examples/failover_probe" \
python3 omni_flow/utils/redis_management/tests/test_deployment.py -v
```

The process test joins independently started members, removes both the initial
Redis and Sentinel, verifies Rust reconnection from one initially configured seed,
joins a new member via a surviving seed, and rejoins the old primary as a replica.
It also starts a follower before bootstrap and restarts all members from durable state.
Fixtures own their temporary processes and never touch deployment Redis instances.

Run the consolidated Python suite with `python3 -m pytest -q
omni_flow/utils/redis_management/tests`. Set `OMNI_FLOW_TEST_REDIS_BIN` as above
to enable daemon tests, and put Redis binaries on `PATH` for owned-lifecycle and
installation checks. Set `OMNI_FLOW_TEST_CONTROL_LIBRARY` to the rebuilt control
cdylib and `REDIS_SERVER_BIN` to enable the native Python adapter test.
For persisted-data upgrade coverage, also set `OMNI_FLOW_TEST_PREVIOUS_REDIS_SERVER`
to the old server binary: `tests/test_upgrade.py` writes AOF with that version,
then reopens the same state with `REDIS_SERVER_BIN` and checks values and expiry.

## Native request access

`Pool` is the shared bounded transport for Control Flow discovery/cancellation
and Data Flow Redis metadata. Each business owner creates its own pool with its
existing connection limit and timeout. Pools do not merge requests or share a
business namespace, initialization policy, or transaction authority.

* `query_command` and `query_pipeline` accept owned Redis commands/pipelines;
  atomic pipelines retain their MULTI/EXEC boundaries and typed result decoding.
* `execute` accepts an owned operation over an exclusive async connection. Its
  `fresh` argument lets a business owner initialize a newly connected socket.
  Data Flow retains noeviction validation, script loading, byte/count batching,
  per-command replies, and its proven all-NOSCRIPT reload policy in metadata.
* Async admission waits in FIFO order up to the pool timeout. Admission failure
  is distinct from Redis execution failure; neither retries a mutation. Control
  Flow no longer immediately rejects an async request merely because all
  configured connections are busy. Startup/background synchronous leases share the quota
  and remain fail-fast; dedicated heartbeat/inventory sockets remain dedicated.
* Accepted native tasks retain the connection and capacity after an observer is
  dropped, until IO returns. Socket generations retire failed/failover sockets.
  This does not make a timed-out Redis mutation known to have failed remotely.
* The caller still awaits registration before dispatching dependent work and
  awaits cleanup after its existing physical resource fence. The SDK adds no
  registration cache, delayed publication, global batching timer, or reordering.

Use business-local batching when appropriate. Dependent operations must be
explicitly awaited or executed in one ordered business operation; concurrent
submissions to separate connections have no implicit key/session ordering.
The shared SDK does not change Data Flow's local metadata backend.
