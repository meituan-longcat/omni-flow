"""Redis access for deployment/diagnostics; request-time clients use Rust.

No mutation retries are enabled, including CLI calls. Connection credentials
are resolved from the same configuration passed to Control Flow/Data Flow.
"""
import json
import os
from urllib.parse import urlsplit, unquote
from .deployment import connection_config
from redis import RedisError


def _settings(connection, host, port, db, password):
    raw = connection or os.environ.get("OMNI_FLOW_REDIS_CONNECTION") or connection_config(host, port, db, password)
    return json.loads(raw) if raw.lstrip().startswith("{") else dict(topology="direct", url=raw)


def admin_client(*, connection=None, host="127.0.0.1", port=6379, db=0,
                 password=None, socket_timeout=2, decode_responses=True, asynchronous=False):
    if asynchronous:
        import redis.asyncio as redis
        from redis.asyncio.sentinel import Sentinel
    else:
        import redis
        from redis.sentinel import Sentinel
    from redis.backoff import NoBackoff
    from redis.retry import Retry
    if asynchronous:
        from redis.asyncio.retry import Retry
    config = _settings(connection, host, port, db, password)
    options = dict(socket_timeout=socket_timeout, socket_connect_timeout=socket_timeout,
                   decode_responses=decode_responses, retry=Retry(NoBackoff(), 0))
    if config["topology"] == "direct":
        return redis.Redis.from_url(config["url"].replace("redis+unix://", "unix://", 1), **options)
    if config["topology"] != "sentinel":
        raise ValueError("unsupported Redis topology")
    addresses = []
    credentials = set()
    for raw in config["endpoints"]:
        endpoint = urlsplit(raw)
        if endpoint.scheme != "redis" or not endpoint.hostname:
            raise ValueError("Sentinel administrative endpoints must be redis:// TCP URLs")
        addresses.append((endpoint.hostname, endpoint.port or 26379))
        credentials.add((unquote(endpoint.username or "") or None, unquote(endpoint.password or "") or None))
    if len(credentials) != 1:
        raise ValueError("administrative Sentinel endpoints must use the same credentials")
    username, secret = credentials.pop()
    sentinel = Sentinel(addresses, sentinel_kwargs=dict(username=username, password=secret, **options))
    return sentinel.master_for(config["service"], db=config.get("db", 0),
                               username=config.get("username"), password=config.get("password"), **options)
