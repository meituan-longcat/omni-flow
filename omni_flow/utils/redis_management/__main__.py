"""Deployment/administrative CLI. Does not run on the request path."""
import argparse
import os
import sys
from .deployment import _binary, ensure_node, connection_config
from .tooling import admin_client


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "server":
        binary = _binary("redis-server")
        os.execv(binary, ["redis-server", *sys.argv[2:]])
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    client = sub.add_parser("client", add_help=False)
    client.add_argument("-h", "--host", default=os.environ.get("REDIS_HOST", "127.0.0.1"))
    client.add_argument("-p", "--port", type=int, default=int(os.environ.get("REDIS_PORT", "6379")))
    client.add_argument("-n", "--db", type=int, default=0)
    client.add_argument("-a", "--password", default=os.environ.get("REDISCLI_AUTH") or os.environ.get("REDIS_PASSWORD"))
    client.add_argument("--connection", default=None)
    client.add_argument("command", nargs=argparse.REMAINDER)
    start = sub.add_parser("start")
    start.add_argument("--port", type=int, default=int(os.environ.get("REDIS_PORT", "6379")))
    start.add_argument("--bind", default=os.environ.get("REDIS_BIND", "127.0.0.1"))
    start.add_argument("--password", default=os.environ.get("REDIS_PASSWORD"))
    start.add_argument("--dir", default=os.environ.get("REDIS_DATA_DIR"))
    start.add_argument("--service", default="local")
    args = parser.parse_args()
    if args.action == "start":
        if args.bind not in {"127.0.0.1", "localhost", "::1"}:
            parser.error("standalone managed start requires loopback; use launch --redis-mode resource for shared deployment")
        ensure_node(mode="local", host=args.bind, port=args.port, password=args.password,
                    service=args.service, state_dir=args.dir)
        return
    if not args.command:
        parser.error("Redis command required")
    connection = args.connection
    if connection is None and any(flag in sys.argv[2:] for flag in ("-h", "--host", "-p", "--port")):
        connection = connection_config(args.host, args.port, args.db, args.password)
    with admin_client(connection=connection, host=args.host, port=args.port,
                      db=args.db, password=args.password) as connection:
        result = connection.execute_command(*args.command)
        if result is True:
            result = "PONG" if args.command[0].upper() == "PING" else "OK"
        if result is not None:
            print(result)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Redis management failed: {type(error).__name__}", file=sys.stderr)
        raise SystemExit(1)
