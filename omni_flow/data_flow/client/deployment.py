"""Backend-owned process configuration for Data Flow workers and managers."""

import json
import os

from . import VERSION


def worker_client_environment(client_config):
    return {"OMNI_FLOW_V2_CLIENT_CONFIG_JSON": json.dumps(client_config)}


def configure_memory_manager(config, peer_token, revision):
    if config is None:
        return
    config["_native_revision"] = config.get("native_revision") or revision
    if VERSION != "v2":
        return
    config["_native_peer_token"] = peer_token
    for field, variable in (("native_binary", "OMNI_FLOW_V2_DAEMON"),
                            ("native_transfer_library", "OMNI_FLOW_V2_TRANSFER_LIBRARY")):
        if not config.get(field) and os.environ.get(variable):
            config[field] = os.environ[variable]
