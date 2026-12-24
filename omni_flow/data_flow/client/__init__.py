"""Shared Data Flow entry points backed exclusively by the Rust MM."""
import os

ENVIRONMENT_VARIABLE = "OMNI_FLOW_DATA_FLOW_VERSION"
VERSION = "v2"


def environment(*, metadata=False):
    current = os.environ.get(ENVIRONMENT_VARIABLE, VERSION).strip().lower()
    if current != VERSION:
        raise ValueError("Data Flow requires the V2 Rust backend")
    result = {ENVIRONMENT_VARIABLE: VERSION}
    # Only the MM actor needs this endpoint; business roles use its Rust SDK.
    key = "OMNI_FLOW_V2_METADATA_REDIS_URL"
    if metadata and key in os.environ:
        value = os.environ[key].strip()
        if not value:
            raise ValueError(f"{key} must not be empty when configured")
        result[key] = value
    return result


environment()


def get_mm_name(group_name):
    return f"data_flow_v2_{group_name}"


def manager_class():
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    return NativeDataFlowManager


def memory_manager_actor_class():
    from omni_flow.data_flow.deployment import NativeMemoryManagerActor
    return NativeMemoryManagerActor
