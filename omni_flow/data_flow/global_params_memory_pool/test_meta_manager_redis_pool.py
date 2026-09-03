from unittest.mock import MagicMock, patch

from omni_flow.data_flow.global_params_memory_pool.meta_manager import (
    GlobalParamsMetaManager,
)


def test_redis_pool_has_bounded_waits_by_default():
    redis_client = MagicMock()
    with (
        patch(
            "omni_flow.data_flow.global_params_memory_pool.meta_manager.redis."
            "BlockingConnectionPool"
        ) as pool_cls,
        patch(
            "omni_flow.data_flow.global_params_memory_pool.meta_manager.redis.Redis",
            return_value=redis_client,
        ),
    ):
        GlobalParamsMetaManager()

    kwargs = pool_cls.call_args.kwargs
    assert kwargs["max_connections"] == 64
    assert kwargs["timeout"] == 1.0
    assert kwargs["socket_timeout"] == 5.0
    assert kwargs["socket_connect_timeout"] == 5.0
    assert kwargs["socket_keepalive"] is True


def test_redis_pool_limits_can_be_overridden(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_GP_REDIS_MAX_CONNECTIONS", "96")
    monkeypatch.setenv("OMNI_FLOW_GP_REDIS_POOL_TIMEOUT_S", "2.5")
    monkeypatch.setenv("OMNI_FLOW_GP_REDIS_SOCKET_TIMEOUT_S", "7.5")
    monkeypatch.setenv("OMNI_FLOW_GP_REDIS_CONNECT_TIMEOUT_S", "3.5")
    redis_client = MagicMock()

    with (
        patch(
            "omni_flow.data_flow.global_params_memory_pool.meta_manager.redis."
            "BlockingConnectionPool"
        ) as pool_cls,
        patch(
            "omni_flow.data_flow.global_params_memory_pool.meta_manager.redis.Redis",
            return_value=redis_client,
        ),
    ):
        GlobalParamsMetaManager()

    kwargs = pool_cls.call_args.kwargs
    assert kwargs["max_connections"] == 96
    assert kwargs["timeout"] == 2.5
    assert kwargs["socket_timeout"] == 7.5
    assert kwargs["socket_connect_timeout"] == 3.5
