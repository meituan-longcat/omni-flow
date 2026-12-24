"""Startup-only metadata/registration; original Rust owners execute requests.

No SGLang Engine, request, scheduler, model module or weights are constructed.
The native mock supports one full-attention token-page worker. Unsupported
layouts/topologies fail explicitly; model/checkpoint identities select nothing.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace


def positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} requires a positive integer")
    return value


class NativeMockStartup:
    name = "native-numerical-mock"
    supports_held_writers = True

    @staticmethod
    def parse_cache_name_dtype_dim(rows):
        from omni_flow.compute_flow.llm.request_schema import parse_cache_name_dtype_dim
        return parse_cache_name_dtype_dim(rows)

    @staticmethod
    def prepare_backend_params(params, *, master_addr, master_port, node_rank=None, node_world_size=None):
        if node_world_size not in (None, 1) or node_rank not in (None, 0):
            raise ValueError("native numerical mock currently requires one node")
        for name in ("tensor_parallel_size", "tp_size", "dp_size", "pp_size", "ep_size", "nnodes"):
            if params.get(name, 1) != 1:
                raise ValueError(f"native numerical mock requires {name}=1")

    @staticmethod
    def build_configuration(params):
        params = dict(params)
        declaration = dict(params.pop("native_mock"))
        declaration.setdefault("stage_mask", "none")
        if declaration["stage_mask"] not in ("none", "kv_resources"):
            raise ValueError("native numerical stage_mask must be none or kv_resources")
        for name in ("layers", "kv_width", "hidden_size", "usable_pages"):
            positive(declaration[name], name)
        if declaration["dtype"] != "bfloat16":
            raise ValueError("native numerical mock currently supports explicit BF16 token pages")
        if declaration.get("resource_kind", "token_pages") != "token_pages":
            raise ValueError("native numerical mock only supports full-attention token_pages")
        delay = declaration.get("decode_delay_ms", 10)
        if type(delay) is not int or not 0 <= delay <= 60000:
            raise ValueError("native numerical delay must be integer milliseconds in 0..60000")
        path = Path(params["model_path"])
        raw = json.loads((path / "config.json").read_text())
        text = raw.get("text_config", raw)
        for field, expected in (("num_hidden_layers", declaration["layers"]), ("hidden_size", declaration["hidden_size"])):
            if text.get(field) != expected:
                raise ValueError(f"checkpoint {field} differs from declared numerical geometry")
        if text.get("kv_lora_rank", 0) + text.get("qk_rope_head_dim", 0) != declaration["kv_width"]:
            raise ValueError("checkpoint MLA width differs from declared token-page geometry")
        defaults = dict(pp_size=1, tp_size=1, dp_size=1, nnodes=1, ep_size=1,
            enable_return_hidden_states=False, enable_return_routed_experts=False,
            speculative_algorithm=None, tokenizer_path=str(path), tokenizer_mode="auto",
            tokenizer_revision=None, revision=None, trust_remote_code=False,
            disaggregation_mode="null", enable_hierarchical_cache=False,
            disaggregation_decode_enable_offload_kvcache=False,
            disable_overlap_schedule=True, chunked_prefill_size=4096,
            max_total_tokens=640000, max_running_requests=128, page_size=64,
            context_length=66048, skip_tokenizer_init=True)
        defaults.update(params)
        defaults["native_mock"] = declaration
        for field in ("page_size", "context_length", "max_total_tokens", "max_running_requests"):
            positive(defaults[field], field)
        return SimpleNamespace(**defaults), dict(text)

    @staticmethod
    def routing_parallel_size(args):
        return 1

    @staticmethod
    def local_dp_ranks(args):
        return (0,)

    @staticmethod
    def model_metadata(args, raw):
        import torch
        metadata = SimpleNamespace(dtype=torch.bfloat16, hidden_size=args.native_mock["hidden_size"],
            vocab_size=positive(raw["vocab_size"], "vocab_size"), context_len=args.context_length,
            hf_text_config=SimpleNamespace(**raw))
        raw.update(hidden_size=metadata.hidden_size, dtype="bfloat16")
        return metadata, metadata.hidden_size, "bfloat16"

    @staticmethod
    def bind_resources(args, manager, *, has_kv):
        args._native_mock_manager = manager
        if not has_kv:
            raise ValueError("native numerical resource benchmark requires the production KV binding")

    @staticmethod
    def validate_configuration(args):
        if not args.enable_omni_kv_cache:
            raise ValueError("native numerical resource benchmark requires external KV")

    @staticmethod
    def create_engine(args, *, generate_admission=None, generate_capacity=None):
        return NativeMockAdapter(args, generate_admission, generate_capacity)


class NativeMockAdapter:
    """Immutable startup wiring to the original native compute/generate owners."""
    capacity_resource_kind = "token_pages"
    data_parallel_size = request_parallel_size = request_io_parallel_size = 1
    kv_content_lookahead = 0

    def __init__(self, args, admission, capacity):
        import torch
        import omni_flow_data_flow_v2_native as native
        if admission is None:
            raise ValueError("native numerical mock requires original generate admission")
        self.generate_admission = admission
        self.page_size = args.page_size
        self._manager = manager = args._native_mock_manager
        declaration = args.native_mock
        self._stage_mask = declaration["stage_mask"]
        device = torch.device(declaration.get("device", "cuda:0"))
        if device.type != "cuda" or device.index is None:
            raise ValueError("native numerical mock requires an indexed CUDA device")
        manager.configure_model_layout(1, [["0"]])
        _, count = manager.alloc_global_param_views("kv_cache",
            sub_names_list=[["kv"], list(map(str, range(declaration["layers"])))],
            page_count=declaration["usable_pages"], page_size=args.page_size,
            mid_shape=[1], slice_names_list=[["0"]], post_shape=[declaration["kv_width"]],
            dtype=torch.bfloat16, device=str(device), first_n_token_for_dummy_output=args.page_size,
            slot_group="token-pages", resource_group=dict(group_id="full-attention", kind="token_pages", same_slots=True))
        if count != declaration["usable_pages"]:
            raise ValueError("native registration changed declared usable page count")
        self._manifest = manager.global_params_final_handle()["kv_cache"]
        self._progress = native.NativeAsyncLoop()
        self._control = None
        self._mock = None
        self._delay_ms = declaration.get("decode_delay_ms", 10)
        try:
            self._control = native.NativeComputeControl(manager._native_client, self._progress, capacity=capacity)
            stream = torch.cuda.current_stream(device).cuda_stream
            streams = dict(manager._native_cuda_streams.capture()) if manager._native_cuda_streams is not None else {}
            streams[device.index] = stream
            self._control.bind_generation(manager._native_client, json.dumps(dict(rank=0, page_size=args.page_size,
                kv_pools=([row["pool"] for row in self._manifest["components"]]
                    if self._stage_mask == "none" else []), kv_enabled=self._stage_mask == "none",
                tp_size=1, attn_tp_size=1, default_cuda_ordinal=device.index)), list(streams.items()),
                compute_device=str(device), compute_stream=stream, resources=manager._resources)
        except BaseException as primary:
            try:
                if self._control is not None:
                    self._control.close()
                self._progress.close()
            except BaseException as cleanup:
                raise BaseExceptionGroup("native numerical startup and rollback failed", [primary, cleanup]) from None
            raise

    @property
    def engine(self):
        # Base Role shutdown checks for an actual native binding even if later
        # startup schema freezing fails before the numerical adapter is bound.
        return self._control if self._mock is None else self._mock

    @staticmethod
    def kv_replica_participants(dp_rank=None):
        if dp_rank not in (None, 0):
            raise ValueError("native numerical mock has only one replica")
        return None

    def serving_participants(self):
        epoch, owner_id = self._manager._native_client.owner
        return [dict(participant=0, owner=dict(epoch=epoch, id=owner_id))]

    @staticmethod
    def serving_bundle_keys():
        return ["engine"]

    @staticmethod
    def native_resource_policy(groups):
        geometry = []
        for group in groups:
            if group["kind"] != "token_pages":
                raise ValueError("native numerical mock does not implement window/state resource groups")
            sizes = {row["layout"]["tensor"]["page_size"] for row in group["components"]}
            if len(sizes) != 1:
                raise ValueError("token-page components disagree on page size")
            geometry.append(dict(group_id=group["group_id"], kind="token_pages",
                page_size=next(iter(sizes)), sliding_window=None))
        return dict(groups=geometry, chunk_tokens=0, draft_tokens=0, linear_tracking_slots=0,
            linear_auxiliary_mapped=False, state_workspace_slots={}, arena_workspace_slots={})

    def native_generate_services(self, *, client, provider, registry, publications, resources,
            config_json, replicas=None, prompt_hook=None, business_hook=None, companion_hook=None):
        if any(hook is not None for hook in (prompt_hook, business_hook, companion_hook)):
            raise ValueError("native numerical mock does not implement optional numerical hook services")
        config = json.loads(config_json)
        if self._mock is not None:
            raise RuntimeError("native numerical schemas are already frozen")
        stages_enabled = bool(os.environ.get("OMNI_FLOW_BENCHMARK_GENERATE_STAGE"))
        if stages_enabled and self._stage_mask != "none":
            raise ValueError("generate stages cannot combine with a KV resource mask")
        if self._stage_mask == "kv_resources":
            config = without_kv_resources(config, provider=provider)
            config_json = json.dumps(config)
        # Construct only after the original backend freezes history roles and
        # output geometry. No name/model guessing or runtime reconfiguration.
        import omni_flow_data_flow_v2_native as native
        self._mock = native.NativeMockTokenBackend(self._control, delay_ms=self._delay_ms,
            identity_fields=tuple(config["identity_fields"]),
            embedding_field=config.get("prompt_embedding_field"),
            input_fields=[field["name"] for field in config.get("direct_inputs", ())])
        forward, cancellation = self.generate_admission.history_generate_service(
            client, provider, registry, publications, resources, config_json, None,
            replicas, prompt_hook, business_hook, companion_hook, token_backend=self._mock.binding(),
            **({"benchmark_stages": True} if stages_enabled else {}))
        return forward, self.generate_admission.release_service(), cancellation

    async def close(self):
        # The original Role drains graph requests first; still join this exact
        # backend's native runner fence before sealing its compute observer.
        if self._mock is not None:
            from omni_flow.utils.native_runtime.asyncio import call_native_owned
            import omni_flow_data_flow_v2_native as native
            await call_native_owned(self._mock.close_async, native.NativeCompletionPort)
        self._control.close()  # Local guard, never a replacement for the fence.
        self._progress.close()

    def shutdown_startup(self):
        if self._mock is not None:
            self._mock.close()  # Startup-only released-GIL join of the same fence.
        self._control.close()
        self._progress.close()


def without_kv_resources(config, *, provider):
    """Diagnostic omission at startup, before any per-request MM admission.

    The production native factory and compute owner support a KV-free request.
    Select that paired contract; never drop accepted work or fabricate receipts.
    Coupled history, retained append and checkpoint paths need their own masks.
    """
    if (provider is not None or config.get("append_inputs") or config.get("session_hold") or config.get("checkpoints")
            or config.get("completion_page_ids_output_field") or config.get("kv_capacity_output_field")):
        raise ValueError("kv_resources mask requires no history, retained session, append, checkpoint or page-ID exports")
    if not config.get("kv_bindings"):
        raise ValueError("kv_resources mask requires an original KV binding")
    return dict(config, kv_bindings={})
