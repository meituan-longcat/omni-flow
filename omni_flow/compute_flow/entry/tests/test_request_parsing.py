"""Exercise Entry's native parsing path without constructing any LLM engine."""
import asyncio
import copy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.entry.preprocess.runtime import (
    EntryRequestParsingMixin,
    RequestParser,
    initialize_entry_parsers,
)
from omni_flow.compute_flow.entry.preprocess.tests.test_native_tokenizer import tokenizer
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import Dependency, StructuredGraph as Graph, GraphCallNode, InterfaceNode
from omni_flow.control_flow.sdk.role import NullMemoryManager, RequestMeta, RoleImpl


from omni_flow.control_flow.tests.native_request_harness import tensor_memory, tensor_values, collect_tensor_results


class Memory(NullMemoryManager):
    pass


class LocalRequestParser(RequestParser):
    def initialize_request_assets(self):
        self.tokenizer = tokenizer()



class LocalEntry(EntryRequestParsingMixin, RoleImpl):
    pass


def parser_config(source_role="llm"):
    return {"join_mode": True, "request_parser": {
        "class": "omni_flow.compute_flow.entry.tests.test_request_parsing.LocalRequestParser", "source_role": source_role,
        "implementation": "entry.parse_text_request",
    }}


def parse_plan(source_role="llm", *, call_name="run", parser_class=None, implementation=None):
    marker = 'Placeholder(name="input_request")'
    root = GraphCallNode(role="entry", call_name=call_name, inputs_or=[[
        Dependency(source=marker, local_name=marker),
    ]])
    parser = InterfaceNode(role="entry", interface_name="parse_request", inputs_or=[[
        Dependency(source=root.full_name, source_output="input_request", local_name="input_request"),
    ]], config=parser_config(source_role))
    if parser_class is not None:
        parser.config["request_parser"]["class"] = parser_class
    if implementation is not None:
        parser.config["request_parser"]["implementation"] = implementation
    root.wait_outputs_or = [[Dependency(source=parser.full_name, source_output=key, local_name=key)
                            for key in ("full_text_ids",)]]
    return compile_graph(Graph(roles=["entry"], interface_nodes={parser.full_name: parser},
                              graph_call_nodes={root.full_name: root}, all_nodes=[root, parser]))


@pytest.mark.parametrize('concurrency', [1, 8, 16])
def test_entry_native_graph_roundtrip_and_lifecycle(concurrency):
    async def run(memory):
        config = {"max_running_requests": concurrency, "preprocess": {"threads": 2, "processes": 0}}
        source_config = {"llm": {"preprocess": {"threads": 1}}}
        snapshot = copy.deepcopy(source_config)
        entry = LocalEntry("entry", "", config=config, global_config=source_config,
                           memory_manager=memory, _compiled_plans={"run": parse_plan()}, _test_mode=True)
        entry.start()
        assert not getattr(entry.parse_request, "_omni_batch_frames", False)
        assert entry.plan.batching_strategy("entry.interface.parse_request") == "NoBatching"
        initialize_entry_parsers(entry)
        parser = entry._request_parser_for(parser_config())
        assert parser.config["preprocess"]["threads"] == 2
        assert not hasattr(entry, "_request_parser_pool")
        assert "processes" not in parser.config["preprocess"]
        try:
            # Include enough requests to occupy every native Future worker:
            # synchronous ingress used to deadlock when Tensor IO yielded.
            chats = [[{"role": "user", "content": "hello world " * (1000 + i)}] for i in range(concurrency)]
            expected = [tokenizer().apply_chat_template(chat, add_generation_prompt=True, return_dict=False) for chat in chats]
            handles = await asyncio.gather(*(entry.start_graph_call(
                "run", f"session-{i}", {"input_request": json.dumps({
                    "messages": chat, "sampling_params": {"max_new_tokens": 1},
                })}, gc_id=f"request-{i}",
            ) for i, chat in enumerate(chats)))
            results = await asyncio.wait_for(asyncio.gather(*(collect_tensor_results(memory,handle) for handle in handles)), 20)
            for i, (frames,decoded) in enumerate(results):
                values = frames[0].wait_outputs_or
                assert set(values) == {'full_text_ids'}
                tensor, = values['full_text_ids']
                assert tensor.source is not None and tensor.value is None
                assert str(tensor.dtype) == 'torch.int64'
                assert tensor.shape == [len(expected[i])]
                assert decoded[0]["full_text_ids"] == [expected[i]]
            assert source_config == snapshot
        finally:
            await entry.stop_async()
        assert not entry._inline_request_parsers
    with tensor_memory() as memory:
        asyncio.run(run(memory))


def test_entry_multiple_graphs_use_distinct_parsers_and_resolve_inheritance():
    entry = LocalEntry("entry", "", config={"preprocess": {"processes": 2}}, global_config={
        "template": {"preprocess": {"threads": 1}},
        "llm": {"__extends__": "template"},
        "llm_prefill": {"__extends__": "llm", "preprocess": {"threads": 2}},
    }, memory_manager=Memory(), _compiled_plans={"run": parse_plan(), "prefill": parse_plan("llm_prefill")},
                      _test_mode=True)
    entry._request_parsers = {}
    try:
        one = entry._request_parser_for(parser_config())
        two = entry._request_parser_for(parser_config("llm_prefill"))
        assert one is not two
        assert one.config["preprocess"]["threads"] == 1
        assert two.config["preprocess"]["threads"] == 2
        assert one is entry._request_parser_for(parser_config())
    finally:
        entry._close_request_parsers()


def test_entry_missing_source_fails_before_request_execution():
    entry = SimpleNamespace(name="entry", plans={}, global_config={}, config={})
    entry._request_parsers = {}
    with pytest.raises(ValueError, match="absent from global_config"):
        EntryRequestParsingMixin._request_parser_for(entry, parser_config())


def test_asr_entry_parser_owns_token_constants_and_timestamp_fields():
    import importlib.util
    if importlib.util.find_spec("omni_flow.examples.llama_asr") is None:
        pytest.skip("optional llama_asr example not present")
    from omni_flow.examples.llama_asr.role_impl.sglang_backend_request import LlamaASRRequestParser

    host = SimpleNamespace(memory_manager=Memory(), _timeline=SimpleNamespace(mark=lambda *args: None))
    source = tokenizer()
    source.chat_template = None
    parser = LlamaASRRequestParser(host, {"backend_params": {"audio_pad_token_id": 9, "eos_token_id": 11}},
                                  tokenizer=source, model_config={})
    request = {"messages": [{"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "clip.wav"}}]}]}
    try:
        from omni_flow.compute_flow.entry.transforms import transform
        from omni_flow.control_flow import native
        name, config = parser.native_graph_config()
        frames = asyncio.run(transform(native().RustImplementation(name.replace("parse_request", "prepare_request"), config), {"input_request": request}))
        control = next(frame for frame in frames if "full_text_ids" in frame)
        assert control["full_text_ids"] == [9]
        assert json.loads(control["sampling_params"])["stop_token_ids"] == [11]
        assert next(frame for frame in frames if "audio" in frame)["pad_token_id"] == 9
    finally:
        parser.close()


def test_longcat_entry_parser_preserves_template_and_last_frame_route():
    from omni_flow.examples.longcat_next.role_impl.sglang_backend_next_request import NextRequestParser

    host = SimpleNamespace(memory_manager=Memory(), _timeline=SimpleNamespace(mark=lambda *args: None))
    source = tokenizer()
    source.add_tokens(["<longcat_img_pad>", "<longcat_audio_pad>"])
    parser = NextRequestParser(host, {}, tokenizer=source, model_config={})
    try:
        from omni_flow.compute_flow.entry.transforms import transform
        from omni_flow.control_flow import native
        name, config = parser.native_graph_config()
        frames = asyncio.run(transform(native().RustImplementation(name.replace("parse_request", "prepare_request"), config),
            {"input_request": {
                "messages": [{"role": "user", "content": "hello"}],
                "raw_text": True,
                "sampling_params": {"max_new_tokens": 1},
                "input_extra_infos": {"gen_image": True},
            }}))
        assert frames[-1]["llm_img_gate"] is True
        assert "llm_text_gate" not in frames[-1]
        assert frames[-1]["max_new_tokens"] == 1
    finally:
        parser.close()




@pytest.mark.parametrize("count", [-1, True, 1.5, "8"])
def test_entry_rejects_invalid_process_count(count):
    entry = LocalEntry("entry", "", config={"preprocess": {"processes": count}},
                      global_config={"llm": {}}, memory_manager=Memory(),
                      _compiled_plans={"run": parse_plan()}, _test_mode=True)
    with pytest.raises(ValueError, match="must be zero"):
        initialize_entry_parsers(entry)














@pytest.mark.parametrize("kind", ["hunyuan"])
def test_business_parser_pairs_never_use_sync_native_tokenization(kind):
    from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
    from omni_flow.compute_flow.entry.preprocess.tokenizer import NativeRequestTokenizer
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import HunyuanImage3LlmBackendRequestHooks
    hooks = HunyuanImage3LlmBackendRequestHooks
    class Parser(hooks, RequestParsingMixin):
        pass
    parser = Parser()
    parser.config = {}
    parser._is_hunyuan_image3 = False
    parser._realtime_prefix_validated = True
    parser.tokenizer = NativeRequestTokenizer(tokenizer())
    parser.tokenizer.initialize()
    request = {"messages": [{"role": "user", "content": "hello"}],
               "sampling_params": {"max_new_tokens": 2}}
    if kind == "qwen_realtime":
        request.update(step=3, input_extra_infos={"realtime": True, "realtime_previous_token_id": 42})
    if kind == "hunyuan":
        request["_hunyuan_flow"] = {"task": "understand"}
    try:
        expected = asyncio.run(parser._parse_request({"input_request": copy.deepcopy(request)}))
        def forbidden(job):
            raise AssertionError("business wrapper used synchronous native tokenization")
        parser.tokenizer._run = forbidden
        async def run():
            actual = await parser._parse_request({"input_request": copy.deepcopy(request)})
            assert actual == expected
        asyncio.run(run())
    finally:
        parser.tokenizer.close()


def test_tts_native_parser_uses_shared_graph_materialization():
    from omni_flow.control_flow.tests.native_request_harness import native_request
    body = {"input": "hello", "stream": True, "response_format": "pcm"}
    result = native_request("fish_speech.parse_request", {"default_max_new_tokens":32,"eos_token_id":7},
                            body, ["parsed_request", "max_new_tokens", "sampling_params"])
    assert json.loads(result["parsed_request"]) == body
    assert result["max_new_tokens"] == 32
    assert json.loads(result["sampling_params"])["stop_token_ids"] == [7]


def _collect_frames(iterator):
    import asyncio
    async def collect():
        return [frame async for frame in iterator]
    return asyncio.run(collect())


def test_default_parse_program_uses_two_business_submissions(monkeypatch):
    from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
    from omni_flow.compute_flow.entry.preprocess.tokenizer import NativeRequestTokenizer
    from omni_flow.control_flow import native
    binding = native()
    actual_run = binding.run_resource_program_async
    advances = []

    def tracked_run(*args, **kwargs):
        advance = kwargs["advance"]

        def wrapped_advance(value, failure):
            advances.append(1)
            return advance(value, failure)

        kwargs["advance"] = wrapped_advance
        return actual_run(*args, **kwargs)

    monkeypatch.setattr(binding, "run_resource_program_async", tracked_run)
    parser = RequestParsingMixin()
    parser.config = {}
    parser.tokenizer = NativeRequestTokenizer(tokenizer())
    parser.tokenizer.initialize()
    try:
        for raw in (False, True):
            advances.clear()
            result = asyncio.run(parser._parse_request({"input_request": {
                "messages": [{"role": "user", "content": "hello world"}], "raw_text": raw}}))
            assert result[1] == ([1, 2] if raw else [3, 1, 2, 4])
            assert len(advances) == 2  # CPU prepare; CPU finish after native completion.
    finally:
        parser.tokenizer.close()




@pytest.mark.parametrize("module,class_name,raw", [
])
def test_remaining_prompt_overrides_use_async_native_boundary(module, class_name, raw):
    from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
    from omni_flow.compute_flow.entry.preprocess.tokenizer import NativeRequestTokenizer
    hook = getattr(importlib.import_module("omni_flow.examples." + module), class_name)
    class Parser(hook, RequestParsingMixin):
        pass
    parser = Parser()
    parser._audio_pad_token_id = parser._asr_audio_start_id = 9
    wrapper = NativeRequestTokenizer(tokenizer())
    wrapper.initialize()
    def forbidden(job):
        raise AssertionError("synchronous tokenizer boundary")
    wrapper._run = forbidden
    messages = [{"role": "user", "content": "hello world"}]
    request = {"messages": [{"role": "user", "content": [
        {"type": "audio_url", "audio_url": {"url": "clip.wav"}}]}]}
    if "bagel" in module:
        request = {"messages": messages}
    try:
        result = asyncio.run(parser._messages_to_prompt_ids(messages, wrapper, raw_text=raw, request=request))
        assert isinstance(result, list) and result
        if raw:
            assert result == [1, 2]
    finally:
        wrapper.close()


def test_parser_honors_explicit_engine_config_before_json_overrides(tmp_path):
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"image_token_id": 1}')
    explicit = tmp_path / "model-config.json"
    explicit.write_text('{"image_token_id": 19, "video_token_id": 18}')
    parser = LocalRequestParser(SimpleNamespace(), {"backend_params": {
        "model_path": str(checkpoint), "decrypted_config_file": str(explicit),
        "json_model_override_args": '{"video_token_id": 28}',
    }})
    assert parser.model_config["image_token_id"] == 19
    assert parser.model_config["video_token_id"] == 28
    assert parser._resolve_modality_token_ids()["image"] == {19}
    with pytest.raises(FileNotFoundError):
        LocalRequestParser(SimpleNamespace(), {"backend_params": {
            "model_path": str(checkpoint), "decrypted_config_file": str(tmp_path / "missing.json"),
        }})


def test_parser_resolves_relative_engine_config_inside_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text('{"image_token_id": 1}')
    (tmp_path / "text_config.json").write_text('{"image_token_id": 19}')
    parser = LocalRequestParser(SimpleNamespace(), {"backend_params": {
        "model_path": str(tmp_path), "decrypted_config_file": " text_config.json ",
    }})
    assert parser.model_config["image_token_id"] == 19


def test_request_template_context_reaches_native_tokenizer():
    from omni_flow.compute_flow.entry.preprocess.tokenizer import NativeRequestTokenizer
    source = tokenizer()
    source.chat_template += "{% if extra_answer %} world{% endif %}"
    native = NativeRequestTokenizer(source)
    messages = [{"role": "user", "content": "hello"}]
    from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
    parser = RequestParsingMixin()
    try:
        for enabled in (False, True):
            result = asyncio.run(parser._messages_to_prompt_ids(
                messages, native, request={"chat_template_kwargs": {"extra_answer": enabled}}))
            assert result == source.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=False, extra_answer=enabled)
        for invalid in (None, [], "invalid"):
            with pytest.raises(TypeError, match="must be an object"):
                asyncio.run(parser._messages_to_prompt_ids(
                    messages, native, request={"chat_template_kwargs": invalid}))
        for key in ("tokenize", "messages", "return_dict", "continue_final_message"):
            with pytest.raises(ValueError, match="tokenization controls"):
                asyncio.run(parser._messages_to_prompt_ids(
                    messages, native, request={"chat_template_kwargs": {key: False}}))
    finally:
        native.close()


@pytest.mark.parametrize('custom_hook', [False, True])
def test_explicit_native_text_binding_preserves_business_override_boundary(custom_hook):
    from omni_flow.compute_flow.entry.preprocess.native_graph import bind_request_parser
    from omni_flow.compute_flow.entry.preprocess.tokenizer import initialize_preprocessing
    from omni_flow.control_flow import native

    class Custom(RequestParser):
        def _frame0_extra_fields(self, **kwargs):
            return {'custom': True}

    key=('declared.parser', 'source')
    node='entry.interface.parse_request'
    config={'join_mode': True, 'request_parser': {'implementation': 'entry.parse_text_request'}}
    entry=SimpleNamespace(name='entry', config={}, _engine_forward_fns={}, _forward_fns={}, _forward_legacy={},
        plans={'g':SimpleNamespace(interface_nodes=[node],config_for=lambda _:config)},
        _request_parser_for=lambda _:SimpleNamespace(key=key),
        bind_rust_implementation=lambda name,config:native().RustImplementation(name,config))
    parser=(Custom if custom_hook else RequestParser)(entry,{},tokenizer=tokenizer(),model_config={})
    initialize_preprocessing(parser)
    entry._inline_request_parsers={key:parser}
    try:
        if custom_hook:
            with pytest.raises(TypeError,match='cannot bypass custom _frame0_extra_fields'):
                bind_request_parser(entry)
            assert not entry._engine_forward_fns
        else:
            bind_request_parser(entry)
            assert isinstance(entry._engine_forward_fns[node],native().RustImplementation)
            assert entry._engine_forward_fns[node].kind=='forward'
            assert entry._forward_legacy[node] is False
    finally:
        parser.close()


def test_entry_assets_do_not_inherit_python_request_execution():
    from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import HunyuanImage3RequestParser
    for cls in (RequestParser, HunyuanImage3RequestParser):
        for name in ("parse_request", "_parse_request", "_parse_request_item", "_messages_to_prompt_ids", "_emit_parsed_request_frames"):
            assert not hasattr(cls, name), (cls, name)


class AlternateLocalRequestParser(LocalRequestParser):
    def initialize_request_assets(self):
        self.tokenizer = tokenizer()
        self.tokenizer.chat_template = "world " + self.tokenizer.chat_template


@pytest.mark.parametrize("implementation", ["entry.parse_text_request", "entry.parse_multimodal_request"])
def test_native_engines_bind_each_graph_declared_tokenizer_and_keep_outputs_isolated(implementation):
    async def run(memory):
        plans = {
            "first": parse_plan(call_name="first"),
            "second": parse_plan("llm_other", call_name="second", implementation=implementation, parser_class=
                "omni_flow.compute_flow.entry.tests.test_request_parsing.AlternateLocalRequestParser"),
        }
        entry = LocalEntry("entry", "", config={"max_running_requests": 8},
            global_config={"llm": {}, "llm_other": {}}, memory_manager=memory,
            _compiled_plans=plans, _test_mode=True)
        initialize_entry_parsers(entry)
        try:
            entry.start()
            messages = [{"role": "user", "content": "hello world"}]
            expected = tokenizer().apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
            handles = await asyncio.gather(*(entry.start_graph_call(
                name, f"separate-{index}", {"input_request": json.dumps({"messages": messages, "sampling_params": {"max_new_tokens": 1}})},
                gc_id=f"separate-{index}") for index, name in enumerate(("first", "second", "first", "second"))))
            results = await asyncio.wait_for(asyncio.gather(*(collect_tensor_results(memory,handle) for handle in handles)), 20)
            for index, (frames,decoded) in enumerate(results):
                assert 'full_text_ids' in frames[0].wait_outputs_or, repr(frames)
                tensor, = frames[0].wait_outputs_or['full_text_ids']
                assert decoded[0]["full_text_ids"] == [([2] if index % 2 else []) + expected]
        finally:
            await entry.stop_async()
        assert not entry._inline_request_parsers
    with tensor_memory() as memory:
        asyncio.run(run(memory))
