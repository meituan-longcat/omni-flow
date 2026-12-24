import asyncio
import json
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from omni_flow_preprocess_rust import BatchTokenizer
from omni_flow.compute_flow.entry.preprocess.tokenizer import NativeRequestTokenizer


def tokenizer():
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "user": 3, "assistant": 4}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
        chat_template="{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}")


@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("offsets", [False, True])
@pytest.mark.parametrize("tensors", [None, "pt"])
def test_optional_alignment_columns_match_source(mask, offsets, tensors):
    source = tokenizer()
    source.pad_token = source.unk_token
    native = NativeRequestTokenizer(source)
    try:
        for side, padding_side in (("left", "left"), ("left", "right"), ("right", "left"), ("right", "right")):
            source.truncation_side = side
            source.padding_side = padding_side
            for text in ("hello", "世界 🙂 hello world", "hello world " * 12):
                options = dict(return_attention_mask=mask, return_offsets_mapping=offsets,
                               return_tensors=tensors, truncation=True, padding="max_length", max_length=8)
                expected, actual = source(text, **options), native(text, **options)
                for field, enabled in (("input_ids", True), ("attention_mask", mask), ("offset_mapping", offsets)):
                    assert (field in actual) == enabled
                    if enabled:
                        if tensors:
                            assert actual[field].equal(expected[field]), (text, side, field)
                        elif field == "offset_mapping":
                            assert [tuple(pair) for pair in actual[field]] == expected[field]
                        else:
                            assert actual[field] == expected[field]
    finally:
        native.close()


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_native_render_and_ids_equal_transformers(threads):
    source = tokenizer()
    native = NativeRequestTokenizer(source, threads=threads)
    try:
        for content in ["hello world", "中文🙂\n\t<>&", "", "hello " * 3000]:
            messages = [{"role": "user", "content": content}]
            for generation in [False, True]:
                for tokenize in [False, True]:
                    kwargs = dict(tokenize=tokenize, add_generation_prompt=generation, return_dict=False)
                    assert native.apply_chat_template(messages, **kwargs) == source.apply_chat_template(messages, **kwargs)
        assert native.initialize().threads == threads
    finally:
        native.close()


def test_mask_is_opt_in_for_raw_callable_and_chat_interfaces():
    source = tokenizer()
    native = NativeRequestTokenizer(source)
    messages = [{"role": "user", "content": "hello world"}]
    try:
        for option in (None, False, True):
            options = {} if option is None else {"return_attention_mask": option}
            raw = json.loads(native.initialize().process_batch([json.dumps({"text": "hello world", **options})])[0])
            direct = native("hello world", **options)
            chat = native.apply_chat_template(messages, return_dict=True, **options)
            async_chat = asyncio.run(native.apply_chat_template_async(messages, return_dict=True, **options))
            for result in (raw, direct, chat, async_chat):
                assert ("attention_mask" in result) == (option is True)
                if option is True:
                    assert result["attention_mask"] == [1] * len(result["input_ids"])
    finally:
        native.close()


def test_native_batch_partial_error_and_close():
    source = tokenizer()
    native = BatchTokenizer(source.backend_tokenizer.to_str(), source.chat_template, 2, 4, 8, 1.0)
    try:
        output = [json.loads(x) for x in native.process_batch([
            json.dumps({"text": "hello"}), "invalid JSON", json.dumps({"text": "world"})])]
        assert output[0]["input_ids"] == [1]
        assert "error" in output[1]
        assert output[2]["input_ids"] == [2]
        futures = [Future() for _ in range(4)]
        for f in futures:
            native.submit(json.dumps({"text": "hello world"}), f)
        native.close()
        assert all(json.loads(f.result(timeout=1))["input_ids"] == [1, 2] for f in futures)
        with pytest.raises(ValueError, match="closed"):
            native.submit("{}", Future())
    finally:
        native.close()


def test_unsupported_is_explicit_not_fallback():
    with pytest.raises(TypeError, match="no Python encoding fallback"):
        NativeRequestTokenizer(object())
    source = tokenizer()
    source.chat_template = "{{ strftime_now('%Y') }}"
    native = NativeRequestTokenizer(source)
    with pytest.raises(ValueError, match="unsupported native template"):
        native.initialize()
    native.close()
    with pytest.raises(ValueError, match="Python rendering is no longer supported"):
        NativeRequestTokenizer(source, template_mode="python")


def test_python_business_after_native_tokenization():
    class Business:
        def __init__(self):
            self.tokenizer = NativeRequestTokenizer(tokenizer(), threads=2)

        def _parse_request_item(self, meta, inputs):
            if inputs == "bad":
                raise ValueError("bad member")
            ids = self.tokenizer.encode(inputs)
            yield {"ids": ids, "owner": meta.gc_id}
            yield {"business_result": sum(ids) + 7}


    async def run():
        role = Business()
        try:
            async def member(index,text):
                return await asyncio.to_thread(
                    lambda: list(role._parse_request_item(SimpleNamespace(gc_id=str(index)),text)))
            results=await asyncio.gather(*(member(i,text) for i,text in
                enumerate(["hello","bad","world"])),return_exceptions=True)
            assert results[0] == [{"ids": [1], "owner": "0"}, {"business_result": 8}]
            assert isinstance(results[1], ValueError) and str(results[1]) == "bad member"
            assert results[2][-1] == {"business_result": 9}
        finally:
            role.tokenizer.close()
    asyncio.run(run())


def test_native_work_releases_gil_and_does_not_use_global_tokenizer_threads(monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    source = tokenizer()
    native = BatchTokenizer(source.backend_tokenizer.to_str(), None, 4, 16)
    stop = threading.Event()
    started = threading.Event()
    ticks = [0]

    def python_work():
        started.set()
        while not stop.is_set():
            if native.stats()["active"] > 0:
                ticks[0] += 1

    thread = threading.Thread(target=python_work)
    thread.start()
    started.wait()
    try:
        jobs = [json.dumps({"text": "hello world " * 20000})] * 16
        before = ticks[0]
        results = [json.loads(row) for row in native.process_batch(jobs)]
        assert ticks[0] > before
        assert all(row["input_ids"] == [1, 2] * 20000 for row in results)
        assert 1 < native.stats()["maximum_active"] <= 4
    finally:
        stop.set()
        thread.join()
        native.close()


def test_bounded_queue_waits_and_concurrent_close_drains_without_gil_deadlock():
    def native_threads():
        root = Path("/proc/self/task")
        result = set()
        for path in root.glob("*/comm"):
            try:
                if path.read_text().startswith("omni-tokenizer"):
                    result.add(path.parent.name)
            except FileNotFoundError:
                pass
        return result

    previous = native_threads()
    source = tokenizer()
    native = BatchTokenizer(source.backend_tokenizer.to_str(), None, 2, 2, 1, 0.0)
    futures = []
    for _ in range(12):
        future = Future()
        native.submit(json.dumps({"text": "hello world " * 5000}), future)
        futures.append(future)
    created = native_threads() - previous
    assert len(created) >= 3
    closers = [threading.Thread(target=native.close) for _ in range(2)]
    for thread in closers:
        thread.start()
    for thread in closers:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert all(json.loads(f.result(timeout=1))["input_ids"] == [1, 2] * 5000 for f in futures)
    assert native.stats()["active"] == 0
    deadline = time.monotonic() + 2
    while created & native_threads() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert not (created & native_threads())
    with pytest.raises(ValueError, match="closed"):
        native.process_batch([json.dumps({"text": "hello"})])


def test_completion_reentrant_submit_rejected_instead_of_deadlocking():
    source = tokenizer()
    native = BatchTokenizer(source.backend_tokenizer.to_str(), None, 2, 4)
    future = Future()
    callback_done = threading.Event()
    errors = []

    def callback(_future):
        try:
            native.submit("{}", Future())
        except ValueError as exc:
            errors.append(str(exc))
        finally:
            callback_done.set()

    future.add_done_callback(callback)
    try:
        native.submit(json.dumps({"text": "hello"}), future)
        assert callback_done.wait(timeout=5)
        assert errors and "completion callback" in errors[0]
    finally:
        native.close()


def test_sync_tokenization_on_async_owner_loop_is_rejected():
    async def run():
        native = NativeRequestTokenizer(tokenizer())
        try:
            with pytest.raises(RuntimeError, match="asyncio loop"):
                native.encode("hello")
        finally:
            native.close()
    asyncio.run(run())


def test_real_deepseek_template_and_token_ids():
    root = Path("/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/DeepSeek-V2-Lite")
    if not (root / "tokenizer.json").is_file():
        pytest.skip("local DeepSeek tokenizer assets unavailable")
    from transformers import AutoTokenizer
    source = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    native = NativeRequestTokenizer(source, threads=4)
    try:
        for i in range(32):
            messages = [{"role": "system", "content": "You are helpful.你好。"},
                        {"role": "user", "content": "Hello🙂\n" * (i + 1)},
                        {"role": "assistant", "content": "Answer"},
                        {"role": "user", "content": "继续"}]
            for tokenize in (False, True):
                assert native.apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=True, return_dict=False) == source.apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=True, return_dict=False)
            assert native.encode(messages[1]["content"]) == source.encode(messages[1]["content"])
    finally:
        native.close()


def test_native_receipts_c32_partial_failure_and_mixed_external_drain():
    from concurrent.futures import ThreadPoolExecutor

    source = tokenizer()
    native = BatchTokenizer(source.backend_tokenizer.to_str(), None, 4, 32, 2, 1.0)
    barrier = threading.Barrier(32)
    external = Future()
    external_done = threading.Event()
    external.add_done_callback(lambda _: external_done.set())

    def member(index):
        barrier.wait(timeout=10)
        job = "invalid JSON" if index == 7 else json.dumps({"text": "hello world"})
        return json.loads(native.submit_wait(job))

    try:
        with ThreadPoolExecutor(max_workers=32) as workers:
            results = list(workers.map(member, range(32)))
        assert "error" in results[7]
        assert all(value["input_ids"] == [1, 2] for i, value in enumerate(results) if i != 7)
        native.submit(json.dumps({"text": "hello"}), external)
        native.close()
        assert external_done.is_set()
        assert json.loads(external.result(timeout=1))["input_ids"] == [1]
        with pytest.raises(ValueError, match="closed"):
            native.submit_wait("{}")
    finally:
        native.close()


def test_native_wait_reentrant_from_external_callback_is_rejected():
    source = tokenizer()
    native = BatchTokenizer(source.backend_tokenizer.to_str(), None, 2, 4)
    done = threading.Event()
    errors = []
    future = Future()

    def callback(_):
        try:
            native.submit_wait("{}")
        except ValueError as exc:
            errors.append(str(exc))
        finally:
            done.set()

    future.add_done_callback(callback)
    try:
        native.submit(json.dumps({"text": "hello"}), future)
        assert done.wait(5)
        assert errors and "completion callback" in errors[0]
    finally:
        native.close()


@pytest.mark.parametrize("arguments", [
    "", "ensure_ascii=True", "indent=2", "indent=0", "indent=-1", "indent='\\t'",
    "separators=(',', ':')", "sort_keys=True", "ensure_ascii=True, indent=2, sort_keys=True",
    "False, 2, (',', ': '), True",
])
def test_native_tojson_matches_transformers(arguments):
    source = tokenizer()
    source.chat_template = "{{ messages | tojson(" + arguments + ") }}"
    native = NativeRequestTokenizer(source)
    messages = [{"role": "user", "content": "你好🙂 <>&'\\u003c\n\t\x7f", "extra": {
        "z": [None, True, False, {}, [], -0.0, 1.0, 1e-7, 1e-5, 1e15, 1e16, 1e20, 1.23e-10],
        "a": {"β": 1, "a": 2}}}]
    try:
        for tokenize in (False, True):
            assert native.apply_chat_template(messages, tokenize=tokenize, return_dict=False) == source.apply_chat_template(
                messages, tokenize=tokenize, return_dict=False)
    finally:
        native.close()


def test_real_vl_template_with_tools_matches_transformers():
    root = Path("/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/Qwen/Qwen3-VL-8B-Instruct")
    if not (root / "tokenizer.json").is_file():
        pytest.skip("local VL tokenizer assets unavailable")
    from transformers import AutoTokenizer
    source = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    native = NativeRequestTokenizer(source)
    tools = [{"type": "function", "function": {"name": "lookup", "description": "查询 <>&🙂", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
    messages = [{"role": "user", "content": "查一下天气"}]
    try:
        for selected in (None, tools):
            for generation in (False, True):
                for tokenize in (False, True):
                    kwargs = dict(tools=selected, add_generation_prompt=generation, tokenize=tokenize, return_dict=False)
                    assert native.apply_chat_template(messages, **kwargs) == source.apply_chat_template(messages, **kwargs)
    finally:
        native.close()


def test_native_tojson_roundtrips_finite_float_contexts():
    import math
    import random
    import struct
    randomizer = random.Random(42)
    values = [struct.unpack("d", randomizer.getrandbits(64).to_bytes(8, "little"))[0] for _ in range(1000)]
    values = [value for value in values if math.isfinite(value)]
    source = tokenizer()
    native = BatchTokenizer(source.backend_tokenizer.to_str(), "{{ numbers | tojson }}", 1, 1, 2, 0)
    try:
        result = json.loads(native.process_batch([json.dumps({"context": {"numbers": values}, "render_only": True})])[0])
        assert result["text"] == json.dumps(values, ensure_ascii=False)
    finally:
        native.close()


@pytest.mark.parametrize("operation", ["encode", "decode"])
def test_async_tokenizer_bounded_admission_parity_and_cancel_drain(operation):
    source = tokenizer()
    wrapper = NativeRequestTokenizer(source, threads=1, capacity=1,
                                     max_batch_size=1, max_wait_ms=30)
    core = wrapper.initialize()
    async def run():
        loop_thread = threading.get_ident()
        heartbeat = 0
        running = True
        async def pulse():
            nonlocal heartbeat
            while running:
                heartbeat += 1
                await asyncio.sleep(0)
        pulse_task = asyncio.create_task(pulse())
        try:
            # A saturated queue must yield without a worker waiting for space.
            texts = ["hello world " * 5000 for _ in range(12)]
            start = core.stats()["completed"]
            inputs = texts if operation == "encode" else [source.encode(text) for text in texts]
            method = getattr(wrapper, operation + "_async")
            oracle = getattr(source, operation)
            jobs = [asyncio.create_task(method(value)) for value in inputs]
            await asyncio.sleep(0)
            jobs[3].cancel()
            result = await asyncio.gather(*jobs, return_exceptions=True)
            assert isinstance(result[3], asyncio.CancelledError)
            assert all(value == oracle(inputs[i]) for i, value in enumerate(result) if i != 3)
            assert core.stats()["completed"] == start + len(jobs)
            assert core.stats()["active"] == 0
            assert heartbeat > 2
            for tokenize in (True, False):
                messages = [{"role": "user", "content": "hello world"}]
                assert await wrapper.apply_chat_template_async(messages, tokenize=tokenize,
                    add_generation_prompt=True) == source.apply_chat_template(messages,
                    tokenize=tokenize, add_generation_prompt=True, return_dict=False)
            with pytest.raises(ValueError, match="unsupported native encode"):
                await wrapper.encode_async("hello", truncation=True)
            assert threading.get_ident() == loop_thread
        finally:
            running = False
            await pulse_task
    try:
        asyncio.run(run())
    finally:
        wrapper.close()


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("cleanup", [False, True])
def test_native_decode_matches_fast_tokenizer(skip, cleanup):
    source = tokenizer()
    wrapper = NativeRequestTokenizer(source)
    try:
        for ids in [[], [1], [1, 2], [0, 1, 0, 2]]:
            options = dict(skip_special_tokens=skip, clean_up_tokenization_spaces=cleanup)
            expected = source.decode(ids, **options)
            assert wrapper.decode(ids, **options) == expected
            assert asyncio.run(wrapper.decode_async(ids, **options)) == expected
        with pytest.raises(AttributeError, match="bypass"):
            wrapper.batch_decode([[1]])
    finally:
        wrapper.close()
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(wrapper.decode_async([1]))


@pytest.mark.parametrize("ids", [[True], [-1], [2**32], [1.5], "12"])
def test_native_decode_rejects_invalid_ids(ids):
    wrapper = NativeRequestTokenizer(tokenizer())
    try:
        with pytest.raises(ValueError, match="uint32"):
            asyncio.run(wrapper.decode_async(ids))
    finally:
        wrapper.close()


def test_native_decode_protocol_isolated_errors():
    wrapper = NativeRequestTokenizer(tokenizer())
    try:
        jobs = [{"decode_ids": [1, 2]}, {"decode_ids": [-1]},
                {"decode_ids": [1], "text": "hello"},
                {"decode_ids": [1], "skip_special_tokens": "false"},
                {"text": "world"}]
        results = [json.loads(row) for row in wrapper.initialize().process_batch(
            [json.dumps(job) for job in jobs])]
        assert results[0]["text"] == "hello world"
        assert all("error" in row for row in results[1:4])
        assert results[4]["input_ids"] == [2]
    finally:
        wrapper.close()


def test_native_decode_bytelevel_unicode_and_cleanup():
    from tokenizers import decoders
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    source = PreTrainedTokenizerFast(tokenizer_object=backend)
    wrapper = NativeRequestTokenizer(source)
    try:
        for text in ["你好🙂", "I 'm here . It 's fine !", "\n\t", ""]:
            ids = source.encode(text)
            for cleanup in [False, True]:
                # Whole-span and incomplete UTF-8 semantics both match HF;
                # emitting every individual span as a delta is deliberately not claimed.
                for end in range(len(ids) + 1):
                    assert wrapper.decode(ids[:end], clean_up_tokenization_spaces=cleanup) == source.decode(
                        ids[:end], clean_up_tokenization_spaces=cleanup)
    finally:
        wrapper.close()


def test_native_decode_does_not_ignore_instance_override():
    source = tokenizer()
    source.decode = lambda ids, **kwargs: "custom"
    wrapper = NativeRequestTokenizer(source)
    try:
        with pytest.raises(TypeError, match="custom decode"):
            wrapper.decode([1])
    finally:
        wrapper.close()


def test_native_template_dictionary_selects_tools_and_preserves_snapshot():
    source = tokenizer()
    source.chat_template = {
        "default": "user {{ messages[-1].content }}",
        "tool_use": "assistant {% if tools %}{{ tools[0].function.name }} {% endif %}{{ messages[-1].content }}",
    }
    wrapper = NativeRequestTokenizer(source)
    messages = [{"role": "user", "content": "hello"}]
    tools = [{"type": "function", "function": {"name": "world", "parameters": {"type": "object"}}}]
    try:
        for selected in (None, [], tools):
            for tokenize in (True, False):
                options = dict(tools=selected, tokenize=tokenize, return_dict=False)
                assert wrapper.apply_chat_template(messages, **options) == source.apply_chat_template(messages, **options)
                assert asyncio.run(wrapper.apply_chat_template_async(messages, **options)) == source.apply_chat_template(messages, **options)
        wrapper.chat_template["tool_use"] = "changed"
        with pytest.raises(RuntimeError, match="cannot change"):
            asyncio.run(wrapper.apply_chat_template_async(messages, tools=tools))
    finally:
        wrapper.close()


def test_async_tokenization_uses_native_owner_without_private_python_task():
    async def scenario():
        source = tokenizer()
        target = NativeRequestTokenizer(source, threads=1)
        target.initialize()
        loop = asyncio.get_running_loop()
        previous = loop.get_task_factory()
        calls = []
        def factory(loop, coroutine, **kwargs):
            calls.append(coroutine)
            return asyncio.Task(coroutine, loop=loop, **kwargs)
        try:
            loop.set_task_factory(factory)
            assert await target.encode_async('hello world') == source.encode('hello world')
            assert calls == []
        finally:
            loop.set_task_factory(previous)
            target.close()
    asyncio.run(scenario())
