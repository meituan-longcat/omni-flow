"""Explicit native render/encode boundary; model business hooks stay Python."""
from __future__ import annotations

import asyncio
import json
import os
import threading
from copy import deepcopy

from omni_flow.utils.native_runtime.hook_adapters import async_implementation


class NativeRequestTokenizer:
    def __init__(self, tokenizer, *, threads=4, capacity=64, max_batch_size=32,
                 max_wait_ms=1.0, template_mode="rust", direct=False):
        if template_mode != "rust":
            raise ValueError("preprocess.template_mode must be rust; Python rendering is no longer supported")
        exporter = getattr(tokenizer, "export_native_tokenizer", None)
        for method_name in (() if callable(exporter) else ("encode", "__call__")):
            method = getattr(type(tokenizer), method_name, None)
            if method is not None and not getattr(method, "__module__", "").startswith("transformers."):
                raise TypeError(f"custom {method_name} cannot be exported implicitly; no Python encoding fallback")
        renderer = getattr(type(tokenizer), "apply_chat_template", None)
        if renderer is not None and not getattr(renderer, "__module__", "").startswith("transformers."):
            raise TypeError("custom apply_chat_template requires an explicit native template adapter")
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if not callable(exporter) and (backend is None or not callable(getattr(backend, "to_str", None))):
            raise TypeError(f"{type(tokenizer).__name__} cannot export a native tokenizer; no Python encoding fallback")
        self._source = tokenizer
        self._special_tokens = dict(getattr(tokenizer, "special_tokens_map", {}) or {})
        self._json = exporter() if callable(exporter) else backend.to_str()
        self.chat_template = getattr(tokenizer, "chat_template", None)
        if isinstance(self.chat_template, dict):
            if not self.chat_template or not all(isinstance(k, str) and isinstance(v, str)
                                                 for k, v in self.chat_template.items()):
                raise ValueError("chat templates must map names to template strings")
            self.chat_template = deepcopy(self.chat_template)
        self._settings = (threads, max_batch_size, capacity, max_wait_ms)
        self._direct = direct
        self._template_mode = template_mode
        self._native = None
        self._template_snapshot = None
        self._lock = threading.Lock()
        self._closed = False
        self._pid = os.getpid()

    def initialize(self):
        if os.getpid() != self._pid:
            raise RuntimeError("native tokenizer cannot be inherited after fork; use spawn")
        with self._lock:
            if self._closed:
                raise RuntimeError("request tokenizer is closed")
            if self._native is None:
                from omni_flow_preprocess_rust import BatchTokenizer
                template = self.chat_template
                templates_json = json.dumps(template, ensure_ascii=False) if isinstance(template, dict) else None
                self._native = BatchTokenizer(self._json, None if templates_json else template,
                                              *self._settings, chat_templates_json=templates_json)
                self._template_snapshot = deepcopy(self.chat_template)
                try:
                    if template:
                        self._validate_template()
                except BaseException:
                    self._native.close()
                    self._native = None
                    raise
            elif self.chat_template != self._template_snapshot:
                raise RuntimeError("chat_template cannot change after native initialization")
            return self._native

    def template_for_tools(self, tools=None):
        """Select by request capability, matching HF's default/tool_use contract."""
        if not isinstance(self.chat_template, dict):
            return self.chat_template
        name = "tool_use" if tools is not None and "tool_use" in self.chat_template else "default"
        if name not in self.chat_template:
            raise ValueError("chat template dictionary has no applicable default/tool_use template")
        return self.chat_template[name]

    def _validate_template(self):
        """Startup differential checks; actual request contexts still need model CI."""
        tools = [{"type": "function", "function": {"name": "lookup", "description": "Look up a city",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                 "required": ["city"]}}}]
        conversations = [
            ([{"role": "user", "content": "Hello 你好🙂 <>&\n"}], None),
            ([{"role": "system", "content": "Be helpful."},
              {"role": "user", "content": "Question"},
              {"role": "assistant", "content": "Answer"},
              {"role": "user", "content": ""}], None),
        ]
        if isinstance(self.chat_template, dict) and "tool_use" in self.chat_template:
            conversations.append(([{"role": "user", "content": "Look up 北京"}], tools))
        succeeded = 0
        for messages, tool_context in conversations:
            for generation in (False, True):
                try:
                    template = self.template_for_tools(tool_context)
                except ValueError:
                    if isinstance(self.chat_template, dict) and "default" not in self.chat_template and not tool_context:
                        continue
                    raise
                kwargs = {"tools": tool_context} if tool_context is not None else {}
                job = self._chat_job(messages, generation, False, kwargs)
                job["render_only"] = True
                actual = json.loads(self._native.process_batch([json.dumps(job, ensure_ascii=False)])[0])
                try:
                    expected = self._source.apply_chat_template(messages, tokenize=False,
                        add_generation_prompt=generation, chat_template=template, **kwargs)
                except Exception:
                    if "error" not in actual:
                        raise ValueError("native template accepted a context rejected by the Python template")
                    continue
                if actual.get("text") != expected:
                    raise ValueError("native template differs from reference rendering; provide a native template adapter")
                succeeded += 1
        if not succeeded:
            raise ValueError("native template has no valid standard chat validation context; use an explicit model adapter")

    def _run(self, job):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("synchronous tokenization must run on a business worker, not an asyncio loop")
        job = dict(job)
        job.setdefault("return_text", bool(job.get("render_only")))
        job.setdefault("return_attention_mask", False)
        encoded = json.dumps(job, ensure_ascii=False)
        if self._direct:
            # A parser process executes one request at a time. Avoid another
            # queue, Future callback and coalescing delay inside that process.
            result = json.loads(self.initialize().process_batch([encoded])[0])
        else:
            result = json.loads(self.initialize().submit_wait(encoded))
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def encode(self, text, *, add_special_tokens=True, **kwargs):
        if kwargs:
            raise ValueError(f"unsupported native encode options: {sorted(kwargs)}")
        return self._run({"text": text, "add_special_tokens": add_special_tokens})["input_ids"]

    def encode_segments(self, segments):
        """Encode control/plain prompt segments with added-vocab isolation."""
        return self._run({"segments": list(segments)})["input_ids"]

    def export_native_decoder(self):
        """Export the validated immutable codec for a native graph output owner.

        Incremental decoding uses the tokenizer decoder directly, without HF's
        whole-string cleanup; a custom decode method needs an explicit adapter.
        """
        self._decode_job([], False, False, {})
        return self._json

    def _decode_job(self, token_ids, skip_special_tokens, clean_up_tokenization_spaces, kwargs):
        if kwargs:
            raise ValueError(f"unsupported native decode options: {sorted(kwargs)}")
        # Exporting an encoder does not establish a custom decoder's semantics.
        for name in ("decode", "_decode", "clean_up_tokenization"):
            method = getattr(self._source, name, None)
            if method is not None and not getattr(method, "__module__", "").startswith("transformers."):
                raise TypeError("custom decode requires an explicit native decoder adapter")
        if not isinstance(token_ids, (list, tuple)) or any(
                isinstance(i, bool) or not isinstance(i, int) or not 0 <= i <= 0xffffffff
                for i in token_ids):
            raise ValueError("native decode requires a sequence of uint32 token IDs")
        cleanup = (getattr(self._source, "clean_up_tokenization_spaces", False)
                   if clean_up_tokenization_spaces is None else clean_up_tokenization_spaces)
        if not isinstance(skip_special_tokens, bool) or not isinstance(cleanup, bool):
            raise TypeError("native decode options must be boolean")
        return {"decode_ids": list(token_ids), "skip_special_tokens": skip_special_tokens,
                "clean_up_tokenization_spaces": cleanup,
                "cleanup_for_bpe": bool(getattr(self._source,
                    "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output", True))}

    def decode(self, token_ids, *, skip_special_tokens=False,
               clean_up_tokenization_spaces=None, **kwargs):
        """Whole-span decode. Streaming needs a request-owned native cursor."""
        return self._run(self._decode_job(token_ids, skip_special_tokens,
                                         clean_up_tokenization_spaces, kwargs))["text"]

    @async_implementation(decode)
    async def decode_async(self, token_ids, *, skip_special_tokens=False,
                           clean_up_tokenization_spaces=None, **kwargs):
        return (await self._run_async(self._decode_job(token_ids, skip_special_tokens,
                                    clean_up_tokenization_spaces, kwargs)))["text"]

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False,
                            return_dict=False, return_tensors=None, return_attention_mask=False,
                            continue_final_message=False, **kwargs):
        job = self._chat_job(messages, add_generation_prompt, continue_final_message, kwargs)
        job["render_only"] = not tokenize
        job["return_attention_mask"] = return_attention_mask
        result = self._run(job)
        if not tokenize:
            return result["text"]
        ids = result["input_ids"]
        if not return_dict and return_tensors is None:
            return ids
        output = self._format(ids, return_tensors, result.get("attention_mask"), return_attention_mask)
        return output if return_dict else output["input_ids"]

    def _chat_job(self, messages, add_generation_prompt, continue_final_message, kwargs):
        forbidden = {"padding", "truncation", "max_length", "return_assistant_tokens_mask", "tokenizer_kwargs", "chat_template"} & kwargs.keys()
        if forbidden:
            raise ValueError(f"unsupported native chat options: {sorted(forbidden)}")
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise TypeError("native chat input must be one list of message dictionaries")
        if continue_final_message:
            raise ValueError("continue_final_message is not supported by the native template contract")
        context = dict(self._special_tokens)
        context.update(kwargs)
        context.update(messages=messages, add_generation_prompt=add_generation_prompt)
        job = {"context": context}
        if isinstance(self.chat_template, dict):
            self.template_for_tools(kwargs.get("tools"))  # validate selection before submission
            job["template_name"] = "tool_use" if kwargs.get("tools") is not None and "tool_use" in self.chat_template else "default"
        return job

    async def _run_async(self, job):
        from omni_flow.utils.native_runtime.asyncio import call_native_owned
        import omni_flow_preprocess_rust as native
        if self._native is None:
            # Initialization validates against real Python template hooks and
            # belongs to startup/business execution, never the owner loop.
            from omni_flow.control_flow import native as control_native
            from omni_flow.utils.native_runtime.calls import invoke_business
            await invoke_business(control_native(), self.initialize)
        if self._closed or os.getpid() != self._pid:
            raise RuntimeError("request tokenizer is closed or inherited after fork")
        if self.chat_template != self._template_snapshot:
            raise RuntimeError("chat_template cannot change after native initialization")
        job = dict(job)
        job.setdefault("return_text", bool(job.get("render_only")))
        job.setdefault("return_attention_mask", False)
        # Keep the completion port alive until physical tokenization finishes,
        # even if the request observer is cancelled while admission is queued.
        result = json.loads(await call_native_owned(self._native.submit_async,
            native.NativeCompletionPort, json.dumps(job, ensure_ascii=False)))
        if "error" in result:
            raise ValueError(result["error"])
        return result

    @async_implementation(encode)
    async def encode_async(self, text, *, add_special_tokens=True, **kwargs):
        if kwargs:
            raise ValueError(f"unsupported native encode options: {sorted(kwargs)}")
        return (await self._run_async({"text": text, "add_special_tokens": add_special_tokens}))["input_ids"]

    @async_implementation(encode_segments)
    async def encode_segments_async(self, segments):
        return (await self._run_async({"segments": list(segments)}))["input_ids"]

    @async_implementation(apply_chat_template)
    async def apply_chat_template_async(self, messages, *, tokenize=True,
            add_generation_prompt=False, return_dict=False, return_tensors=None, return_attention_mask=False,
            continue_final_message=False, **kwargs):
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.calls import invoke_business
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if not is_default_hook(self._chat_job, NativeRequestTokenizer._chat_job):
            job = await invoke_business(native(), self._chat_job,
                (messages, add_generation_prompt, continue_final_message, kwargs))
        else:
            job = self._chat_job(messages, add_generation_prompt, continue_final_message, kwargs)
        job["render_only"] = not tokenize
        job["return_attention_mask"] = return_attention_mask
        result = await self._run_async(job)
        if not tokenize:
            return result["text"]
        ids = result["input_ids"]
        if not return_dict and return_tensors is None:
            return ids
        output = await invoke_business(native(), self._format, (ids, return_tensors, result.get("attention_mask"), return_attention_mask))
        return output if return_dict else output["input_ids"]

    @staticmethod
    def _format(ids, return_tensors, attention_mask=None, return_attention_mask=False, offset_mapping=None):
        from transformers.tokenization_utils_base import BatchEncoding
        output = {"input_ids": ids}
        if return_attention_mask:
            if attention_mask is None:
                raise ValueError("native tokenizer returned no requested attention mask")
            output["attention_mask"] = attention_mask
        if offset_mapping is not None:
            output["offset_mapping"] = offset_mapping
        if return_tensors is not None:
            if return_tensors != "pt":
                raise ValueError("native request tokenizer supports only return_tensors='pt'")
            import torch
            output = {key: torch.tensor([value], dtype=torch.long) for key, value in output.items()}
        return BatchEncoding(output)

    def __call__(self, text, *, add_special_tokens=True, return_tensors=None,
                 padding=False, truncation=False, max_length=None,
                 return_attention_mask=False, return_offsets_mapping=False, **kwargs):
        if kwargs:
            raise ValueError(f"unsupported native tokenizer options: {sorted(kwargs)}")
        if padding not in (False, "do_not_pad", "max_length") or truncation not in (False, True):
            raise ValueError("native single-text tokenizer supports max_length padding and boolean truncation")
        if (truncation or padding == "max_length") and (
            isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1
        ):
            raise ValueError("padding/truncation requires a positive max_length")
        result = self._run({"text": text, "add_special_tokens": add_special_tokens,
            "return_attention_mask": return_attention_mask, "return_offsets_mapping": return_offsets_mapping,
            "padding": padding == "max_length", "truncation": truncation,
            "max_length": max_length, "pad_token_id": getattr(self._source, "pad_token_id", None),
            "padding_side": getattr(self._source, "padding_side", "right"),
            "truncation_side": getattr(self._source, "truncation_side", "right")})
        return self._format(result["input_ids"], return_tensors, result.get("attention_mask"),
                            return_attention_mask, result.get("offset_mapping"))

    def __getattr__(self, name):
        if name in {"encode_plus", "batch_encode_plus", "tokenize", "backend_tokenizer", "_tokenizer", "batch_decode"}:
            raise AttributeError(f"{name} would bypass the native request tokenizer")
        return getattr(self._source, name)

    def close(self):
        if os.getpid() != self._pid:
            return
        with self._lock:
            self._closed = True
            native = self._native
        if native is not None:
            native.close()


_INITIALIZE_LOCK = threading.Lock()


def request_tokenizer(role, source):
    if source is None or isinstance(source, NativeRequestTokenizer):
        return source
    with _INITIALIZE_LOCK:
        wrappers = getattr(role, "_native_request_tokenizers", None)
        if wrappers is None:
            wrappers = role._native_request_tokenizers = {}
        wrapper = wrappers.get(id(source))
        if wrapper is None:
            settings = dict((getattr(role, "config", {}) or {}).get("preprocess", {}) or {})
            settings["direct"] = bool(getattr(role, "_direct_tokenization", False))
            settings.setdefault("capacity", getattr(role, "max_running_requests", 64))
            wrapper = NativeRequestTokenizer(source, **settings)
            wrappers[id(source)] = wrapper
            runtime = getattr(role, "_runtime", None)
            if runtime is not None:
                runtime.register_component(wrapper)
        return wrapper


def initialize_preprocessing(role):
    from .assets import _detect_template_content_format

    getter = getattr(role, "_get_tokenizer", None)
    source = getter() if getter is not None else getattr(role, "tokenizer", None)
    if source is not None:
        tokenizer = request_tokenizer(role, source)
        tokenizer.initialize()
        _detect_template_content_format(tokenizer)
    # Some backends use a separate request tokenizer from their engine's.
    source = getattr(role, "tokenizer", None)
    if source is not None:
        role.tokenizer = request_tokenizer(role, source)
        role.tokenizer.initialize()
        _detect_template_content_format(role.tokenizer)
