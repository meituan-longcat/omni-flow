"""Model input normalization only; graph/HTTP mechanism regressions are Rust-owned."""
import unittest
from omni_flow.examples.deepseek_v2_llm_only.entry import Entry, _REQUEST_CONVERTER

class TestEntryInput(unittest.TestCase):
    def test_history_step_reaches_the_shared_parser_as_a_request_control(self):
        for extra in (False, True):
            payload = {"model":"deepseek-v2-llm-only-chat", "input_ids":[1],
                       "sampling_params":{"step":3}}
            payload["extra_body" if extra else "step"] = {"step":7} if extra else 7
            request = _REQUEST_CONVERTER.transform(payload)["input_params"]["input_request"]
            self.assertEqual(request["step"], 7)
            self.assertEqual(request["sampling_params"]["step"], 3)

    def test_pretokenized_text_preserves_ids_and_sampling(self):
        for extra in (False, True):
            payload = {"model":"deepseek-v2-llm-only-chat", "max_tokens":256, "stream":True}
            payload["extra_body" if extra else "input_ids"] = {"input_ids":[1,0,2,1]} if extra else [1,0,2,1]
            request = _REQUEST_CONVERTER.transform(payload)["input_params"]["input_request"]
            self.assertEqual(request["input_ids"], [1,0,2,1])
            self.assertEqual(request["sampling_params"]["max_new_tokens"], 256)
            self.assertNotIn("raw_text", request)

    def test_pretokenized_text_rejects_invalid_or_ambiguous_input(self):
        for ids in ([], [-1], [True], [1.0], [2147483648], "1", [[1]]):
            with self.assertRaises(ValueError):
                _REQUEST_CONVERTER.transform({"model":"deepseek-v2-llm-only-chat", "input_ids":ids})
        for key, value in (("messages", [{"role":"user","content":"hello"}]), ("raw_text", True),
                           ("tools", [{"type":"function"}]), ("chat_template_kwargs", {"x":1}),
                           ("raw_text", 0), ("tools", {}), ("messages", {}), ("chat_template_kwargs", [])):
            with self.assertRaises(ValueError):
                _REQUEST_CONVERTER.transform({"model":"deepseek-v2-llm-only-chat", "input_ids":[1], key:value})

    def test_openai_stop_reaches_generation_sampling(self):
        for extra in (False, True):
            payload = {"model":"deepseek-v2-llm-only-chat", "messages":[{"role":"user","content":"1+1?"}], "stream":True}
            stops = ["\n\nQuestion:"]
            if extra:
                payload["extra_body"] = {"stop":stops}
            else:
                payload["stop"] = stops
            envelope = _REQUEST_CONVERTER.transform(payload)
            self.assertEqual(envelope["input_params"]["input_request"]["sampling_params"]["stop"], stops)

    def test_runtime_converter_is_explicit_native_binding(self):
        self.assertIs(Entry._prepare_chat_request, _REQUEST_CONVERTER)

    def test_text_normalization_preserves_parts_and_roles(self):
        value = _REQUEST_CONVERTER.transform({"model":"deepseek-v2-llm-only-chat", "messages":[
            {"role":"system", "content":"follow instruction"},
            {"role":"user", "content":[{"type":"text", "text":"hi"},
                {"type":"image_url"}, {"type":"audio_url"}]},
            {"role":"invalid", "content":None}, "drop-this",
        ]})
        self.assertEqual(value["input_params"]["input_request"]["messages"], [
            {"role":"system", "content":"follow instruction"},
            {"role":"user", "content":"hi[image][audio]"},
            {"role":"user", "content":""},
        ])
