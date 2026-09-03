"""LlamaMoE-ASR example for omni-flow on NPU.

迁移来源: mllm-infer-asr commit 72acdc529 (moe asr llama based)。
适配框架: omni-flow control_flow_v2 + sglang on NPU (Ascend 910b)。

模块布局
--------
- ``role_impl/modeling/llama_moe_asr.py``  : sglang 模型类 ``LlamaMoEASRForCausalLM``
  （子类化 ``Qwen2MoeForCausalLM``，supports input_embeds 从 request_cache 输入）
- ``role_impl/audio_encoder.py``           : ``LlamaMoEASRAudioEncoderHook`` 模型适配
- ``compute_flow/encoder/audio_encoder/role.py``   : 通用动态批处理音频塔 role
- ``role_impl/sglang_backend_asr.py``      : ``LlamaMoEAsrSglangBackend``，覆写 LLM 后端
- ``encoder/``                             : DFSMN/Transformer encoder + Fbank/Cmvn/Delta/Splice
- ``graph.py``                             : 默认 stateless join_input → generate 图
- ``graph_history.py``                     : 使用 history_info 的 join_input → generate 图
- ``config_sglang.yaml`` / ``resource.yaml`` / ``start.sh``
"""
