from typing import Iterable, Optional, Tuple, Callable
import os
import torch
from transformers import AutoConfig
from sglang.srt.layers.dp_attention import (
    get_attention_tp_rank,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)

from torch import Tensor
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.models.longcat_flash import (
    LongcatFlashConfig
)
# from sglang.global_config import global_config
from .context import LongcatOOverEmbContext
from .input_processor import LongcatOOverEmbInputProcessor
from .output_processor import LongcatOOverEmbOutputProcessor


class NmmSample():
    def __init__(
        self,
        config: LongcatFlashConfig,
        language_model,
    ) -> None:
        config_dict = config.onmi_extra_info
        self.context = LongcatOOverEmbContext(base_lm = language_model, config_dict=config_dict["context"])
        self.input_processor = LongcatOOverEmbInputProcessor(language_model, self.context, config_dict["input_processor"])
        self.output_processor = LongcatOOverEmbOutputProcessor(language_model, self.context, config_dict["output_processor"])
        
    def load_weights(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        embed_tokens_weight: Optional[torch.Tensor] = None,
    ):
        """填充自管子模块（visual_bridge_model / audio_embed_layers /
        image_head / audio_head）的权重，并将自管模块搬到目标设备。

        weights 迭代器按前缀分流：
          - context 负责：visual_bridge_model transformer_block 和 audio_embed_layers
          - output_processor 负责：image_head / audio_head

        embed_tokens_weight（可选）：完整的 embed_tokens.weight，
        透传给 context 做 visual/audio embedding 层的切片填充。
        """
        CTX_PREFIXES = (
            "model.visual_tokenizer.visual_embedding_layer.pre_buffer.",
            "model.audio_embed_layers.",
        )
        OP_PREFIXES = ("visual_head.", "audio_head.")

        ctx_weights: list = []
        op_weights: list = []
        for name, tensor in weights:
            if any(name.startswith(p) for p in CTX_PREFIXES):
                ctx_weights.append((name, tensor))
            elif any(name.startswith(p) for p in OP_PREFIXES):
                op_weights.append((name, tensor))

        # 先物化（follower meta → to_empty；owner/非共享 CPU → .to("cuda")）
        self.context.move_to_device("cuda")
        self.output_processor.move_to_device("cuda")

        self.context.load_weights(iter(ctx_weights), embed_tokens_weight=embed_tokens_weight)
        self.output_processor.load_weights(iter(op_weights))

    def embedding_lookup(
        self,
        input_ids_list, device, kwargs
    ):
        return self.input_processor.get_emb(input_ids_list)
        
        
    def sample(
        self,
        forward_batch: ForwardBatch,
        sample_func: Callable,
        text_logits_output: LogitsProcessorOutput,
    ):    
        if forward_batch.forward_mode.is_extend():
            self.input_processor.forward_extend(None, None, forward_batch, None)
        
        self.output_processor.forward(forward_batch=forward_batch, text_logits_output=text_logits_output, sample_func=sample_func)
        if self.output_processor.enable_cuda_graph and self.output_processor.replay_cuda_graph:
            self.output_processor.replay_one_config_decode(forward_batch, text_logits_output, sample_func)
        output_text_ids = forward_batch.next_token_ids.clone()
        output_multi_ids = forward_batch.temp_multi_ids.clone()
        output_embeddings = self.input_processor.forward(input_ids=output_text_ids, 
                                                         input_multi_ids=output_multi_ids,
                                                         forward_batch=forward_batch)
        return output_text_ids.reshape(forward_batch.batch_size, ), \
            {
                "output_multi_ids":output_multi_ids, 
                "input_embedding": output_embeddings,
            }

    def capture_one_decode(
        self,
        forward_batch: ForwardBatch,
        model_runner, 
    ):
        if self.output_processor.enable_cuda_graph:
            self.output_processor.capture_one_config_decode(forward_batch.batch_size, forward_batch, model_runner)