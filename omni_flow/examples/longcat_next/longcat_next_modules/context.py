# from sglang.srt.models.extensible import ContextBase, register_ext_cls, capture
# from sglang.global_config import global_config
from .state_machine import StateEnum, StateMachine, StateMachineInput
from .visual_emb import VisualEmbeddingBridge
from ..encoder.configuration_omni import OmniConfig
from .special_token import init_spt, get_spt
from glob import glob
from safetensors import safe_open
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple
import torch


def _move_module_to_device(module: torch.nn.Module, device: str):
    """将模块搬到目标设备并转 bfloat16。

    follower 场景下构造期 Parameter 落 meta，需先 to_empty() 物化为真实显存；
    owner / 非共享场景下 Parameter 已在 CPU，走普通 .to(device)。
    """
    has_meta = any(p.device.type == "meta" for p in module.parameters())
    if has_meta:
        # ``Module.to_empty`` 会替换 meta Parameter；PyTorch 不会保留我们挂在
        # Parameter 上的 TP 分片元数据（_omni_flow_shard / output_dim 等）。
        # 后续 load_named_weights 因而把完整 checkpoint tensor 直接写入局部
        # TP shard，例如 (2048, 2048) -> (1024, 2048)，从而报 shape mismatch。
        # 先按全限定参数名保存属性，物化后恢复，保持正常的 checkpoint 分片逻辑。
        parameter_attrs = {
            name: dict(vars(parameter))
            for name, parameter in module.named_parameters()
        }
        module.to_empty(device=device)
        for name, parameter in module.named_parameters():
            for attr, value in parameter_attrs.get(name, {}).items():
                try:
                    setattr(parameter, attr, value)
                except Exception:
                    pass
    else:
        module.to(device)
    module.to(torch.bfloat16)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.runtime_context import get_exec

class LongcatOOverEmbContext():
    def __init__(self, base_lm, config_dict):
        self.base_lm = base_lm
        self.model_path = os.environ.get("OMNI_FLOW_MODEL_ROOT", None)
        self.config_path = os.path.join(self.model_path, "nmm_infer")
        self.config = OmniConfig.from_pretrained(self.config_path)
        self.sm_dict = {}
        self.codebook_sizes = self.config.visual_quantizer_config.codebook_sizes
        self.audio_codebook_sizes = self.config.audio_config.vq_config.codebook_sizes
        self.hidden_size = self.config.hidden_size
        self.intermediate_size = self.config.intermediate_size
        self.hidden_act = self.config.hidden_act
        self.rms_norm_eps = self.config.rms_norm_eps
        self.num_multi_ids = config_dict["num_multi_ids"]
        self.visual_enable = config_dict["visual_enable"]
        self.audio_enable = config_dict["audio_enable"]
        self.use_oe = config_dict["use_oe"]
        self.max_seq_len = 2048 # TODO:改成serverargs里的max_seq_len？但是太长了也会影响采样性能
        self._inited_for_decode_graphs = False
        # 构造期只建骨架，不加载权重、不搬设备。
        # 权重填充由 load_weights() 完成，该方法由上层 NmmSample.load_weights 在
        # sglang 的 load_weights 链路里统一调用。
        if self.visual_enable:
            self.visual_bridge_model = VisualEmbeddingBridge(
                codebook_sizes=self.codebook_sizes,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                hidden_act=self.hidden_act,
                rms_norm_eps=self.rms_norm_eps,
            )
        if self.audio_enable:
            self.audio_embed_layers = torch.nn.ModuleList([
                torch.nn.Embedding(codedim+1, self.hidden_size)
                    for i, codedim in enumerate(self.audio_codebook_sizes)
            ])
        init_spt(self.config_path)

    def ensure_state_machine(self, req) -> Tuple[StateMachine, bool]:
        """Return the request state machine, creating its initial state once.

        A fully cached intermediate request-cache frame does not enter the
        SGLang model, so ``forward_extend`` is legitimately skipped for that
        frame. Its next materialized frame can therefore arrive directly in
        sampling. Initializing lazily here keeps cached and cold requests on
        the same state-machine contract and is safe for normal extend frames
        because an existing machine is never reset.
        """

        sm = self.sm_dict.get(req.rid)
        if sm is not None:
            return sm, False
        sm = StateMachine(max_gen=1000)
        sm.process(
            StateMachineInput(
                gen_image=req.input_extra_infos.get("gen_image", False),
                gen_audio=req.input_extra_infos.get("gen_audio", False),
            )
        )
        self.sm_dict[req.rid] = sm
        return sm, True

    def load_weights(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        embed_tokens_weight: Optional[torch.Tensor] = None,
    ):
        """填充自管子模块（visual_bridge_model / audio_embed_layers）的权重。

        weights 迭代器处理的前缀：
          - "model.visual_tokenizer.visual_embedding_layer.pre_buffer.*"
            → visual_bridge_model.transformer_block
          - "model.audio_embed_layers.*"（use_oe=False）
            → audio_embed_layers

        embed_tokens_weight（可选）：完整的 embed_tokens.weight tensor，用于为
        visual_bridge_model.embedding_layers 和 use_oe 模式的 audio_embed_layers
        按 offset 切片填充。
        """
        PREFIX_VIS = "model.visual_tokenizer.visual_embedding_layer.pre_buffer."
        PREFIX_AUD = "model.audio_embed_layers."

        visual_pre_buffer: Dict[str, torch.Tensor] = {}
        audio_embed: Dict[str, torch.Tensor] = {}
        for name, tensor in weights:
            if self.visual_enable and name.startswith(PREFIX_VIS):
                visual_pre_buffer[name[len(PREFIX_VIS):]] = tensor
            elif self.audio_enable and not self.use_oe and name.startswith(PREFIX_AUD):
                audio_embed[name[len(PREFIX_AUD):]] = tensor

        if self.visual_enable and visual_pre_buffer:
            self.visual_bridge_model.transformer_block.load_state_dict(
                visual_pre_buffer, strict=True
            )
        if self.audio_enable and not self.use_oe and audio_embed:
            self.audio_embed_layers.load_state_dict(audio_embed, strict=True)

        if embed_tokens_weight is not None:
            self._load_embed_tokens_slice(embed_tokens_weight)

    def _load_embed_tokens_slice(self, embed_tokens_weight: torch.Tensor):
        """从完整的 embed_tokens.weight 按 offset 切片，填充 embedding 子层。"""
        if self.visual_enable:
            emb_sd: Dict[str, torch.Tensor] = {}
            offset = self.config.visual_offset
            for i, codedim in enumerate(self.codebook_sizes):
                emb_sd[f"{i}.weight"] = embed_tokens_weight[offset:offset + codedim + 1, :]
                offset += codedim
            self.visual_bridge_model.embedding_layers.load_state_dict(emb_sd, strict=True)

        if self.audio_enable and self.use_oe:
            emb_sd = {}
            offset = self.config.audio_offset
            for i, codedim in enumerate(self.audio_codebook_sizes):
                emb_sd[f"{i}.weight"] = embed_tokens_weight[offset:offset + codedim + 1, :]
                offset += codedim
            self.audio_embed_layers.load_state_dict(emb_sd, strict=True)

    def move_to_device(self, device: str = "cuda"):
        """将自管子模块搬到目标设备并转 bfloat16。"""
        if self.visual_enable:
            _move_module_to_device(self.visual_bridge_model, device)
        if self.audio_enable:
            _move_module_to_device(self.audio_embed_layers, device)
    
    def check_text_generation_only_in_batch(self, forward_batch: ForwardBatch):
        # 检查状态机中，是否所有 req 都是生文任务，是的话前后处理都简单处理即可。
        all_text_generation = True
        for req in forward_batch.reqs:
            sm, _created = self.ensure_state_machine(req)
            if sm.get_state() != StateEnum.GEN_TEXT_STAGE:
                # Do not return early: every request in a packed mixed batch
                # must have its state machine registered before sampling.
                all_text_generation = False
        return all_text_generation
    
    def init_for_decode_graphs(self):
        if self._inited_for_decode_graphs:
            return
        self._inited_for_decode_graphs = True
        from omni_flow.compute_flow.llm.backends.sglang.initialization import decode_graph_batch_sizes
        batches = decode_graph_batch_sizes(get_exec().graph)
        if not batches:
            raise ValueError("decode graph capture requires resolved nonempty batch sizes")
        self.cuda_graph_max_bs = max(batches)
        vocab_size = self.base_lm.config.vocab_size
        
        # ========== 公共 buffer ==========
        with torch.device("cuda"):
            self.decode_input_hidden_states = torch.full(
                (self.cuda_graph_max_bs, self.hidden_size),
                fill_value=0.0,
                dtype=torch.bfloat16,
            )
            self.decode_output_hidden_states = torch.full(
                (self.cuda_graph_max_bs, self.hidden_size),
                fill_value=0.0,
                dtype=torch.bfloat16,
            )
            self.decode_next_token_logits = torch.full(
                (self.cuda_graph_max_bs, vocab_size),
                fill_value=0.0,
                dtype=torch.float32,
            )
        
        # ========== 任务特定 buffer ==========
        # 只为当前实例启用的模态分配 buffer，避免多实例场景下无效的显存浪费
        if self.audio_enable:
            self._init_task_buffers("audio")
        if self.visual_enable:
            self._init_task_buffers("image")
    
    def _init_task_buffers(self, task_type: str):
        """初始化任务特定的 buffer
        
        Args:
            task_type: "audio" 或 "image"
        """
        prefix = f"_{task_type}"  # 用于内部存储的属性名后缀
        
        with torch.device("cuda"):
            # hidden states buffer
            setattr(self, f"hidden_states{prefix}", torch.full(
                (self.cuda_graph_max_bs, self.hidden_size),
                fill_value=0.0,
                dtype=torch.bfloat16,
            ))
            # 采样参数 buffer
            setattr(self, f"top_k{prefix}", torch.full(
                (self.cuda_graph_max_bs, 1),
                fill_value=1,
                dtype=torch.int64,
            ))
            setattr(self, f"top_p{prefix}", torch.full(
                (self.cuda_graph_max_bs, 1),
                fill_value=1.0,
                dtype=torch.float,
            ))
            setattr(self, f"temperature{prefix}", torch.full(
                (self.cuda_graph_max_bs, 1),
                fill_value=1.0,
                dtype=torch.float,
            ))
            setattr(self, f"repetition_penalty{prefix}", torch.full(
                (self.cuda_graph_max_bs, 1),
                fill_value=1.0,
                dtype=torch.float,
            ))
            setattr(self, f"cfg_scale{prefix}", torch.full(
                (self.cuda_graph_max_bs, 1),
                fill_value=1.8,
                dtype=torch.float,
            ))
            # The multimodal head has its own sampler and therefore cannot use
            # SGLang's text SamplingBatchInfo. Keep its request seed and token
            # position as graph inputs so replay remains request-local.
            setattr(self, f"sampling_seed{prefix}", torch.zeros(
                self.cuda_graph_max_bs,
                dtype=torch.int64,
            ))
            setattr(self, f"sampling_position{prefix}", torch.zeros(
                self.cuda_graph_max_bs,
                dtype=torch.int64,
            ))
            # past multi ids buffer
            setattr(self, f"past_multi_ids{prefix}", torch.full(
                (self.cuda_graph_max_bs, self.max_seq_len, 8),
                fill_value=0,
                dtype=torch.long,
            ))
            
    def collect_gen_type_indices(self, forward_batch: ForwardBatch) -> Tuple[List[int], List[int], List[int], List[int], List[int]]:
        """Collect indices for text/image/audio generation requests and CFG pairs.

        Returns:
            Tuple of (text_indices, image_indices, audio_indices, image_cfg_indices)
            image_cfg_indices: cfg_cond1,cfg_uncond1,cfg_cond2,cfg_uncond2,...
        """
        text_indices: List[int] = []
        image_indices: List[int] = []
        audio_indices: List[int] = []
        cfg_pair_to_roles: Dict[str, Dict[str, int]] = {}  # pair_id -> {"cond": idx, "uncond": idx}

        for req_idx, req in enumerate(forward_batch.reqs):
            gen_image = req.input_extra_infos.get("gen_image", False)
            gen_audio = req.input_extra_infos.get("gen_audio", False)

            if gen_image:
                image_indices.append(req_idx)
                pair_id = req.input_extra_infos.get("group_name", None)
                role = req.input_extra_infos.get("group_role", None)
                if pair_id is not None and role in ("cond", "uncond"):
                    pair_id = str(pair_id)
                    cfg_pair_to_roles.setdefault(pair_id, {})[role] = req_idx
            elif gen_audio:
                audio_indices.append(req_idx)
            else:
                text_indices.append(req_idx)

        # Build image_cfg_indices with interleaved cond/uncond ordering by pair_id
        # Odd rows: cond, even rows: uncond (e.g., [cond0, uncond0, cond1, uncond1, ...])
        image_cfg_indices: List[int] = []
        for pair_id in sorted(cfg_pair_to_roles.keys()):
            roles = cfg_pair_to_roles[pair_id]
            if "cond" in roles and "uncond" in roles:
                image_cfg_indices.append(roles["cond"])
                image_cfg_indices.append(roles["uncond"])

        return (text_indices, image_indices, audio_indices, image_cfg_indices)
