# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral building blocks for encoder and decoder model definitions."""

from .attention import (
    FlashAttention3PackedAttentionBackend,
    PackedAttention,
    PackedAttentionBackend,
    PackedSequenceInput,
    PackedSequenceMetadata,
    ParallelPackedAttention,
    create_attention_backend,
    materialize_packed_sequence_metadata,
    register_attention_backend,
    use_packed_sequence_metadata,
)
from .checkpoint import (
    ModuleLoadReport,
    iter_safetensor_weights,
    load_module_from_safetensors,
    load_module_from_torch_checkpoint,
    load_safetensor_state_dict,
    load_torch_state_dict,
)
from .layers import (
    ColumnParallelLinear,
    ParallelLMHead,
    RMSNorm,
    rms_norm,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from .loader import ModelLoadMixin, load_model, shared_weights_enabled
from .gpt2_tokenizer import GPT2BPETokenizer
from .module import ParallelModule
from .parallel import TensorParallelContext
from .weights import (
    ParameterShard,
    load_named_weights,
    load_parameter,
    load_parameter_part,
)
from .sentencepiece_tokenizer import LlamaSentencePieceTokenizer
from .vision_transformer import (
    VisionTransformer,
    dinov2_vit_large_patch14,
    siglip_vit_so400m_patch14,
)
from .wan_vae import Wan2_2_VAE, WanVideoVAE, build_wan_vae, load_wan_vae_weights
from .wan_autoencoder import AutoencoderKLWan, build_wan_autoencoder

__all__ = [
    "ColumnParallelLinear",
    "FlashAttention3PackedAttentionBackend",
    "GPT2BPETokenizer",
    "ModelLoadMixin",
    "LlamaSentencePieceTokenizer",
    "ModuleLoadReport",
    "PackedAttention",
    "PackedAttentionBackend",
    "PackedSequenceInput",
    "PackedSequenceMetadata",
    "ParallelLMHead",
    "ParallelPackedAttention",
    "ParallelModule",
    "ParameterShard",
    "RMSNorm",
    "rms_norm",
    "RowParallelLinear",
    "TensorParallelContext",
    "VocabParallelEmbedding",
    "create_attention_backend",
    "materialize_packed_sequence_metadata",
    "use_packed_sequence_metadata",
    "iter_safetensor_weights",
    "load_model",
    "load_module_from_safetensors",
    "load_module_from_torch_checkpoint",
    "load_named_weights",
    "load_parameter",
    "load_parameter_part",
    "load_safetensor_state_dict",
    "load_torch_state_dict",
    "register_attention_backend",
    "shared_weights_enabled",
    "VisionTransformer",
    "dinov2_vit_large_patch14",
    "siglip_vit_so400m_patch14",
    "Wan2_2_VAE",
    "WanVideoVAE",
    "build_wan_vae",
    "load_wan_vae_weights",
    "AutoencoderKLWan",
    "build_wan_autoencoder",
]
