# Copyright © 2026 Apple Inc.

from dataclasses import dataclass, field
from typing import Dict, List

from mlx_lm.models.base import BaseModelArgs

__all__ = ["ModelArgs"]


@dataclass
class ModelArgs(BaseModelArgs):

    model_type: str = "olmicro"
    vocab_size: int = 100352
    hidden_size: int = 1536
    rms_norm_eps: float = 1e-06
    intermediate_size: int = 12288
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 256
    linear_conv_kernel_dim: int = 4
    linear_allow_neg_eigval: bool = True
    head_dim: int = 128
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    attention_bias: bool = False
    use_head_qk_norm: bool = True
    use_attention_gate: bool = True
    rope_parameters: Dict = field(default_factory=dict)
    max_position_embeddings: int = 65536
    num_hidden_layers: int = 30
    layer_types: List[str] = field(default_factory=list)
    embed_scale: float = 39.191835884530846
    embedding_norm_eps: float = 1e-06
    tie_word_embeddings: bool = False
