# Copyright © 2026 Apple Inc.

from dataclasses import dataclass, field
from typing import Dict, Optional

from mlx_lm.models.base import BaseModelArgs

__all__ = [
    "ModelArgs",
]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "param2moe"
    vocab_size: int = 128000
    hidden_size: int = 2048
    num_attention_heads: int = 32
    head_dim: Optional[int] = None
    partial_rotary_factor: Optional[float] = None
    num_key_value_heads: int = 8
    rope_theta: int = 500000
    rope_parameters: Dict = field(default_factory=dict)
    max_position_embeddings: int = 32768
    use_qkv_bias: bool = False
    use_qk_norm: bool = True
    rms_norm_eps: float = 1e-06
    num_experts: Optional[int] = None
    first_k_dense_replace: int = 1
    intermediate_size: int = 9216
    moe_intermediate_size: int = 2048
    num_experts_per_tok: int = 6
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    num_shared_experts: Optional[int] = None
    num_hidden_layers: int = 21
    moe_shared_expert_intermediate_size: int = 4096
