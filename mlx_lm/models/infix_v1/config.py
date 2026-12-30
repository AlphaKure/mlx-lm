# Copyright © 2026 Apple Inc.

from dataclasses import dataclass, field
from typing import List

from mlx_lm.models.base import BaseModelArgs

__all__ = [
    "ModelArgs",
]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "infix_v1"
    hidden_size: int = 4096
    vocab_size: int = 129280
    layer_types: List = field(default_factory=list)
    num_attention_heads: int = 64
    num_key_value_heads: int = 4
    head_dim: int = 128
    v_head_dim: int = 128
    swa_num_attention_heads: int = 80
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 192
    swa_v_head_dim: int = 128
    rope_theta: float = 10000000.0
    swa_rope_theta: float = 50000.0
    partial_rotary_factor: float = 0.5
    swa_partial_rotary_factor: float = 0.334
    rms_norm_eps: float = 1e-05
    max_position_embeddings: int = 262144
    softmax_type: str = "learnable"
    first_k_dense_replace: int = 1
    num_hidden_layers: int = 42
    intermediate_size: int = 15488
    swiglu_limits_shared: List[float] = field(default_factory=list)
    n_routed_experts: int = 288
    num_experts_per_tok: int = 13
    moe_intermediate_size: int = 1408
    use_moe_router_bias: bool = True
    need_fp32_gate: bool = True
    routed_scaling_factor: float = 2.0
    norm_topk_prob: bool = True
    swiglu_limits: List[float] = field(default_factory=list)
    shared_expert_intermediate_size: int = 1408
    sliding_window: int = 512
