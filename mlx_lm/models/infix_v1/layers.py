# Copyright © 2026 Apple Inc.

from typing import Any, Literal, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.layers.common import swiglu
from mlx_lm.layers.moe import SwitchGLU
from mlx_lm.layers.rope import initialize_rope
from mlx_lm.models.infix_v1.config import ModelArgs

__all__ = [
    "Attention",
    "MLP",
    "MoE",
    "DecoderLayer",
]


class Attention(nn.Module):

    def __init__(self, config: ModelArgs, type: Literal["sliding", "full"]):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.num_attention_heads = (
            config.num_attention_heads
            if type == "full"
            else config.swa_num_attention_heads
        )
        self.num_key_value_heads = (
            config.num_key_value_heads
            if type == "full"
            else config.swa_num_key_value_heads
        )
        self.head_dim = config.head_dim if type == "full" else config.swa_head_dim
        self.v_head_dim = config.v_head_dim if type == "full" else config.swa_v_head_dim
        self.rms_norm_eps = config.rms_norm_eps

        self.rope_theta = config.rope_theta if type == "full" else config.swa_rope_theta
        self.partial_rotary_factor = (
            config.partial_rotary_factor
            if type == "full"
            else config.swa_partial_rotary_factor
        )
        self.max_position_embedding = config.max_position_embeddings

        self.q_proj = nn.Linear(
            self.hidden_size, self.head_dim * self.num_attention_heads, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.head_dim * self.num_key_value_heads, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.v_head_dim * self.num_key_value_heads, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.v_head_dim, self.hidden_size, bias=False
        )

        self.q_norm = nn.RMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=self.rms_norm_eps)

        self.rope = initialize_rope(
            dims=int(self.head_dim * self.partial_rotary_factor),
            base=self.rope_theta,
            traditional=False,
            scaling_config={"rope_type": "default"},
            max_position_embeddings=self.max_position_embedding,
        )

        self.softmax_type = config.softmax_type
        if self.softmax_type == "learnable":
            self.softmax_offset = mx.zeros((self.num_attention_heads,))
        else:
            self.softmax_offset = None

        self.scaling = self.head_dim**-0.5

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[Any] = None,
        mask: Optional[Any] = None,
    ) -> mx.array:

        batch_size, seq_len, _ = hidden_states.shape

        queries = (
            self.q_proj(hidden_states)
            .reshape(batch_size, seq_len, -1, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        keys = (
            self.k_proj(hidden_states)
            .reshape(batch_size, seq_len, -1, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        values = (
            self.v_proj(hidden_states)
            .reshape(batch_size, seq_len, -1, self.v_head_dim)
            .transpose(0, 2, 1, 3)
        )

        queries = self.q_norm(queries)
        keys = self.k_norm(keys)

        offset = 0
        if cache is not None:
            offset = cache.offset

        queries = self.rope(queries, offset)
        keys = self.rope(keys, offset)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        outputs = scaled_dot_product_attention(
            queries=queries,
            keys=keys,
            values=values,
            cache=cache,
            scale=self.scaling,
            mask=mask,
            sinks=self.softmax_offset,
        )

        outputs = outputs.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.o_proj(outputs)


class MLP(nn.Module):

    def __init__(self, config: ModelArgs, intermediate_size: int, limit: float = 0.0):
        super().__init__()

        self.limit = limit
        self.intermediate_size = intermediate_size

        self.hidden_size = config.hidden_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def __call__(self, hidden_states: mx.array) -> mx.array:

        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        if self.limit > 0.0:
            gate = mx.clip(gate, a_max=self.limit, a_min=None)
            up = mx.clip(up, a_max=self.limit, a_min=-self.limit)
        return self.down_proj(swiglu(gate, up))


class SwiGLUWithLimit(nn.Module):
    def __init__(self, limit: float = 0.0):
        super().__init__()
        self.limit = limit

    def __call__(self, x, gate):
        if self.limit > 0.0:
            gate = mx.clip(gate, a_max=self.limit, a_min=None)
            x = mx.clip(x, a_max=self.limit, a_min=-self.limit)
        return swiglu(gate, x)


class MoE(nn.Module):

    def __init__(self, config: ModelArgs, limit: float = 0.0):
        super().__init__()

        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size
        self.use_moe_router_bias = config.use_moe_router_bias

        if self.use_moe_router_bias:
            self.router_bias = mx.zeros((self.num_experts,), dtype=mx.float32)

        self.need_fp32_gate = config.need_fp32_gate
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)

        self.experts = SwitchGLU(
            input_dims=config.hidden_size,
            hidden_dims=config.moe_intermediate_size,
            num_experts=config.n_routed_experts,
            activation=SwiGLUWithLimit(limit=limit),
        )

    def __call__(self, hidden_states: mx.array) -> mx.array:

        if self.need_fp32_gate:
            router_logits = self.gate(hidden_states.astype(mx.float32))
        else:
            router_logits = self.gate(hidden_states)

        # _route
        scores = mx.sigmoid(router_logits.astype(mx.float32))
        orig_scores = scores
        if self.use_moe_router_bias:
            scores = scores + self.router_bias
        inds = mx.argpartition(-scores, kth=self.top_k, axis=-1)[..., : self.top_k]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(orig_scores, inds, axis=-1)
        if self.norm_topk_prob:
            denominator = scores.sum(axis=-1, keepdims=True)
            scores = scores / (denominator + 1e-20)

        scores = scores * self.routed_scaling_factor

        expert_outputs = self.experts(hidden_states, inds)
        expert_outputs = (
            (expert_outputs * scores[..., None])
            .sum(axis=-2)
            .astype(expert_outputs.dtype)
        )

        return expert_outputs


class DecoderLayer(nn.Module):

    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()

        self.layer_type = config.layer_types[layer_idx]
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        self.self_attn = Attention(
            config=config,
            type="full" if self.layer_type == "full_attention" else "sliding",
        )

        first_k = config.first_k_dense_replace
        moe_layers = set(range(first_k, config.num_hidden_layers))
        self.is_moe_layer = layer_idx in moe_layers

        if not self.is_moe_layer:
            self.mlp = MLP(
                config=config,
                intermediate_size=config.intermediate_size,
                limit=config.swiglu_limits_shared[layer_idx],
            )
        else:
            self.moe = MoE(config=config, limit=config.swiglu_limits[layer_idx])
            self.share_expert = MLP(
                config=config,
                intermediate_size=config.shared_expert_intermediate_size,
                limit=config.swiglu_limits_shared[layer_idx],
            )

        self.input_layernorm = nn.RMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            self.hidden_size, eps=self.rms_norm_eps
        )

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[Any] = None,
        mask: Optional[Any] = None,
    ) -> mx.array:

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states, cache=cache, mask=mask
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if self.is_moe_layer:
            hidden_states = self.moe(hidden_states) + self.share_expert(hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states
