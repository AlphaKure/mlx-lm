# Copyright © 2026 Apple Inc.

from typing import Any, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.layers.common import precise_swiglu
from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
from mlx_lm.models.olmicro.config import ModelArgs

__all__ = [
    "MLP",
    "ShortConvolution",
    "RMSNormGated",
    "GatedDeltaNet",
    "LinearAttentionDecoderLayer",
    "Attention",
    "AttentionDecoderLayer",
]


class MLP(nn.Module):

    def __init__(self, config: ModelArgs):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return self.down_proj(
            nn.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


class ShortConvolution(nn.Conv1d):

    def __init__(self, hidden_size: int, kernel_size: int, bias: bool = False):
        super().__init__(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            padding=0,
            bias=bias,
        )
        self.conv_kernel_size = kernel_size

    def __call__(
        self, hidden_states: mx.array, conv_states: Optional[mx.array] = None
    ) -> Tuple[mx.array, mx.array]:

        batch_size, seq_len, hidden_dim = hidden_states.shape

        if conv_states is not None:
            padded = mx.concatenate([conv_states, hidden_states], axis=1)
        else:
            padded = mx.concatenate(
                [
                    mx.zeros(
                        (batch_size, self.conv_kernel_size - 1, hidden_dim),
                        dtype=hidden_states.dtype,
                    ),
                    hidden_states,
                ],
                axis=1,
            )

        # hidden_states and cache
        return nn.silu(super().__call__(padded)), mx.contiguous(
            padded[:, -(self.conv_kernel_size - 1) :, :]
        )


class RMSNormGated(nn.Module):

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = mx.ones(hidden_size)
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        normed = mx.fast.rms_norm(x, self.weight, self.eps)
        return precise_swiglu(x, gate, normed)


class GatedDeltaNet(nn.Module):

    def __init__(self, config: ModelArgs):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_v_dim = config.linear_value_head_dim
        self.head_k_dim = config.linear_key_head_dim

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.allow_neg_eigval = config.linear_allow_neg_eigval
        self.eps = config.rms_norm_eps

        self.q_proj = nn.Linear(
            self.hidden_size, self.head_k_dim * self.num_k_heads, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.head_k_dim * self.num_k_heads, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.head_v_dim * self.num_v_heads, bias=False
        )
        self.a_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.g_proj = nn.Linear(
            self.hidden_size, self.head_v_dim * self.num_v_heads, bias=False
        )
        self.o_proj = nn.Linear(
            self.head_v_dim * self.num_v_heads, self.hidden_size, bias=False
        )

        self.q_conv1d = ShortConvolution(
            hidden_size=self.num_k_heads * self.head_k_dim,
            kernel_size=self.conv_kernel_size,
            bias=False,
        )

        self.k_conv1d = ShortConvolution(
            hidden_size=self.num_k_heads * self.head_k_dim,
            kernel_size=self.conv_kernel_size,
            bias=False,
        )

        self.v_conv1d = ShortConvolution(
            hidden_size=self.num_v_heads * self.head_v_dim,
            kernel_size=self.conv_kernel_size,
            bias=False,
        )

        self.A_log = mx.zeros(self.num_v_heads)
        self.dt_bias = mx.zeros(self.num_v_heads)

        self.o_norm = RMSNormGated(self.head_v_dim, eps=1e-5)

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[Any] = None,
        mask: Optional[Any] = None,
    ) -> mx.array:

        batch_size, seq_len, _ = hidden_states.shape

        queries = self.q_proj(hidden_states)
        keys = self.k_proj(hidden_states)
        values = self.v_proj(hidden_states)

        conv_q_states = cache[0] if cache is not None else None
        conv_k_states = cache[1] if cache is not None else None
        conv_v_states = cache[2] if cache is not None else None

        queries, conv_q_states = self.q_conv1d(queries, conv_q_states)
        keys, conv_k_states = self.k_conv1d(keys, conv_k_states)
        values, conv_v_states = self.v_conv1d(values, conv_v_states)

        queries = queries.reshape(batch_size, seq_len, -1, self.head_k_dim)
        keys = keys.reshape(batch_size, seq_len, -1, self.head_k_dim)
        values = values.reshape(batch_size, seq_len, -1, self.head_v_dim)

        # use_qk_l2norm_in_kernel inv_scale use q's dim eps = 1e-6
        queries, keys = normalize_qk(
            queries, keys, inv_scale=self.head_k_dim**-0.5, eps=1e-6
        )

        state = cache[3] if (cache is not None and cache[3] is not None) else None

        out, state = gated_delta_update(
            q=queries,
            k=keys,
            v=values,
            a=self.a_proj(hidden_states),
            b=self.b_proj(hidden_states),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state=state,
            mask=mask,
            use_kernel=not self.training,
            allow_neg_eigval=self.allow_neg_eigval,
        )

        if cache is not None:
            cache[0] = conv_q_states
            cache[1] = conv_k_states
            cache[2] = conv_v_states
            cache[3] = state
            cache.advance(seq_len)

        gate = self.g_proj(hidden_states)
        out = out.reshape(-1, self.head_v_dim)
        gate = gate.reshape(-1, self.head_v_dim)
        out = self.o_norm(out, gate)
        out = out.reshape(batch_size, seq_len, -1)

        return self.o_proj(out)


class LinearAttentionDecoderLayer(nn.Module):

    def __init__(self, config: ModelArgs):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.layer_type = "linear_attention"

        self.mlp = MLP(config)
        self.input_layernorm = nn.RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.linear_attn = GatedDeltaNet(config=config)
        self.ffn_layernorm = nn.RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = nn.RMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[Any] = None,
        mask: Optional[Any] = None,
    ) -> mx.array:

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.linear_attn(
            hidden_states=hidden_states, cache=cache, mask=mask
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.ffn_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)

        return residual + hidden_states


class Attention(nn.Module):

    def __init__(self, config: ModelArgs):

        super().__init__()

        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = self.head_dim**-0.5

        self.attention_bias = config.attention_bias
        self.rms_norm_eps = config.rms_norm_eps

        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_attention_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim,
            self.hidden_size,
            bias=self.attention_bias,
        )

        self.use_head_qk_norm = config.use_head_qk_norm
        self.use_attention_gate = config.use_attention_gate

        if config.use_head_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=self.rms_norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=self.rms_norm_eps)
        else:
            self.q_norm = nn.RMSNorm(
                self.num_attention_heads * self.head_dim, eps=self.rms_norm_eps
            )
            self.k_norm = nn.RMSNorm(
                self.num_key_value_heads * self.head_dim, eps=self.rms_norm_eps
            )

        if self.use_attention_gate:
            self.attn_gate = nn.Linear(
                self.hidden_size, self.num_attention_heads * self.head_dim, bias=False
            )

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[Any] = None,
        mask: Optional[Any] = None,
    ) -> mx.array:

        batch_size, seq_len, _ = hidden_states.shape

        queries = (
            self.q_proj(hidden_states)
            .reshape(batch_size, seq_len, self.num_attention_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        keys = (
            self.k_proj(hidden_states)
            .reshape(batch_size, seq_len, self.num_key_value_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        values = (
            self.v_proj(hidden_states)
            .reshape(batch_size, seq_len, self.num_key_value_heads, -1)
            .transpose(0, 2, 1, 3)
        )

        queries = self.q_norm(queries)
        keys = self.k_norm(keys)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scaling, mask=mask
        )

        if self.use_attention_gate:
            gates = (
                self.attn_gate(hidden_states)
                .reshape(batch_size, seq_len, -1, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            gates = nn.sigmoid(gates)
            output = output * gates

        output = output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.o_proj(output)


class AttentionDecoderLayer(nn.Module):

    def __init__(self, config: ModelArgs):

        super().__init__()
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.layer_type = "full_attention"

        self.self_attn = Attention(config=config)
        self.mlp = MLP(config=config)
        self.post_attention_layernorm = nn.RMSNorm(
            self.hidden_size, eps=self.rms_norm_eps
        )
        self.post_feedforward_layernorm = nn.RMSNorm(
            self.hidden_size, eps=self.rms_norm_eps
        )
        self.input_layernorm = nn.RMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        self.ffn_layernorm = nn.RMSNorm(self.hidden_size, eps=self.rms_norm_eps)

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[Any] = None,
        mask: Optional[Any] = None,
    ) -> mx.array:

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cache, mask)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.ffn_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)

        return residual + hidden_states
