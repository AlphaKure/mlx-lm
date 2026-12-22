# Copyright © 2026 Apple Inc.

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.olmicro import checkpoint
from mlx_lm.models.olmicro.config import ModelArgs
from mlx_lm.models.olmicro.layers import (
    AttentionDecoderLayer,
    LinearAttentionDecoderLayer,
)

__all__ = ["OlmicroModel", "Model"]


class OlmicroModel(nn.Module):

    def __init__(self, config: ModelArgs):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.embed_rms_norm_eps = config.embedding_norm_eps
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers
        self.layer_types = config.layer_types
        self.embed_scale = config.embed_scale

        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = [
            (
                AttentionDecoderLayer(config=config)
                if self.layer_types[idx] == "full_attention"
                else LinearAttentionDecoderLayer(config=config)
            )
            for idx in range(self.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.embed_norm = nn.RMSNorm(self.hidden_size, self.embed_rms_norm_eps)

        try:
            self.fa_idx = self.layer_types.index("full_attention")
        except:
            self.fa_idx = None
        try:
            self.la_idx = self.layer_types.index("linear_attention")
        except:
            self.la_idx = None

    def __call__(
        self, hidden_states: mx.array, cache: Optional[Any] = None
    ) -> mx.array:

        hidden_states = self.embed_tokens(hidden_states)
        hidden_states = hidden_states * self.embed_scale
        hidden_states = self.embed_norm(hidden_states)

        if cache is None:
            cache = [None] * len(self.layers)

        if self.fa_idx is not None:
            fa_mask = create_attention_mask(hidden_states, cache[self.fa_idx])

        if self.la_idx is not None:
            la_mask = create_ssm_mask(hidden_states, cache[self.la_idx])

        for layer, c in zip(self.layers, cache):
            if layer.layer_type == "full_attention":
                hidden_states = layer(
                    hidden_states=hidden_states, cache=c, mask=fa_mask
                )
            elif layer.layer_type == "linear_attention":
                hidden_states = layer(
                    hidden_states=hidden_states, cache=c, mask=la_mask
                )
            else:
                raise ValueError("Invalid attention type")

        hidden_states = self.norm(hidden_states)

        return hidden_states


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, config: ModelArgs):
        super().__init__()

        self.args = config
        self.model_type = self.args.model_type
        self.model = OlmicroModel(config=config)
        if not self.args.tie_word_embeddings:
            self.lm_head = nn.Linear(
                self.args.hidden_size, self.args.vocab_size, bias=False
            )

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None):

        out = self.model(hidden_states=inputs, cache=cache)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        else:
            return self.lm_head(out)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        caches = []
        for lt in self.args.layer_types:
            if lt == "linear_attention":
                caches.append(ArraysCache(size=4))
            else:
                caches.append(KVCache())
        return caches

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)
