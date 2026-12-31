# Copyright © 2026 Apple Inc.

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.param2moe import checkpoint
from mlx_lm.models.param2moe.config import ModelArgs
from mlx_lm.models.param2moe.layers import DecoderLayer

__all__ = [
    "Model",
    "Param2MoEModel",
]


class Param2MoEModel(nn.Module):

    def __init__(self, config: ModelArgs):
        super().__init__()

        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        self.word_embeddings = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = [
            DecoderLayer(config=config, layer_idx=idx)
            for idx in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(self.hidden_size, self.rms_norm_eps)

    def __call__(
        self, hidden_states: mx.array, cache: Optional[Any] = None
    ) -> mx.array:

        hidden_states = self.word_embeddings(hidden_states)

        if cache is None:
            cache = [None] * len(self.layers)

        mask = create_attention_mask(hidden_states, cache[0])

        for c, block in zip(cache, self.layers):
            hidden_states = block(hidden_states=hidden_states, cache=c, mask=mask)

        return self.norm(hidden_states)


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.args = config
        self.model_type = config.model_type
        self.model = Param2MoEModel(config=config)

    def __call__(
        self, hidden_states: mx.array, cache: Optional[Any] = None
    ) -> mx.array:

        hidden_states = self.model(hidden_states=hidden_states, cache=cache)
        return self.model.word_embeddings.as_linear(hidden_states)

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.model.layers
