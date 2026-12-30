# Copyright © 2026 Apple Inc.

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.infix_v1 import checkpoint
from mlx_lm.models.infix_v1.config import ModelArgs
from mlx_lm.models.infix_v1.layers import DecoderLayer

__all__ = [
    "InfixV1Model",
    "Model",
]


class InfixV1Model(nn.Module):

    def __init__(self, config: ModelArgs):
        super().__init__()

        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = [
            DecoderLayer(config=config, layer_idx=idx)
            for idx in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(self.hidden_size, self.rms_norm_eps)

        self.fa_idx = config.layer_types.index("full_attention")
        self.swa_idx = config.layer_types.index("sliding_attention")
        self.sliding_window = config.sliding_window

    def __call__(
        self, hidden_states: mx.array, cache: Optional[Any] = None
    ) -> mx.array:

        hidden_states = self.embed_tokens(hidden_states)

        if cache is None:
            cache = [None] * len(self.layers)

        assert self.fa_idx is not None, "Full Attention Index Not Found."
        fa_mask = create_attention_mask(hidden_states, cache[self.fa_idx])

        assert self.swa_idx is not None, "Sliding Attention Index Not Found."
        swa_mask = create_attention_mask(
            hidden_states, cache[self.swa_idx], window_size=self.sliding_window
        )

        for c, layer in zip(cache, self.layers):
            if layer.layer_type == "full_attention":
                hidden_states = layer(
                    hidden_states=hidden_states, cache=c, mask=fa_mask
                )
            else:
                hidden_states = layer(
                    hidden_states=hidden_states, cache=c, mask=swa_mask
                )

        return self.norm(hidden_states)


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.args = config
        self.model_type = config.model_type
        self.model = InfixV1Model(config=config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None) -> mx.array:

        outputs = self.model(hidden_states=inputs, cache=cache)
        return self.lm_head(outputs)

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def layers(self):
        return self.model.layers
