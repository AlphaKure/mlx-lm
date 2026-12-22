# Copyright © 2026 Apple Inc.

__all__ = [
    "sanitize",
]


def sanitize(model, weights):
    for key, value in weights.items():
        if "conv1d.weight" in key and value.ndim == 3 and value.shape[-1] != 1:
            weights[key] = value.moveaxis(2, 1)
    return weights
