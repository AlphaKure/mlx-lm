# Copyright © 2026 Apple Inc.

import mlx.core as mx

__all__ = [
    "sanitize",
]


def sanitize(model, weights):

    for layer_idx in range(model.args.num_hidden_layers):

        if layer_idx < model.args.first_k_dense_replace:
            continue

        prefix = f"model.layers.{layer_idx}.moe"

        for name in ["gate_proj", "up_proj", "down_proj"]:
            weight_key = f"{prefix}.{name}.weight"
            scale_key = f"{prefix}.{name}.weight_scale"

            if weight_key not in weights:
                continue

            weight = weights.pop(weight_key)
            if scale_key in weights:
                # mxfp4 (Infix-V1-preview)

                weight = weight.view(mx.uint32)
                weights[f"{prefix}.experts.{name}.scales"] = weights.pop(scale_key)

            weights[f"{prefix}.experts.{name}.weight"] = weight

    return weights
