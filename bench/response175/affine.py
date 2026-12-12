"""A small affine adjustment to the reconstructed keys and values."""

import torch


def stats(layers):
    return torch.stack(
        [
            torch.stack(
                [x[0, :, 4:-4].float().square().mean(1).sqrt() for x in pair[:2]]
            )
            for pair in layers
        ]
    )


def calibrate(layers, scales, coeff):
    out = []
    for i, pair in enumerate(layers):
        items = []
        for j, x in enumerate(pair[:2]):
            off, mul = coeff[i, j].unbind(0)
            y = x[0, :, 4:-4]
            update = (off * scales[i, j]).bfloat16()[:, None] + mul.bfloat16()[
                :, None
            ] * y
            items.append(torch.cat([x[:, :, :4], (y + update)[None], x[:, :, -4:]], 2))
        out.append(tuple(items) + tuple(pair[2:]))
    return out
