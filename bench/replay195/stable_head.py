"""Deterministic differentiation of the current packet, on the same dev inputs."""

import sys

import head_dev
import torch
from gradient_dev import gradient_layers


def stable_layers(model, cache, qs, std, step, loss):
    # Confine math SDPA to the temporary graph. The evaluator's forward path is unchanged.
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return gradient_layers(model, cache, qs, std, step, loss)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        head_dev.gradient_layers = stable_layers
        head_dev.evaluate("stable_head", 15)
    else:
        head_dev.summarize("stable_head", sys.argv[1])
