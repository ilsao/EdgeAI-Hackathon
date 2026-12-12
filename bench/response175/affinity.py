"""Identify direct continuation demand from attention only, without reading token identities."""

import torch


def signature(kv, queries):
    features = []
    for (k, _), q in zip(kv, queries):
        # Same four GQA queries as the final input position.
        q = q[0, :, -1].reshape(8, 4, 128)
        a = ((q @ k[0].transpose(1, 2)).float() / 128**0.5).softmax(-1)
        fields = [a[:, :, :4].sum(-1), a[:, :, -64:].sum(-1), a.square().sum(-1)]
        features.append(torch.stack(fields, 2).clamp_min(1e-6).log())
    return torch.stack(features).flatten()


def demand(kv, queries, params):
    return (signature(kv, queries) @ params[:-1] + params[-1]).item()
