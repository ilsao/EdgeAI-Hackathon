"""Context-only token distinctiveness. No vocabulary lists or task-specific rules."""

from types import MethodType

import torch


def distinctive(ids):
    def frequency(x):
        _, index, count = torch.unique(x, return_inverse=True, return_counts=True)
        return count[index].float().log()

    single = frequency(ids)
    pairs = frequency(ids * 1048576 + ids.roll(1))
    triples = frequency((ids * 1048576 + ids.roll(1)) * 1048576 + ids.roll(2))
    value = -(
        single * 0.40
        + (pairs + pairs.roll(-1)) * 0.22
        + (triples + triples.roll(-2)) * 0.08
    )
    value = torch.nn.functional.avg_pool1d(
        value[None, None], 5, 1, 2, count_include_pad=False
    )[0, 0]
    std, avg = torch.std_mean(value[4:-4])
    return ((value - avg) / std.clamp_min(0.5)).clamp(-2.0, 2.0)


def attach(obj, power):
    core = obj.importance

    def importance(self, kv, queries, info):
        scores = core(kv, queries, info)
        ids = (
            torch.as_tensor(info["input_ids"], device=scores.device).reshape(-1).long()
        )
        factor = (power * distinctive(ids)).exp()
        adjusted = scores * factor
        norm = scores[:, :, 4:-4].mean(-1, True) / adjusted[:, :, 4:-4].mean(
            -1, True
        ).clamp_min(1.0e-10)
        return adjusted * norm

    obj.importance = MethodType(importance, obj)
