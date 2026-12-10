"""Position selection experiments with the frozen group D compressor."""

import torch
import torch.nn.functional as F


def select_positions(key, query, heads, count, per_kv_head):
    """Score the historical prefix and reserve eight exact recent positions."""
    length = key.shape[2]
    recent = min(8, length)
    tail = torch.arange(length - recent, length, device=key.device)
    groups = key.shape[1] if per_kv_head else 1
    if count <= recent:
        return tail[-count:].expand(1, groups, -1)

    window = query.shape[2]
    query_groups = query.shape[1] // key.shape[1]
    if per_kv_head:
        # Each KV head serves four query heads. Give D's calibrated heads
        # additional weight, retaining a signal even for unrepresented groups.
        q = query.reshape(1, groups, query_groups, window, key.shape[-1])
        logits = q @ key.unsqueeze(2).transpose(-1, -2)
        weight = torch.ones(query.shape[1], device=key.device)
        weight[heads] = 4
        weight = weight.reshape(1, groups, query_groups, 1)
    else:
        h = torch.tensor(heads, device=key.device)
        logits = (query[:, h] @ key[:, h // query_groups].transpose(-1, -2)).unsqueeze(
            1
        )
        weight = 1.0
    logits = logits.float() * (key.shape[-1] ** -0.5)
    mask = torch.ones(window, window, dtype=torch.bool, device=key.device).triu(1)
    logits[..., -window:].masked_fill_(mask, -torch.inf)
    score = (logits.softmax(-1)[..., :-recent].sum(-2) * weight).sum(2)
    score = F.avg_pool1d(score, 5, stride=1, padding=2)
    prefix = score.topk(count - recent).indices.sort().values
    return torch.cat((prefix, tail.expand(1, groups, -1)), dim=-1)


def make_frontier(codec, root, model, tok):
    path = root / "calibration_variants/D/compress.py"

    def original(fraction):
        return codec(path, fraction, model, tok)

    variant_type = type(original(0.05))

    class Selector(variant_type):
        def compress(self, kv, queries, info):
            result = []
            for (key, value), q, heads, count in zip(
                kv, queries, self.heads, self.budgets(kv[0][0].shape[2]), strict=True
            ):
                positions = select_positions(key, q, heads, count, self.per_kv_head)
                index = positions.unsqueeze(-1).expand(
                    1, key.shape[1], -1, key.shape[-1]
                )
                result.append(
                    self.encode_layer(key.gather(2, index), value.gather(2, index))
                )
            return result

    def selector(fraction, grouped):
        obj = Selector(model, tok)
        obj.fraction = fraction
        obj.per_kv_head = grouped
        return obj

    bf16 = original(0.05)
    bf16.encode_layer = lambda k, v: (k, v)
    bf16.decompress = lambda kv: kv
    return {
        "D05": original(0.05),
        "B05": bf16,
        "W05": selector(0.05, False),
        "G05": selector(0.05, True),
        "G04": selector(0.04, True),
        "D08": original(0.08),
        "D12": original(0.12),
    }
