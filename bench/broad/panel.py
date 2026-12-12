"""A second independent diagnostic on unseen synthetic texts with explicit short answers."""

import json
import os

import compare
import torch
from compare import p


def prepare():
    seed = int(os.getenv("QUERY_SEED", "20875313"))
    assert p.count == 80
    prose, dense = p.passage, p.dense

    def source(tok, i, seed):
        return (prose if i < 48 else dense)(tok, i, seed)

    p.passage = p.dense = source
    p.prepare(seed)
    tok = p.tokenizer()
    for i in p.examples:
        ids, probes = source(tok, i, seed)
        prompts = torch.load(p.tmp / f"queries{i}", weights_only=True)
        assert torch.load(p.tmp / f"prefix{i}", weights_only=True).tolist() == ids
        assert all(4096 <= len(ids) < len(ids) + len(q) <= 16384 for q in prompts)
        assert [q for q, _ in probes] == prompts[-3:]
        (p.tmp / f"labels{i}").write_text(json.dumps([a for _, a in probes]))


if __name__ == "__main__":
    if p.phase == "prepare":
        prepare()
    else:
        with torch.inference_mode():
            model, tok = p.load_model(), p.tokenizer()
            if p.phase == "encode":
                compare.encode(model, tok)
            else:
                compare.decode(model, tok, short=True)
