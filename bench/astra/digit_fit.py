"""Learn additive character-conditioned corrections from synthetic prefixes."""

import sys
import time
from pathlib import Path

import torch

from common import load_model, prefill, tokenizer
from config import FILES, read, sha
from dispatch import POOL
from profile_kv import module


@torch.inference_mode()
def fit(task):
    from train import samples
    from digit_build import active_rows, check_base, digit_vocab, support

    check_base()
    part, parts = task["part"], task["parts"]
    seed, docs = task.get("seed", 173814), task.get("docs", 5)
    torch.manual_seed(seed + part)
    model = load_model().requires_grad_(False)
    tok = tokenizer()
    mod = module("asp_base")
    obj = mod.KVCompressor(model, tok)
    obj.reserve = 0
    obj.residual_budget = 291
    labels = digit_vocab(tok)
    # One design per precision state, layer and GQA head. K and V share
    # the design but have their own channels in the right hand side.
    gram = torch.zeros(2, 36, 8, 46, 46, device="cuda")
    rhs = torch.zeros(2, 36, 8, 46, 256, device="cuda")
    examples = []
    for j in range(docs):
        begin = time.time()
        index = part + j * parts
        seq, _ = samples(tok, index, seed)
        n = len(seq)
        codes = labels[torch.tensor(seq, dtype=torch.long)]
        pos, current, previous = active_rows(codes)
        if not len(pos):
            examples.append((index, n, 0))
            continue
        x = torch.cat((
            torch.nn.functional.one_hot(current, 37)[:, 1:],
            torch.nn.functional.one_hot(previous, 11)[:, 1:],
        ), 1).float()
        ids = torch.tensor([seq], device="cuda")
        _, kv, q = prefill(model, ids, 32)
        wire, block = obj.encode_packet(kv, q, dict(input_ids=ids, context_length=n), False)
        assert block is None
        payload = mod.unpack_wire(wire)
        restored = obj.recover(payload)
        pq, keep = support(payload, pos, n)
        for l, ((k, v), (kh, vh, _)) in enumerate(zip(kv, restored)):
            dk = k[0, :, pos].float() - kh[0, :, pos].float()
            dv = v[0, :, pos].float() - vh[0, :, pos].float()
            err = torch.cat((mod.rotary(dk, pos, True), dv), -1)
            # Suppress the one absolute INT4 row and never fit the edges.
            w = torch.stack((~pq[l], pq[l])) & keep[l]
            design = x.T[None, None] * w[:, :, None]
            gram[:, l].add_(design @ x)
            rhs[:, l].add_(design @ err)
        examples.append((index, n, len(pos)))
        print("digit fit", examples[-1], round(time.time()-begin, 2),
              round(torch.cuda.max_memory_allocated()/2**30, 2))
        del kv, q, restored, payload, wire
    output = POOL / "results" / task["tag"] / f"{part}.pt"
    assert torch.isfinite(rhs).all()
    torch.save(dict(gram=gram.cpu(), rhs=rhs.cpu(), examples=examples,
                    sha=sha(FILES / "asp_base" / "compress.py"), seed=seed), output)


def main(task):
    if task["digit_fit"] == "fit":
        fit(task)
    elif task["digit_fit"] == "build":
        from digit_build import build
        assert task["part"] == 0 and task["parts"] == 1
        build(task["source"], task.get("ridge", 32.0))
    else:
        raise ValueError(task["digit_fit"])


if __name__ == "__main__":
    main(read(Path(sys.argv[1])))
