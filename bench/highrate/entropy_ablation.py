"""Paired, serialization-level lossless ablation on four independent articles."""
import io
import json
import sys
import zlib
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT, WORK, load_model, prefill, tokenizer
from evaluate import codec
from guard_entropy import Library
from screen import article


def serialized_size(value):
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.tell()


def recode(node, mode, library):
    if isinstance(node, torch.Tensor) and node.numel():
        raw = zlib.decompress(memoryview(node.numpy()))
        if mode == "plain":
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        packet = library.pack(raw, ans=False)
        assert library.unpack(packet, ans=False) == raw
        return packet
    if isinstance(node, (list, tuple)):
        return type(node)(recode(x, mode, library) for x in node)
    return node


@torch.inference_mode()
def main():
    out = WORK/"highrate_v1"
    roles = json.loads((out/"final.json").read_text())["roles"]
    model,tok,library = load_model(),tokenizer(),Library()
    samples = []
    for i in range(4):
        ids = tok(article(i), return_tensors="pt").input_ids.cuda()[:,:4096+i*768]
        _,kv,qs = prefill(model, ids, window=32)
        for role,name in roles.items():
            obj = codec(ROOT/"highrate"/"candidates"/role/"compress.py",1.,model,tok)
            payload = obj.compress(kv,qs,{"input_ids":ids, "context_length":ids.size(1)})
            sizes = {"deflate":serialized_size(payload)}
            for mode in ("plain","zstd"):
                sizes[mode] = serialized_size(recode(payload,mode,library))
            samples.append(dict(arm=name,article=i,raw=sum(t.nbytes for pair in kv for t in pair),**sizes))
            print(name, i, sizes, flush=True)
            del obj,payload
        del kv,qs
    (ROOT/"bench/highrate/results/entropy-ablation.json").write_text(json.dumps(samples,indent=2))


if __name__ == "__main__":
    main()
