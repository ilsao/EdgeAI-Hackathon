"""Extra synthetic stress for the unmodified Keel article branch.

Keep each observed packet identical to the normal encoder's output. The
wrapper records pass number and torch.save sizes without changing returns.
The observation overhead makes this unsuitable as a speed test.
"""
import base64
import io
import os
from pathlib import Path
import random
from unittest.mock import patch

from config import FILES, read, save, sha
from dispatch import POOL

NAME = "asp_keel"
FAMILIES = ("bytes", "digits", "reordered", "constant", "ascii", "unicode", "uniform", "ledger")
LENGTHS = (4096, 8193, 12288, 16383, 16384)
LOCK = Path(__file__).with_name("blind-lock.json")


def tokens(tok, part, n):
    import torch
    family = FAMILIES[part]
    rng = random.Random(2395123 + 17*n + part)
    if family == "constant":
        ids = [tok.encode(" process", add_special_tokens=False)[0]]*n
    elif family == "uniform":
        ids = [rng.randrange(150000) for _ in range(n)]
    elif family == "reordered":
        words = [rng.randrange(150000) for _ in range(137)]
        ids = []
        while len(ids)<n:
            rng.shuffle(words)
            ids.extend(words)
    else:
        if family == "ledger":
            text = "".join(f"Item {j} => {rng.randrange(10**9):09d}  batch {j%37}\n" for j in range(2400))
        elif family == "unicode":
            text = "".join(chr(rng.randrange(0x4e00,0x9fff)) for _ in range(2*n))
        elif family == "digits":
            text = "".join(rng.choices("0123456789", k=4*n))
        elif family == "ascii":
            text = "".join(chr(rng.randrange(32, 127)) for _ in range(3*n))
        else:
            text = base64.b64encode(rng.randbytes(2*n)).decode()
        ids = tok.encode(text, add_special_tokens=False)
    assert len(ids)>=n
    return torch.tensor([ids[:n]],device="cuda")


def measure(obj, decoder, mod, model, tok, part, n):
    import torch
    from common import prefill
    ids = tokens(tok, part, n)
    assert not mod.complete_prompt(tok, ids)
    _, kv, q = prefill(model, ids, obj.query_window)
    limit = 1474560*n//1766
    passes = []
    original = obj._article.encode_packet

    def observe(kv, queries, info, tight):
        packet = original(kv, queries, info, tight)
        size = mod.article_archive_size(packet)
        passes.append(dict(tight=tight, size=size, slack=limit-size, fit=packet[1] is not None))
        return packet

    row = dict(family=FAMILIES[part], n=n, limit=limit, passes=passes)
    with patch.object(obj._article, "encode_packet", observe):
        try:
            packet = obj.compress(kv, q, dict(input_ids=ids, context_length=n))
        except AssertionError:
            if len(passes)!=2 or passes[-1]["slack"]>=0:
                raise
            return dict(row, passed=False)
    assert packet[0]=="article"
    del kv,q
    buf = io.BytesIO()
    torch.save(packet,buf)
    size = buf.tell()
    assert 0<size<=2*147456*n
    buf.seek(0)
    layers = decoder.decompress(torch.load(buf, map_location="cpu", weights_only=True))
    assert len(layers)==36
    flags = []
    for k,v,m in layers:
        assert k.shape==v.shape==(1,8,n,128) and k.dtype==v.dtype==torch.bfloat16
        assert m.shape==(1,8,n) and m.dtype==torch.bool
        flags.extend([k.isfinite().all(),v.isfinite().all(),m.any(-1).all()])
    assert torch.stack(flags).all()
    return dict(row, passed=True, size=size, ratio=147456*n/size)


def collect(folder, lock):
    rows = []
    shards = []
    for i, name in enumerate(FAMILIES):
        path = folder/f"{i}.json"
        part = read(path)
        assert part["lock"]==lock and part["source"]==sha(Path(__file__)) and part["part"]==i
        assert [r["n"] for r in part["rows"]]==list(LENGTHS)
        for row in part["rows"]:
            p = row["passes"]
            assert name==row["family"] and [a["tight"] for a in p]==(
                [False,True] if p[0]["slack"]<0 else [False])
            assert row["passed"]==(p[-1]["slack"]>=0)
        rows.extend(part["rows"])
        shards.append(dict(sha=sha(path),job=part["job"],part=i))
    summary = dict(n=len(rows),failed=sum(not r["passed"] for r in rows),
                   retries=sum(len(r["passes"])>1 for r in rows),
                   min_slack=min(r["passes"][-1]["slack"] for r in rows),
                   lock=lock,source=sha(Path(__file__)),shards=shards,rows=rows)
    save(folder/"summary.json",summary)
    print("keel margin", {k:summary[k] for k in ("n","failed","retries","min_slack")})


def run(task, model, tok):
    from profile_kv import module
    import torch
    assert __debug__ and task["parts"]==len(FAMILIES)
    part = task["part"]
    lock = read(LOCK)[NAME]
    assert lock=={f:sha(FILES/NAME/f) for f in ("compress.py","assets.pt")}
    folder = POOL/"results"/task["tag"]
    mod = module(NAME)
    with torch.inference_mode():
        obj, decoder = mod.KVCompressor(model,tok), mod.KVCompressor(None,None)
        rows = [measure(obj,decoder,mod,model,tok,part,n) for n in LENGTHS]
    save(folder/f"{part}.json",dict(lock=lock,source=sha(Path(__file__)),part=part,
         rows=rows,job=os.environ["SLURM_JOB_ID"]))
    print("keel margin",FAMILIES[part],[r["passes"][-1]["slack"] for r in rows])
    if all((folder/f"{i}.json").exists() for i in range(task["parts"])):
        try:
            (folder/"summarizing").mkdir()
        except FileExistsError:
            return
        collect(folder,lock)
