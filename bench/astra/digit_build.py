"""Package a character-conditioned correction learned without evaluation inputs."""

import inspect
import os
import zlib

import numpy as np
import torch

from build import swap
from config import FILES, read, sha
from dispatch import POOL

BASE = FILES / "asp_base"
OUT = FILES / "asp_digit"
CODE = "70108dd9a5caaf4059792501ea46a8e73daeeda860fca6cab5bbec9d7d484c6f"
ASSET = "73b92cf184354be055280a8af7b0b9ebbc91e6e15999260a2e2f6ec4666f1e26"


def check_base():
    assert sha(BASE / "compress.py") == CODE
    assert sha(BASE / "assets.pt") == ASSET


def digit_vocab(tok):
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
    labels = []
    for item in vocab:
        token = (item or "").lstrip("\u0120\u010a ")
        labels.append(alphabet.find(token) + 1 if len(token) == 1 else 0)
    return torch.tensor(labels, dtype=torch.uint8)


def active_rows(labels):
    current = labels.cuda().long()
    previous = current.roll(1)
    previous[previous > 10] = 0
    mask = (current > 0) | (previous > 0)
    mask[:4] = mask[-4:] = False
    pos = mask.nonzero().flatten()
    return pos, current[pos], previous[pos]


def support(payload, pos, n):
    ((fields, _), detail), _ = payload
    bits = np.frombuffer(zlib.decompress(fields[3].numpy()), dtype=np.uint8)
    pq = torch.from_numpy(np.unpackbits(bits).reshape(36, 8, n)).cuda().bool()
    keep = torch.ones_like(pq)
    keep.view(-1)[detail[0].long().cuda()] = False
    return pq[:, :, pos], keep[:, :, pos]


METHODS = '''
    digit_strength = 0.65
    previous_strength = 0.45
    letter_strength = 0.45
    pq_strength = 0.5
    digit_k = 1.0
    digit_v = 1.0

    def with_labels(self, packet, info):
        ids = torch.as_tensor(info["input_ids"]).reshape(-1).long().cpu()
        raw = self.letter_class[ids].numpy()
        return packet, standardize_bytes(zlib.compress(raw, 1))

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        return self.with_labels(self.base_compress(kv, queries, info), info)

    def encode_packet(self, kv, queries, info, tight):
        return self.with_labels(self.base_encode(kv, queries, info, tight), info)

    def fix_characters(self, layers, payload, labels):
        pos, current, previous = active_rows(labels)
        if not len(pos):
            return layers
        pq, keep = support(payload, pos, len(labels))
        head = torch.arange(8, device=pos.device)[:, None]
        strength = torch.where(current <= 10, self.digit_strength, self.letter_strength)
        strength = strength * (current != 0)
        lag = (previous != 0).float() * self.previous_strength
        # A row can depend on a current character and a preceding digit.
        # The 46 coefficients were jointly fitted in pre-RoPE coordinates.
        cur = (current - 1).clamp_min(0)
        prev = (previous + 35).clamp_min(36)
        for i, (k, v, _) in enumerate(layers):
            state = pq[i].long()
            coef = self.character_table[:, i]
            delta = (coef[state, head, cur].float() * strength[:, None] +
                     coef[state, head, prev].float() * lag[:, None])
            w = torch.where(pq[i], self.pq_strength, 1.0) * keep[i]
            dk, dv = (delta * w[..., None]).chunk(2, dim=-1)
            if self.digit_k:
                y = k[0].index_select(1, pos).float() + self.digit_k * rotary(dk, pos)
                k[0].index_copy_(1, pos, y.bfloat16())
            if self.digit_v:
                y = v[0].index_select(1, pos).float() + self.digit_v * dv
                v[0].index_copy_(1, pos, y.bfloat16())
        return layers

'''


def program():
    code = (BASE / "compress.py").read_text()
    code = swap(code, "    reserve = 24", "    reserve = 0")
    code = swap(code, "    residual_budget = 239", "    residual_budget = 291")
    code = swap(code, '        center = asset.pop("center")', '''        packed = asset.pop("character_codes").cuda()
        scale = asset.pop("character_scale").cuda()
        raw = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
        self.character_table = ((raw.float()-7) * scale).flatten(-2).half()
        center = asset.pop("center")''')
    code = swap(code, "        vocab = tokenizer.convert_ids_to_tokens(",
                "        self.letter_class = digit_vocab(tokenizer)\n        vocab = tokenizer.convert_ids_to_tokens(")
    code = swap(code, "    def compress(self, kv, queries, info):", "    def base_compress(self, kv, queries, info):")
    assert code.count("self.encode_packet(") == 2
    code = code.replace("self.encode_packet(", "self.base_encode(")
    code = swap(code, "    def encode_packet(self, kv, queries, info, tight):",
                METHODS + "    def base_encode(self, kv, queries, info, tight):")
    code = swap(code, "    def decompress(self, packet):", """    def decompress(self, compressed):
        packet, packed_labels = compressed""")
    code = swap(code, "        return add_delta(self.recover(payload), block)",
                """        layers = add_delta(self.recover(payload), block)
        labels = standardize_bytes(zlib.decompress(packed_labels.numpy()))
        return self.fix_characters(layers, payload, labels)""")
    code += "\n\n" + "\n\n".join(inspect.getsource(f) for f in (digit_vocab, active_rows, support))
    compile(code, "compress.py", "exec")
    return code


def build(tag, ridge):
    check_base()
    src = POOL / "results" / tag
    run = read(src / "run.json")
    assert run["digit_fit"] == "fit" and ridge > 0
    gram = torch.zeros(2, 36, 8, 46, 46, dtype=torch.float64)
    rhs = torch.zeros(2, 36, 8, 46, 256, dtype=torch.float64)
    total = 0
    for part in range(run["parts"]):
        data = torch.load(src / f"{part}.pt", map_location="cpu", weights_only=True)
        assert data["sha"] == CODE and data["seed"] == run.get("seed", 173814)
        assert [i for i, _, _ in data["examples"]] == [
            part + run["parts"]*j for j in range(run.get("docs", 5))
        ]
        total += sum(c for _, _, c in data["examples"])
        gram += data["gram"]
        rhs += data["rhs"]
    assert total > 0
    # Solve the two ridge problems jointly across all output channels.
    coef = torch.linalg.solve(gram + ridge*torch.eye(46), rhs).float()
    assert torch.isfinite(coef).all()
    blocks = coef.reshape(2, 36, 8, 46, 4, 64)
    step = (blocks.abs().amax(-1, True).clamp_min(1e-5) / 7).half()
    q = (blocks / step).round().clamp(-7, 7).add(7).byte()
    assets = torch.load(BASE / "assets.pt", weights_only=True, map_location="cpu")
    assets["character_codes"] = q[..., ::2] + 16*q[..., 1::2]
    assets["character_scale"] = step
    code = program().encode()
    OUT.mkdir(exist_ok=True)
    temp = OUT / f"digit-{os.getpid()}.tmp"
    try:
        with temp.open("wb") as f:
            torch.save(assets, f)
        assert temp.stat().st_size <= 100*2**20 and len(code) <= 2**20
        temp.replace(OUT / "assets.pt")
    finally:
        temp.unlink(missing_ok=True)
    (OUT / "compress.py").write_bytes(code)
    print("characters", total, "ridge", ridge, "rms", coef.square().mean((1,2,3,4)).sqrt().tolist())
    print("asp_digit", [(p.name, p.stat().st_size, sha(p)) for p in sorted(OUT.glob("*"))])
