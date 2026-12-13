"""Build asp_vary with competitive K8V4 and K8V8 row allocation."""

import hashlib
from pathlib import Path

from build import swap

SUB = Path(__file__).resolve().parents[2] / "highrate/submissions"
SRC = SUB / "asp_mixnative"
LOW = SUB / "asp_mixk"
OUT = SUB / "asp_vary"
LOCK = {
    SRC / "compress.py": "0a8763d04c55d67bff40cbe530f2fef39c76e1837406329cf0f555f0b05816ef",
    SRC / "assets.pt": "73b92cf184354be055280a8af7b0b9ebbc91e6e15999260a2e2f6ec4666f1e26",
    LOW / "compress.py": "c7d03ebb6495e54def681c31aa0580d966fe2b3d2a16c8b840e86fc6d78e7d48",
    LOW / "assets.pt": "55f4e25c0436f6a1006d80ab9ae7726322779a8e9b4b2baf4a53e97d14107dc5",
}


QUANTIZE = '''
    def quantize(self, x, layer, head, group, power):
        x = x.float() - self.params["mean"][layer, head]
        raw = x @ self.params["basis"][layer, head].float()
        z = (raw @ self.params["rotate"][layer, head].float()) / self.params["scale"][
            layer, head
        ]
        book = self.params["keys" if head < 8 else "values"][layer, head % 8].float()
        bias = book.square().sum(-1)[:, None]
        groups, _, width = book.shape
        parts = []
        for block in z.split(1024):
            q = block[:, :groups*width].view(-1, width, groups).permute(2, 0, 1)
            err = 2 * (q @ book.transpose(1, 2)) - bias
            if head < 8:
                parts.append(err.argmax(-1).T.byte())
            else:
                # High symbols occupy 0..255. Internally mark the sixteen
                # low symbols with bit 8, stripped for entropy coding.
                first = err[..., 256:].argmax(-1).T.short() + 256
                second = err[..., :256].argmax(-1).T.short()
                parts.append(torch.stack((first, second), 1))
        code = torch.cat(parts)
        approx = self.coordinates(layer, head, group, code.view(-1, groups))
        if head >= 8:
            approx = approx.view(-1, 2, 128)
            raw = raw[:, None]
        gain = raw.norm(dim=-1) / approx.norm(dim=-1).clamp_min(1e-6)
        gain = (gain.pow(power) * 96).round().clamp(1, 255).byte()
        if head < 8:
            return code, gain, None
        # Measure both errors with the same gain rounding as the decoder.
        symbol = (10 * (gain.float()/88).log2()).round().clamp(0, 15)
        mag = (88 * torch.exp2(0.1 * symbol)).round() / 96
        error = (raw - approx*mag[..., None]).square().sum(-1)
        return code, gain, error

    v8_ratio = 0.35
    v8_order = "gain"
    v8_power = 1.0
    v8_shrink = 0.15
    v8_cost = 1.0
    low_price = 12.0
    mode_price = 0.15

    def row_price(self):
        ratio = min(1., max(0., self.v8_ratio))
        flag = self.mode_price if 0. < ratio < 1. else 0.
        return self.low_price + ratio*(self.price-self.low_price) + flag

    def choose_values(self, scores, mask, code, gain, error):
        rows = len(code)
        count = min(rows, max(0, int(self.v8_ratio * rows + 0.5)))
        if count in (0, rows):
            j = int(count == rows)
            return code[:, j].contiguous(), gain[:, j].contiguous()
        h, t = mask.flatten(0, 1).nonzero(as_tuple=True)
        score = scores.flatten(0, 1)[h, t].float().clamp_min(1e-10)
        if self.v8_order == "rank":
            priority = score
        elif self.v8_order == "reverse":
            priority = -score
        else:
            # Compare the two observed residuals under the calibrated V
            # projection. Normalize across heads before applying replay.
            def aggregate(x):
                return x.new_zeros(288).scatter_add_(0, h, x)
            widths = mask.sum(2).flatten().float().clamp_min(1)
            a, b = error.unbind(1)
            normalizer = (aggregate(a)/widths).clamp_min(1e-8)
            lift = ((a-b)/normalizer[h]).clamp(-0.5, 4)
            if self.v8_cost:
                # Six high symbols use the native distributions, while
                # each low symbol always costs four bits before copying.
                chan = h[:, None] * 15 + torch.arange(8, 14, device=h.device)
                freq = self.params["enc"][chan * 256 + code[:, 1].long()] >> 12
                bits = (12 - freq.float().clamp_min(1).log2()).sum(1)
                extra = (bits/8 - 3).clamp(0.75, 6).pow(self.v8_cost)
                lift = lift * (3 / extra)
            mean = (aggregate(lift) / widths).clamp(0.02, 1.5)
            if self.v8_order in ("head", "reverse_head"):
                # Group whole heads except at the budget boundary.
                group = mean * (aggregate(score)/widths).pow(self.v8_power)
                if self.v8_order == "reverse_head":
                    group = -group
                order = group.argsort().argsort()
                priority = order[h] + 0.5 * score/(score.max()+1e-8)
            elif self.v8_order == "gain":
                utility = lift.lerp(mean[h], self.v8_shrink)
                priority = score.pow(self.v8_power)*utility
            else:
                raise ValueError("v8_order")
        mode = torch.zeros(rows, device=priority.device, dtype=torch.long)
        mode[priority.topk(count, sorted=False).indices] = 1
        idx = torch.arange(rows, device=priority.device)
        return code[idx, mode], gain[idx, mode]

'''


FLAGS = '''

def value_flags(v):
    low = (v[:, 0] >= 256).numpy()
    if not low.any():
        return 0
    if low.all():
        return 1
    return standardize_bytes(zlib.compress(np.packbits(low), 1))


def value_modes(flags, counts):
    rows = sum(sum(s) for s in counts)
    if isinstance(flags, int):
        return torch.full((rows,), bool(flags), dtype=torch.bool)
    raw = np.frombuffer(zlib.decompress(flags.numpy()), dtype=np.uint8)
    return torch.from_numpy(np.unpackbits(raw)[:rows]).bool()
'''


def program():
    code = SRC.joinpath("compress.py").read_text()
    code = swap(code, "Nonlocal means over sparse correction rows.",
                "Variable V precision with query-independent nonlocal mixing.")
    code = swap(code, '        freq = asset.pop("freq")', '''        freq = asset.pop("freq")
        # Row 4320 is the uniform V4 alphabet. Each native table,
        # including all learned K8, V8 and gain tables, stays intact.
        low = torch.zeros_like(freq[:1])
        low[:, :16] = 256
        freq = torch.cat((freq, low))
        asset["values"] = torch.cat((asset["values"], asset.pop("v4")), 3)''')
    start = code.index("    def quantize(")
    stop = code.index("    @torch.inference_mode()", start)
    code = code[:start] + QUANTIZE + code[stop:]
    code = swap(code, "-138*count)/self.price", "-138*count)/self.row_price()")
    code = swap(code, "        fields = [[], [], [], []]", "        fields = [[], [], [], []]\n        errors = []")
    code = swap(code, "                    code, gain = self.quantize(", "                    code, gain, error = self.quantize(")
    code = swap(code, "                    fields[j].append(code)", """                    if j:
                        errors.append(error)
                    fields[j].append(code)""")
    code = swap(code, "        edges = torch.stack(edges).float()", """        kc, vc, kg, vg = [torch.cat(xs) for xs in fields]
        vc, vg = self.choose_values(scores, mask, vc, vg, torch.cat(errors))
        edges = torch.stack(edges).float()""")
    code = swap(code, "            *(torch.cat(xs).cpu() for xs in fields),",
                "            kc.cpu(), vc.cpu(), kg.cpu(), vg.cpu(),")
    code = swap(code, '        candidate = compact_wire(self, wire, payload), block, "v13_exact"',
                """        flags = value_flags(payload[0][0][0][5])
        candidate = compact_wire(self, wire, payload), block, flags""")
    code = swap(code, "unpack_exact(self, (packet[0], None))[0]", "unpack_exact(self, (packet[0], None), packet[2])[0]")
    code = swap(code, "def ans_rows(counts, lanes):", "def ans_rows(counts, lanes, low):")
    code = swap(code, "    rows = (groups[:, None] * 15 + chan).flatten()", """    rows = groups[:, None] * 15 + chan
    rows[:, 8:14] = torch.where(low.cuda()[:, None], 4320, rows[:, 8:14])
    rows = rows.flatten()""")
    code = swap(code, "rows, _, pad = ans_rows(counts, lanes)",
                "rows, _, pad = ans_rows(counts, lanes, v[:, 0] >= 256)")
    code = swap(code, "rows, _total, pad = ans_rows(counts, lanes)",
                "rows, _total, pad = ans_rows(counts, lanes, v[:, 0] >= 256)")
    assert code.count("torch.cat([k, v, gain[:, None]], 1)") == 2
    code = code.replace("torch.cat([k, v, gain[:, None]], 1)", "torch.cat([k, v.byte(), gain[:, None]], 1)")
    code = swap(code, "def ans_decode(counts, packed, dec, seeded=False):",
                "def ans_decode(counts, packed, dec, seeded, low):")
    code = swap(code, "def copy_decode(params, counts, side, mask, packed, table):",
                "def copy_decode(params, counts, side, mask, packed, table, low):")
    assert code.count("rows, total, pad = ans_rows(counts, len(seed))") == 2
    code = code.replace("rows, total, pad = ans_rows(counts, len(seed))",
                        "rows, total, pad = ans_rows(counts, len(seed), low)")
    code = swap(code, "def unpack_exact(obj, packet):", "def unpack_exact(obj, packet, flags):")
    code = swap(code, "    if bank is not None:\n        if len(offset) == 3 and",
                "    if bank is not None:\n        low = value_modes(flags, counts)\n        if len(offset) == 3 and")
    code = swap(code, 'sparse, (bank, ans[1]), offset[2]', 'sparse, (bank, ans[1]), offset[2], low')
    code = swap(code, 'obj.params["dec"], len(offset) == 3', 'obj.params["dec"], len(offset) == 3, low')
    code = swap(code, "    else:\n        k, v, g = ans",
                """        v = v.short() + 256 * low.short()[:, None]
    else:
        k, v, g = ans""")
    code += FLAGS
    compile(code, "compress.py", "exec")
    assert len(code.encode()) < 2**20
    return code


def build():
    # Combine already learned generic assets on CPU. No prefill or training.
    import torch
    for path, target in LOCK.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != target:
            raise ValueError(f"Unexpected source: {path}")
    code = program().encode()
    assets = torch.load(SRC / "assets.pt", map_location="cpu", weights_only=True)
    low = torch.load(LOW / "assets.pt", map_location="cpu", weights_only=True)
    assert low["values"].shape == (36, 8, 6, 16, 21)
    assert assets["values"].shape == (36, 8, 6, 256, 21)
    assets["v4"] = low["values"]
    OUT.mkdir(exist_ok=True)
    with (OUT / "assets.pt").open("wb") as f:
        torch.save(assets, f)
    assert (OUT / "assets.pt").stat().st_size <= 100 * 2**20
    (OUT / "compress.py").write_bytes(code)
    for path in sorted(OUT.iterdir()):
        print(path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
