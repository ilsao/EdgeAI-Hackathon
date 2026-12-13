"""Build asp_kv2 from the locked v13_exact code and assets.

KV² (https://arxiv.org/html/2610.03198v1, section 3) proposes selective
reconstruction. Here its attention peaks and v13's weighted KVzip peaks
share a per-head scale before the original v13 gate and residual allocator.
"""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SUBMISSIONS = ROOT / "highrate/submissions"
BASE = SUBMISSIONS / "v13_exact"
TARGET = SUBMISSIONS / "asp_kv2"
LOCK = ROOT / "bench/v13/v13_exact.json"


METHODS = '''    kv2_mix = 0.5
    kv2_fraction = 0.04
    kv2_chunk = 4096
    kv2_rate = 239
    kv2_offset = 500000
    kv2_fit_cap = 48

    def kv2_rows(self, n, count):
        # Estimated residual capacity after the detail rows and packet overhead.
        return max(1, int((self.kv2_rate * n - self.kv2_offset - 138 * count) / 15))

    def kv2_indices(self, kv, start, stop):
        """Average KeyDiff over all layer/head pairs, then restore text order."""
        size = stop - start
        score = kv[0][0].new_zeros(size, dtype=torch.float32)
        for k, _ in kv:
            unit = torch.nn.functional.normalize(k[0, :, start:stop].float(), dim=-1)
            mean = torch.nn.functional.normalize(unit.mean(1), dim=-1)
            score -= torch.bmm(unit, mean.unsqueeze(-1)).squeeze(-1).mean(0)
        count = max(1, int(size * self.kv2_fraction))
        return start + score.topk(count, sorted=False).indices.sort().values

    def kv2_peaks(self, kv, ids):
        """Condition sparse probes on the whole prefix, score only their own chunk."""
        n = ids.size(1)
        scores = kv[0][0].new_empty((len(kv), 8, n), dtype=torch.float32)
        # Balance the chunks so a short final fragment cannot dominate selection.
        chunks = (n + self.kv2_chunk - 1) // self.kv2_chunk
        for chunk in range(chunks):
            start, stop = n * chunk // chunks, n * (chunk + 1) // chunks
            replay = ids.index_select(1, self.kv2_indices(kv, start, stop))
            cache = DynamicCache.from_legacy_cache(kv)
            positions = torch.arange(replay.size(1), device=ids.device)

            def observe(module, args, kw, output):
                layer = module.layer_idx
                h = kw["hidden_states"]
                q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
                co, si = kw["position_embeddings"]
                a, b = q.chunk(2, -1)
                q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
                q = q[0].reshape(8, 4, -1, 128)
                keys = cache.layers[layer].keys[0]
                peak = scores.new_zeros(8, stop - start)
                # Bound temporary FP32 logits on long prompts. The denominator
                # includes all original keys plus the visible replay prefix.
                step = min(128, max(1, 1048576 // keys.size(1)))
                for i in range(0, q.size(2), step):
                    sub = q[:, :, i : i + step]
                    logits = (sub.flatten(1, 2) @ keys.transpose(1, 2)).reshape(
                        8, 4, sub.size(2), -1
                    ).float().mul_(128 ** -0.5)
                    logits[..., n:].masked_fill_(
                        positions[None] > positions[i : i + step, None], -torch.inf
                    )
                    attn = logits.softmax(-1)[..., start:stop]
                    peak = torch.maximum(peak, attn.amax((1, 2)))
                    del logits, attn
                scores[layer, :, start:stop] = peak

            with ExitStack() as stack:
                for block in self.model.model.layers:
                    hook = block.self_attn.register_forward_hook(observe, with_kwargs=True)
                    stack.callback(hook.remove)
                self.model.model(input_ids=replay, past_key_values=cache, use_cache=True)
            del observe, cache
        return scores

    @torch.inference_mode()
    def importance(self, kv, queries, info):
        if not (0 <= self.kv2_mix <= 1 and 0 < self.kv2_fraction <= 1 and self.kv2_chunk > 0):
            raise ValueError("invalid KV² configuration")
        if self.kv2_mix < 1:
            scores = self.zip_peaks(kv, queries, info)
        if self.kv2_mix > 0:
            ids = torch.as_tensor(info["input_ids"], device=kv[0][0].device).reshape(1, -1)
            assert ids.size(1) == kv[0][0].size(2)
            sparse = self.kv2_peaks(kv, ids)
            if self.kv2_mix == 1:
                scores = sparse
            else:
                # Match head-wise means, excluding the separately coded boundaries.
                avg = sparse[:, :, 4:-4].mean(-1, keepdim=True)
                ref = scores[:, :, 4:-4].mean(-1, keepdim=True)
                scaled = sparse * (ref / avg.clamp_min(1e-12))
                scores = torch.lerp(scores, torch.where(avg > 1e-12, scaled, scores), self.kv2_mix)
'''


def edit_once(raw, old, new):
    if raw.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return raw.replace(old, new)


def program(raw):
    raw = edit_once(raw, '"""v13_exact.', '"""asp_kv2.')
    raw = edit_once(raw, "    def importance(", "    def zip_peaks(")
    marker = "        # Calibrate local token importance"
    raw = edit_once(raw, marker, "        return scores\n\n" + METHODS + marker)
    raw = edit_once(raw, "    reserve = 96", "    reserve = 24")
    raw = edit_once(raw, "        count = capacity(wire, n)",
                    "        count = min(self.kv2_fit_cap, capacity(wire, n))")
    begin = raw.index("        rows = (\n", raw.index("    def allocate("))
    end = raw.index("        # Favor positions", begin)
    raw = raw[:begin] + "        rows = self.kv2_rows(n, count)\n" + raw[end:]
    compile(raw, "compress.py", "exec")
    return raw.encode("utf-8")


def build():
    files = {key: (BASE / key).read_bytes() for key in ("compress.py", "assets.pt")}
    if {k: hashlib.sha256(v).hexdigest() for k, v in files.items()} != json.loads(LOCK.read_bytes()):
        raise ValueError("v13_exact source differs from the reference hashes")
    files["compress.py"] = program(files["compress.py"].decode("utf-8"))
    if len(files["compress.py"]) > 2**20 or len(files["assets.pt"]) > 100 * 2**20:
        raise ValueError("submission exceeds competition size limits")
    TARGET.mkdir(exist_ok=True)
    for key, data in files.items():
        path = TARGET / key
        if path.exists():
            if path.read_bytes() != data:
                raise FileExistsError(f"Different file in candidate directory: {path}")
        else:
            with path.open("xb") as stream:
                stream.write(data)
    return {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
