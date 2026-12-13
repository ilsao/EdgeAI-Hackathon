"""Use the verified complete-prompt stretch policy on top of asp_port.

The shared and delayed paths, sparse packet checks, stable group reductions,
and decoder come directly from asp_port. Probe memory belongs to a single
compress() call. The builder requires no model, CUDA imports or data.
"""
import ast
from hashlib import sha256

from build import SUB, materialize, swap
from freeze import fixed
from stretch_build import apply_stretch


SOURCE = SUB / "asp_port"
PORT_SHA = "86bbb0b6902b1425b5706a60644a2bad8cc78f2937705cca64317bbbdc4a3b5a"
ASSET_SHA = "f61f8d11032209da7e19fb156e1b2b039225e260ab5e01b12a13acc3149b2867"
SETTINGS = dict(direct_steps=32, direct_demand=0., extended_rows=32,
                extended_budget=62., extended_drop=.19, extended_holdout=6)


CACHE = '''
class _PassageCache(_ProbeCache):
    """Borrow the original prefix and retain only the appended probe states.

    The sequential teacher passes explicit positions and a full causal mask.
    The forced student uses one batched call. For both, _ProbeCache provides
    the concatenated K/V to the current layer without retaining a second
    full-length cache. The parent prefix is read-only.
    """
    def __init__(self, layers):
        super().__init__(layers, drop_last=True, single=True)
        self.suffix = [None] * len(layers)

    def get_seq_length(self, layer_idx=0):
        base = super().get_seq_length(layer_idx)
        suffix = getattr(self, "suffix", ())
        if layer_idx >= len(suffix) or suffix[layer_idx] is None:
            return base
        return base + suffix[layer_idx][0].size(-2)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        old = self.suffix[layer_idx]
        if old is not None:
            key_states = torch.cat((old[0], key_states), dim=-2)
            value_states = torch.cat((old[1], value_states), dim=-2)
        self.suffix[layer_idx] = (key_states, value_states)
        return super().update(key_states, value_states, layer_idx, cache_kwargs)


'''


def _memory(code):
    # The complete-prompt producer and the student read the same suffix K/V
    # layout. All position and attention reductions keep their original order.
    code = swap(code, "def stretch_hooks(", CACHE + "def stretch_hooks(")
    code = swap(code, """    cache = DynamicCache.from_legacy_cache([(k[:, :, :-1], v[:, :, :-1]) for k, v in kv])""",
                "    cache = _PassageCache(kv)")
    code = swap(code, """    cache = DynamicCache.from_legacy_cache(
        [(k[:, :, :-1], v[:, :, :-1]) for k, v, _ in layers])""",
                "    cache = _PassageCache(layers)")
    code = swap(code, """        k, v = cache.layers[i].keys[0], cache.layers[i].values[0]
        end = v[:, n - 1:].clone()
        if direct:
            # Preserve the short-prompt path including its mass estimate.""", """        key, value = cache.suffix[i]
        end = value[0].contiguous()
        if direct:
            # Only short answers need the entire prefix for the mass fit.
            k = torch.cat((cache.layers[i].keys[0], key[0]), dim=1)
            v = torch.cat((cache.layers[i].values[0], end), dim=1)""")
    code = swap(code, """            mass.append(logits[:, :, :n - 1].logsumexp(-1))
        else:
            # The unprojected attention output is already available from
            # o_proj. Do not repeat the full prefix attention computation.
            right = (q @ k[:, n - 1:].transpose(1, 2)).float() / 128**.5""", """            mass.append(logits[:, :, :n - 1].logsumexp(-1))
            del k, v, logits
        else:
            # Only the suffix competes with the fitted prefix equations.
            right = (q @ key[0].contiguous().transpose(1, 2)).float() / 128**.5""")
    code = swap(code, """        for t in range(min(96, count)):
            tokens.append(token)
            pos = token.new_tensor([n - 1 + t])""", """        steps = min(96, count)
        positions = torch.arange(n - 1, n - 1 + steps, device=ids.device, dtype=ids.dtype)
        for t in range(steps):
            tokens.append(token)
            pos = positions[t:t+1]""")
    return code


def _scores(code):
    # Only the baseline needs per-token risk. The candidate tests consume
    # precisely the original four statistics, including the held-out costs.
    code = swap(code, "def stretch_check(model, layers, tokens, goal, split):",
                "def stretch_check(model, layers, tokens, goal, split, need_risk=True):")
    code = swap(code, "    # Avoid treating the many easy high-margin steps like the informative",
                """    summary = torch.stack([avg, unseen, prefix.float(), wrong.float().mean()])
    if not need_risk:
        return summary.tolist(), None
    # Avoid treating the many easy high-margin steps like the informative""")
    code = swap(code, "    return torch.stack([avg, unseen, prefix.float(), wrong.float().mean()]).tolist(), risk",
                "    return summary.tolist(), risk")
    return swap(code, "stretch_check(model, add_delta(layers, block), tokens, goal, split)",
                "stretch_check(model, add_delta(layers, block), tokens, goal, split, need_risk=False)")


def apply_passage(raw):
    """Take asp_port source text and return a standalone, configured codec."""
    if "class _ProbeCache(DynamicCache):" not in raw:
        raise ValueError("Expected an accelerated asp_port source")
    code = fixed(_scores(_memory(apply_stretch(raw))), SETTINGS)
    # Nothing between the shared producer and the end of the short direct
    # packet selection may change. This includes the stable reductions and
    # all delayed-query code, plus every decoder and entropy routine.
    delayed = raw[raw.index("    def bridge_compress("):raw.index("def direct_probe(")]
    if delayed not in code:
        raise ValueError("Unexpected change to asp_port shared path or decoder")
    compile(code, "compress.py", "exec")
    return code


def _policy(code):
    cls = next(x for x in ast.parse(code).body
               if isinstance(x, ast.ClassDef) and x.name == "KVCompressor")
    return {s.targets[0].id: ast.literal_eval(s.value) for s in cls.body
            if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
            and s.targets[0].id.startswith(("direct_", "extended_", "sparse_", "stretch_"))}


def program():
    raw = (SOURCE / "compress.py").read_text()
    if sha256(raw.encode()).hexdigest() != PORT_SHA or sha256((SOURCE / "assets.pt").read_bytes()).hexdigest() != ASSET_SHA:
        raise ValueError("Unexpected asp_port source or assets")
    code = apply_passage(raw)
    if _policy(code) != _policy((SUB / "asp_stretch/compress.py").read_text()):
        raise ValueError("Unexpected change in the stretch probe settings")
    return code


if __name__ == "__main__":
    materialize("asp_passage", program(), SOURCE / "assets.pt")
