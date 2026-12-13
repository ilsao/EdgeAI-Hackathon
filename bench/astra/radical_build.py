"""Build the asp_dynamic conditional-residual decoder.

For one token, x is the centered, head-whitened concatenation of 36 layers
of K and V. U is the fixed 73728 x 256 shared sketch in the existing assets.
Suppose r=x-U quant(U'x) is white in the orthogonal complement of U and
the quantization noise within U has diagonal relative variance T. Then
Cov(r) = I + U (T-I) U'. If S denotes the PQ-coded rows, M the others,
the best linear completion on M is

  U_M [I + (T-I) U_S' U_S]^-1 (T-I) U_S' r_S.

Approximate only the 256 x 256 system by its diagonal. T=0 yields the
minimum-norm orthogonal completion. High-variance latent coordinates may
reverse sign and predict a shared quantization error. The resulting
direction can be used as-is, or regressed on the available KV before
serialization with one signed byte per stream and KV head.

Use the same preparation cache and screen/choices options as asp_dynamic.
Set rad_gain=0 and rad_norm=0 to recover the unmodified reconstruction.
"""
from hashlib import sha256

from build import SUB, materialize, swap


SOURCE = SUB / "asp_dynamic"
CODE = "405c4e319b1f4a63724cd4542eb277d2bceadbc90ee1254fb58695b13f9d9b8e"
ASSET = "f61f8d11032209da7e19fb156e1b2b039225e260ab5e01b12a13acc3149b2867"


OPTIONS = '''
    # Conditional completion of missing cross-layer residuals.
    rad_gain = 0.65
    rad_fit = True
    rad_k = 1.0
    rad_v = 1.0
    rad_noise = 0.25
    rad_cap = 12.
    rad_ridge = 0.10
    rad_from_k = 1.0
    rad_from_v = 1.0
    # Optional conditioning on estimated key radius and token mask density.
    rad_norm = 0.0
    rad_norm_v = 0.0
    rad_shrink = 0.18
'''


HELPERS = '''
def radical_state(obj, side, core, expanded, fitting):
    """Estimate missing residuals from sparse PQ rows with no neural forward.

    In Fisher coordinates r = r_perp + U e and Cov(r) = I + U (T-I) U'.
    For the observed rows S, P=U_S' r_S and H=U_S' U_S. Conditioning on
    those observations gives a missing component U_M [I+(T-I)H]^-1 (T-I) P.
    H is replaced by its diagonal to avoid a linear solve per token.
    """
    density = latent = None
    if obj.rad_norm:
        d = core.float().sum((0, 1))
        middle = d[4:-4]
        density = ((d - middle.mean()) / middle.std().clamp_min(2.)).clamp(-2., 2.)
    if obj.rad_gain and (not fitting or obj.rad_fit):
        p = obj.params
        n = core.size(-1)
        moment = torch.zeros(n, obj.dim, device=core.device)
        # Reconstruct only the observed rows in the same whitening convention
        # as encode(). A head occurs at most once at any given position.
        # Dense zero fill gives deterministic accumulation across heads.
        buf = torch.empty(16, n, 128, device=core.device, dtype=torch.bfloat16)
        for i, (h, t, kr, vr) in enumerate(expanded[2]):
            mean = p["mean"][i].float()
            buf.zero_()
            buf[h, t] = ((rotary(kr, t, True) - mean[h]) * obj.rad_from_k).bfloat16()
            buf[h + 8, t] = ((vr.float() - mean[h + 8]) * obj.rad_from_v).bfloat16()
            x = (buf @ p["basis"][i].bfloat16()).float() / p["rms"][i, :, None]
            flat = x.bfloat16().transpose(0, 1).reshape(n, -1)
            moment.add_(flat @ p["map"][i])
            del x, flat
        del buf
        # Leverage of the observed subset on each shared axis. Exclude the
        # full-precision detail locations and edges, which are not PQ rows.
        energy = p["map"].view(36, 2, 8, 128, -1).float().square().sum(3)
        energy = energy[:, 0] * obj.rad_from_k + energy[:, 1] * obj.rad_from_v
        H = (expanded[1].flatten(0, 1).T.bfloat16() @ energy.flatten(0, 1).bfloat16()).float()
        H.clamp_(0., 1.)
        # Group scale is in normalized latent units. The first PCA axes
        # can have enough quantization noise to change the completion sign.
        if obj.rad_noise:
            step = side[1].cuda().float().repeat_interleave(64, dim=1)
            T = (step * p["sigma"]).square().mul_(obj.rad_noise / 12.).clamp_(0., obj.rad_cap)
            D = T - 1.
        else:
            D = -1.
        latent = (moment * D / (1. + obj.rad_ridge + H * D).clamp_min(.05)).bfloat16()
    return latent, density


def radical_step(obj, i, latent):
    # Return the conditional mean in Fisher coordinates. The inverse map is
    # needed only at decode time. The encoder fits without a round trip.
    z = latent @ obj.params["map"][i].T
    return z.view(len(z), 16, 128).transpose(0, 1).float() * obj.params["rms"][i, :, None]


def radical_radius(obs, density):
    # Qwen normalizes the pre-RoPE key direction. The decoded radius and
    # its interaction with the coded mask are low-cost reliability cues.
    radius = obs.square().mean(2).clamp_min(1.e-10).log()
    std, mean = torch.std_mean(radius[:, 4:-4], 1, keepdim=True)
    z = ((radius - mean) / std.clamp_min(.10)).clamp(-2.5, 2.5)
    return z, z * density


def radical_fit(obj, i, state, obs, core, weights, error, encoded):
    """Regress the remaining Fisher error after the existing donor correction."""
    latent, density = state
    if latent is None and density is None:
        return encoded
    w = weights * (~core[i]).repeat(2, 1)
    cols = [encoded]
    if latent is not None:
        step = radical_step(obj, i, latent)
        numer = (w * (error * step).sum(2)).sum(1)
        denom = (w * step.square().sum(2)).sum(1)
        a = numer / ((1. + obj.rad_shrink) * denom).clamp_min(1.e-8)
        q = (a.nan_to_num().clamp(-3.9, 3.9) * 32.).round().to(torch.int8)
        cols.append(q[:, None])
        if density is not None:
            step[:8].mul_(obj.rad_k)
            step[8:].mul_(obj.rad_v)
            error = error - (q.float() * (obj.rad_gain / 32.))[:, None, None] * step
    if density is not None:
        # Solve the two-variable ridge problem analytically per KV head.
        p = obj.params
        u = (obs - p["mean"][i, :, None]) @ p["basis"][i].float()
        f, g = radical_radius(obs, density)
        a, b = w * u.square().sum(-1), w * (error * u).sum(-1)
        xx = (a * f.square()).sum(1) * (1. + obj.rad_shrink)
        yy = (a * g.square()).sum(1) * (1. + obj.rad_shrink)
        xy = (a * f * g).sum(1)
        xf, yf = (b * f).sum(1), (b * g).sum(1)
        det = (xx * yy - xy.square()).clamp_min(1.e-15)
        theta = torch.stack([xf * yy - yf * xy, yf * xx - xf * xy], 1) / det[:, None]
        cols.append((theta.nan_to_num().clamp(-.24, .24) * 512.).round().to(torch.int8))
    return torch.cat(cols, 1)


def radical_restore(obj, i, state, obs, coeff):
    latent, density = state
    offset = 3
    change = 0.
    if latent is not None:
        d = radical_step(obj, i, latent) @ obj.params["inverse"][i].float()
        d[:8].mul_(obj.rad_gain * obj.rad_k)
        d[8:].mul_(obj.rad_gain * obj.rad_v)
        if obj.rad_fit:
            d.mul_((coeff[:, offset].float() / 32.)[:, None, None])
            offset += 1
        change = d
    if density is not None:
        f, g = radical_radius(obs, density)
        a, b = (coeff[:, offset:offset + 2].float() / 512.).unbind(1)
        s = (a[:, None] * f + b[:, None] * g).clamp(-.25, .25)
        s[8:].mul_(obj.rad_norm_v)
        u = obs - obj.params["mean"][i, :, None]
        change = change + u * (s * obj.rad_norm)[:, :, None]
    return change


'''

def program():
    raw = (SOURCE / "compress.py").read_text()
    if sha256(raw.encode()).hexdigest() != CODE or sha256((SOURCE / "assets.pt").read_bytes()).hexdigest() != ASSET:
        raise ValueError("Expected frozen asp_dynamic sources")
    raw = swap(raw, '"""Parallel rANS and reuse of sparse rows.',
               '"""Conditional completion using quantized shared coordinates and PQ observations.')
    # The matched operating point used by the RACE development rate sweep.
    for old, new in (("residual_budget = 294", "residual_budget = 292"),
                     ("overhead = 500000", "overhead = 420000"),
                     ("field_gain = 1.", "field_gain = 0."),
                     ("knee = 0.33", "knee = 0.6"),
                     ("dynamic_gain=1.", "dynamic_gain=1.25"),
                     ("spread = 0.55", "spread = 1.1"),
                     ("tail = 0.22", "tail = 0.55")):
        raw = swap(raw, "    " + old + "\n", "    " + new + "\n")
    raw = swap(raw, "    postfit = False", OPTIONS + "    postfit = False")
    raw = swap(raw, "            kv=kv, score=scores\n",
               "            kv=kv, score=scores, expanded=expanded, final_side=payload[0][0][1]\n")
    # Decode the PQ rows only once. The existing unpacker treats an explicit
    # expanded buffer as an encoder fit. Keep the complete decoder filters.
    raw = swap(raw, """        layers = self.recover(payload)
        if self.repeat_mix:
            transfer_rows(
                self, layers, payload[0][0][1], coded_mask(payload),
                scale=coeff
            )""", """        expanded = self.expand_rows(payload[0]) if self.rad_gain else None
        layers = self.shifted(self.unpack(payload[0], expanded, decoding=True), payload[1])
        if self.repeat_mix or self.rad_gain or self.rad_norm:
            transfer_rows(
                self, layers, payload[0][0][1], coded_mask(payload),
                scale=coeff, expanded=expanded
            )
        del expanded""")
    raw = swap(raw, """    def unpack(self, payload, expanded=None):
        fitting = expanded is not None""", """    def unpack(self, payload, expanded=None, decoding=False):
        fitting = expanded is not None and not decoding""")
    raw = swap(raw, "def transfer_rows(obj, layers, side, core, *, kv=None, score=None, scale=None):",
               HELPERS + "def transfer_rows(obj, layers, side, core, *, kv=None, score=None, scale=None, expanded=None, final_side=None):")
    raw = swap(raw, """    similarity band. The 36 x 16 x 3 int8 slopes are the only per-document
    side information. No labels, donor lists or original token IDs are sent.""", """    similarity band. Optional fitted conditional coefficients follow the
    three donor slopes. No labels, donor lists or original token IDs are sent.""")
    raw = swap(raw, "    index, similarity = nearby_contexts(obj, side, core)",
               """    # The initial estimate used by donor fitting can differ from the final
    # Lloyd-refined scales. Use the decoder's final scales for both closures.
    state = radical_state(obj, side if final_side is None else final_side, core, expanded, kv is not None)
    index, similarity = nearby_contexts(obj, side, core)""")
    raw = swap(raw, "            w = w.sqrt().clamp(0.25, 4.0).repeat(2, 1) * valid",
               """            weight = w.sqrt().clamp(0.25, 4.0).repeat(2, 1)
            w = weight * valid""")
    raw = swap(raw, """            coefficients.append(encoded)
        else:
            strength = (scale[i].float() / 100).gather(1, band) * obj.repeat_mix
            adjusted = obs + strength[:, :, None] * delta
            key = rotary(adjusted[:8], pos).bfloat16()
            value = adjusted[8:].bfloat16()
            change = valid & (strength != 0)""",
               """            if state[0] is not None or state[1] is not None:
                strength = (encoded.float() / 100).gather(1, band) * obj.repeat_mix
                error = error - strength[:, :, None] * step
                encoded = radical_fit(obj, i, state, obs, core, weight, error, encoded)
            coefficients.append(encoded)
        else:
            strength = (scale[i, :, :3].float() / 100).gather(1, band) * obj.repeat_mix
            adjusted = obs + strength[:, :, None] * delta
            change = valid & (strength != 0)
            if state[0] is not None or state[1] is not None:
                d = radical_restore(obj, i, state, obs, scale[i])
                change = change | ((~core[i]).repeat(2, 1) & d.ne(0).any(-1))
                adjusted.add_(d)
            key = rotary(adjusted[:8], pos).bfloat16()
            value = adjusted[8:].bfloat16()""")
    return raw


if __name__ == "__main__":
    materialize("asp_radical", program(), SOURCE / "assets.pt")
