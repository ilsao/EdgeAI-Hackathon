"""Fit small K/V gain corrections from independent synthetic continuation probes.

apply_response(raw) accepts the logical packet interface of asp_swift.
The generated codec stores per-head slopes and no probes or model data.
"""

from hashlib import sha256

from build import materialize, swap
from probes_build import ASSET, CODE, METHODS, SOURCE


INPUTS = '''
    probe_count = 16
    probe_style = "mixed"
    probe_uniform = False

''' + METHODS[METHODS.index("    def probe_inputs"):METHODS.index("    def key_damage")]


FIT = '''
    response_gain = 0.8
    response_basis = "mean"
    response_split = True
    response_kl = 0.07
    response_output = 1.0
    response_ridge = 0.16
    response_prior = 0.010
    response_cv = 0.75
    response_key = 1.0
    response_value = 1.0
    response_key_cap = 0.11
    response_value_cap = 0.22

    def response_queries(self, kv, ids, scores):
        # Keep only the selected queries, head outputs and the sufficient
        # statistics of the visible part of each synthetic continuation.
        n = ids.numel()
        x, positions, mask, keep, causal = self.probe_inputs(ids, scores)
        cache = DynamicCache.from_legacy_cache(kv)
        state = {}
        samples = [None] * len(kv)

        def queries(mod, args, output):
            state["q"] = output[0, keep]

        def values(mod, args):
            state["o"] = args[0][0, keep]

        def score(mod, args, kw, output):
            i = mod.layer_idx
            q = state.pop("q").transpose(0, 1)
            co, si = kw["position_embeddings"]
            a, b = q.chunk(2, -1)
            q = q * co[:, keep] + torch.cat((-b, a), -1) * si[:, keep]
            q = q.reshape(8, -1, 128)
            target = state.pop("o").reshape(-1, 32, 128).transpose(0, 1).reshape(8, -1, 128)
            layer = cache.layers[i]
            logits = (q @ layer.keys[0, :, n:].transpose(1, 2)).float().mul_(128**-0.5)
            logits.masked_fill_(~causal[None], -torch.inf)
            z = logits.logsumexp(-1, True)
            end = logits.softmax(-1).bfloat16() @ layer.values[0, :, n:]
            samples[i] = (q, target, z, end)

        with ExitStack() as stack:
            for block in self.model.model.layers:
                attn = block.self_attn
                stack.callback(attn.q_norm.register_forward_hook(queries).remove)
                stack.callback(attn.o_proj.register_forward_pre_hook(values).remove)
                stack.callback(attn.register_forward_hook(score, with_kwargs=True).remove)
            self.model.model(input_ids=x, position_ids=positions, past_key_values=cache,
                             attention_mask={"full_attention": mask}, use_cache=True)
        del cache, score
        return samples

    def response_features(self, layers, side, mode):
        # The same basis is used to form the Jacobian and to apply slopes.
        # Keep the first and last four boundary rows outside the fit.
        n = layers[0][0].size(2)
        pos = torch.arange(n, device=layers[0][0].device)
        latent = predicted(self, side) if mode == "latent" else None
        for i, (k, v, _) in enumerate(layers):
            if mode == "raw":
                yield [(k[0], v[0])]
                continue
            mu = self.params["mean"][i, :, None].float()
            mk = rotary(mu[:8], pos).bfloat16()
            mv = mu[8:].bfloat16().expand(-1, n, -1)
            if mode == "mean":
                yield [(k[0]-mk, v[0]-mv), (mk, mv)]
            elif mode == "latent":
                a, b = next(latent)
                a, b = (a * (self.fill * 0.1)).bfloat16(), (b * self.vfill).bfloat16()
                yield [(k[0]-mk-a, v[0]-mv-b), (mk, mv), (a, b)]
            else:
                raise ValueError("unknown response basis")

    def response_equations(self, query, target, suffix_z, suffix_y, true_k, k, v, basis, groups, scale):
        # Hold q and the suffix keys/values fixed. p is the teacher and a
        # the reconstructed attention. The final column is all suffix mass.
        temp = 128**-0.5
        def attention(key):
            logits = (query @ key.transpose(1, 2)).float().mul_(temp)
            return torch.cat((logits, suffix_z), 2).softmax(-1)

        base = attention(k)
        a = base[:, :, :-1]
        out = (a.bfloat16() @ v).float() + base[:, :, -1:] * suffix_y.float()
        p = attention(true_k)[:, :, :-1] if self.response_kl else None
        # u is the derivative of the logits with respect to a key gain.
        # For features X,Y the output Jacobians are
        #   Jk = sum(a*u*(v-out))   Jv = sum(a*Y).
        u = [(query @ key.transpose(1, 2)).float().mul_(temp) for key, _ in basis]
        dk, dv, moments, second, delta = [], [], [], [], []
        for group in groups:
            w = a * group
            g = (p-a) * group if self.response_kl else None
            for direction, (_, value) in zip(u, basis):
                wu = w * direction
                avg = wu.sum(2, True)
                dk.append((wu.bfloat16() @ v).float() - avg * out)
                dv.append((w.bfloat16() @ value).float())
                if self.response_kl:
                    moments.append(avg.squeeze(-1))
                    delta.append((g * direction).sum(2))
                    second.append(torch.stack([(wu * other).sum(2) for other in u], -1))
            del w, g, wu
        jac = torch.stack(dk + dv, 2)
        target_error = target.float() - out
        h = (jac @ jac.transpose(-1, -2)) * (self.response_output / scale[:, None, None, None])
        b = (jac @ target_error.unsqueeze(-1)).squeeze(-1) * (self.response_output / scale[:, None, None])
        if self.response_kl:
            # Exact gradient and local Hessian of KL(p||a) at zero gain.
            # Disjoint PQ and non-PQ masks give block-diagonal raw moments.
            count, f = len(dk), len(u)
            first = torch.stack(moments, -1)
            fisher = -first.unsqueeze(-1) * first.unsqueeze(-2)
            for j in range(0, count, f):
                fisher[:, :, j:j+f, j:j+f] += torch.stack(second[j:j+f], -2)
            h[:, :, :count, :count] += self.response_kl * fisher
            b[:, :, :count] += self.response_kl * torch.stack(delta, -1)
        return h, b

    def response_solve(self, gram, rhs):
        # 288 small damped Gauss-Newton systems. Estimate how far to move
        # along each solution using entire held-out prompts across GQA heads.
        m, width = rhs.shape[1:]
        i = torch.arange(m, device=rhs.device)
        hold = (((i % (m//4)) // 3) % 5 == 3) if self.response_cv and self.probe_count >= 5 else None
        h, b = gram.mean(1), rhs.mean(1)
        if hold is not None:
            h, b = gram[:, ~hold].mean(1), rhs[:, ~hold].mean(1)
        diag = h.diagonal(dim1=-2, dim2=-1)
        ridge = self.response_prior + self.response_ridge * diag.clamp_min(0)
        system = (h + h.transpose(1, 2)) * 0.5 + torch.diag_embed(ridge)
        x, info = torch.linalg.solve_ex(system, b.unsqueeze(-1))
        x = torch.where(info[:, None] == 0, x.squeeze(-1), 0.).nan_to_num()
        dk, dv = x.chunk(2, 1)
        dk = dk.clamp(-self.response_key_cap, self.response_key_cap) * self.response_key
        dv = dv.clamp(-self.response_value_cap, self.response_value_cap) * self.response_value
        x = torch.cat([dk, dv], 1)
        if hold is not None:
            check = gram[:, hold].mean(1) @ x[:, :, None]
            denom = (x * check.squeeze(-1)).sum(1, True).clamp_min(1.e-9)
            slope = (x * rhs[:, hold].mean(1)).sum(1, True) / denom
            x *= (1-self.response_cv) + self.response_cv * slope.clamp(0, 1)
        groups = 2 if self.response_split else 1
        x = (x * self.response_gain).view(36, 8, 2, groups, -1)
        return x.half().contiguous().cpu()

    def fit_response(self, kv, ids, scores, payload, coeff):
        samples = self.response_queries(kv, ids, scores)
        # Recreate exactly the decoder's final latent, nonlocal fit, and
        # optional postprocessors, rather than the earlier fitting cache.
        layers = self.decompress((payload, coeff))
        selected = coded_mask(payload)
        features = self.response_features(layers, payload[0][0][1], self.response_basis)
        grams, rhs = [], []
        for i, basis in enumerate(features):
            k, v = layers[i][0][0], layers[i][1][0]
            active = selected[i, :, None]
            if self.response_split:
                groups = [~active, active.clone()]
            else:
                groups = [torch.ones_like(active)]
            for g in groups:
                g[:, :, :4] = g[:, :, -4:] = False
            scale = v[:, 4:-4].float().square().sum(-1).mean(1).clamp_min(1.e-7)
            hh, bb = [], []
            q, target, z, end = samples[i]
            for start in range(0, q.size(1), 64):
                sl = slice(start, start+64)
                h, b = self.response_equations(q[:, sl], target[:, sl], z[:, sl], end[:, sl],
                                               kv[i][0][0], k, v, basis, groups, scale)
                hh.append(h)
                bb.append(b)
            grams.append(torch.cat(hh, 1))
            rhs.append(torch.cat(bb, 1))
        slopes = self.response_solve(torch.cat(grams), torch.cat(rhs))
        return self.response_basis, slopes

    def apply_response_gains(self, layers, payload, response):
        mode, slopes = response
        selected = coded_mask(payload)
        slopes = slopes.cuda().float()
        features = self.response_features(layers, payload[0][0][1], mode)
        for i, basis in enumerate(features):
            for j, x in enumerate(layers[i][:2]):
                y = x[0, :, 4:-4]
                adjusted = y.float()
                for b, pair in enumerate(basis):
                    weight = slopes[i, :, j, :, b]
                    if weight.size(1) == 2:
                        weight = torch.where(selected[i, :, 4:-4], weight[:, 1:], weight[:, :1])
                    adjusted.addcmul_(pair[j][:, 4:-4].float(), weight[:, :, None])
                y.copy_(adjusted.bfloat16())
        return layers

'''


def apply_response(raw):
    """Add encoder-only probes and packet-defined decoder slopes to a swift variant."""
    methods = FIT if "    def probe_inputs(" in raw else INPUTS + FIT
    insert = """        if self.response_gain and self.probe_count:
            del layers, expanded
            response = self.fit_response(kv, ids, scores, payload, coeff)
            coeff = ("response", coeff, response)
"""
    extra = "        return payload, coeff, innovations\n" in raw
    if extra:
        # asp_innov adds a conditional latent and performs its own first
        # reconstruction. Refit against its final cache after this update.
        methods = swap(methods, "def fit_response(self, kv, ids, scores, payload, coeff):",
                       "def fit_response(self, kv, ids, scores, payload, coeff, innovations):")
        methods = swap(methods, "self.decompress((payload, coeff))",
                       "self.decompress((payload, coeff, innovations))")
        insert = swap(insert, "            del layers, expanded",
                      """            del expanded
            if self.innov_k or self.innov_v:
                del actual
            else:
                del layers""")
        insert = swap(insert, "scores, payload, coeff)", "scores, payload, coeff, innovations)")
    result = "        return payload, coeff, innovations\n" if extra else "        return payload, coeff\n"
    parse = "        wire, coeff, innovation = packet\n" if extra else "        wire, coeff = packet\n"
    raw = swap(raw, result, insert + result)
    raw = swap(raw, parse, parse + """        response = None
        if isinstance(coeff, tuple) and isinstance(coeff[0], str) and coeff[0] == "response":
            _, coeff, response = coeff
""")
    marker = "\n    @torch.inference_mode()\n    def repack(self, packet):"
    begin = raw.index("    def decompress(self, packet):")
    end = raw.index(marker, begin)
    section = raw[begin:end].rstrip()
    before, tail = section.rsplit("\n        return ", 1)
    if "\n" in tail:
        raise ValueError("expected single-line final return in decompress")
    section = before + "\n        layers = " + tail if tail != "layers" else before
    section += """
        if response is not None:
            return self.apply_response_gains(layers, payload, response)
        return layers
"""
    raw = raw[:begin] + section + methods + raw[end:]
    compile(raw, "compress.py", "exec")
    return raw


def program():
    raw = (SOURCE / "compress.py").read_text()
    assert sha256(raw.encode()).hexdigest() == CODE
    assert sha256((SOURCE / "assets.pt").read_bytes()).hexdigest() == ASSET
    return apply_response(swap(raw, '"""Parallel rANS and reuse of sparse rows.',
                               '"""asp_response. Fit K/V slopes against synthetic attention.'))


if __name__ == "__main__":
    materialize("asp_response", program(), SOURCE / "assets.pt")
