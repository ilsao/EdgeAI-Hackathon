"""Protect retrieval ordering by exchanging PQ rows and revising key symbols.

The decoder, fixed assets, logical payload and number of selected rows are
unchanged. apply_margin(raw) accepts asp_bridge and its asp_dynamic variant.
"""

from hashlib import sha256

from build import materialize, SUB, swap
from probes_build import METHODS as PROBES


SOURCE = SUB / "asp_bridge"
CODE = "fa9c29ed8618bb5fca71f72438b14ee2203aae5efe3a11bcafb9c04d404e326b"
ASSET = "73b92cf184354be055280a8af7b0b9ebbc91e6e15999260a2e2f6ec4666f1e26"


PACKED = '''
    probe_count = 12
    probe_style = "mixed"
    probe_uniform = False

''' + PROBES[PROBES.index("    def probe_inputs"):PROBES.index("    def key_damage")]


METHODS = '''
    margin_source = "cone"
    margin_share = 0.04
    margin_code = 1.0
    margin_groups = 1
    margin_slack = 0.18
    margin_radius = 3.0
    margin_shift = 16
    margin_ratio = 0.65
    margin_cap = 2.5
    margin_floor = 0.045
    margin_prior = 0.2
    margin_recent = 32

    def margin_probes(self, kv, ids, scores):
        # Optional independent cloze prompts in one block-masked forward.
        # Neither the default "cone" nor "tail" needs a model forward.
        x, pos, mask, keep, _ = self.probe_inputs(ids, scores)
        cache = DynamicCache.from_legacy_cache(kv)
        samples, state = [None]*len(kv), {}

        def capture(mod, args, output):
            state["q"] = output[0, keep]

        def emit(mod, args, kw, output):
            q = state.pop("q").transpose(0, 1)
            co, si = kw["position_embeddings"]
            a, b = q.chunk(2, -1)
            q = q * co[:, keep] + torch.cat((-b, a), -1) * si[:, keep]
            samples[mod.layer_idx] = q.reshape(8, -1, 128)

        with ExitStack() as stack:
            for block in self.model.model.layers:
                attn = block.self_attn
                stack.callback(attn.q_norm.register_forward_hook(capture).remove)
                stack.callback(attn.register_forward_hook(emit, with_kwargs=True).remove)
            self.model.model(input_ids=x, position_ids=pos, past_key_values=cache,
                             attention_mask={"full_attention": mask}, use_cache=True)
        return samples

    def margin_tail(self, q, key, prior, active):
        # First transpose the observed query directions onto future positions.
        # Within each GQA subhead, extrapolate to directions that would make
        # the most promising omitted key in each document stratum retrievable.
        n, width = key.size(1), q.size(2)
        pos = torch.arange(width, device=q.device)
        x = q[0].float().reshape(8, 4, width, 128)
        x = rotary(rotary(x, pos+n-width, True), pos+n+self.margin_shift)
        if self.margin_source == "tail":
            return x.flatten(1, 2).bfloat16()
        if self.margin_source not in ("cone", "blend"):
            raise ValueError("invalid margin_source")
        buckets = width if self.margin_source == "cone" else max(1, width//2)
        importance = prior.masked_fill(active, -1)
        pad = (-n) % buckets
        blocks = torch.nn.functional.pad(importance, (0, pad), value=-2).view(8, buckets, -1)
        idx = blocks.argmax(-1) + torch.arange(buckets, device=x.device)*blocks.size(-1)
        ref = key.gather(1, idx[:, :, None].expand(-1, -1, 128)).float()
        center = x.mean(2, True)
        z = x - center
        # C = Z'Z / width. Under a Mahalanobis radius r, the maximizer
        # of q.k is q_mean + r C k / sqrt(k'Ck). Avoid forming C explicitly.
        inner = z @ ref[:, None].transpose(-1, -2)
        alpha = torch.nn.functional.normalize(inner, dim=2)
        delta = alpha.transpose(-1, -2) @ z
        stressed = center + delta * (self.margin_radius / width**0.5)
        magnitude = x.square().sum(-1, True).mean(2, True).sqrt()
        stressed = torch.nn.functional.normalize(stressed, dim=-1) * magnitude
        if self.margin_source == "blend":
            stressed = torch.cat([x[:, :, ::2], stressed], 2)
        return stressed.flatten(1, 2).bfloat16()

    def margin_conflicts(self, q, key, value, decoded):
        # Compare the original winner with the *decoded* strongest rival.
        # Penalize a partial loss of their original logit gap, with a cap
        # to avoid spending budget on already well separated evidence.
        n = key.size(1)
        scale = 128**-0.5
        end = n - max(4, self.margin_recent)
        teacher = (q @ key.transpose(1, 2)).float().mul_(scale)
        denom = teacher.logsumexp(-1)
        teacher[:, :, :4] = teacher[:, :, end:] = -torch.inf
        peak, pos = teacher.max(-1)
        student = (q @ decoded.transpose(1, 2)).float().mul_(scale)
        student[:, :, :4] = student[:, :, end:] = -torch.inf
        hit = student.gather(2, pos[:, :, None]).squeeze(-1)
        student.scatter_(2, pos[:, :, None], -torch.inf)
        rival, neg = student.max(-1)
        old = teacher.gather(2, neg[:, :, None]).squeeze(-1)
        del teacher, student
        gap = (peak-old).clamp_min(0)
        target = (self.margin_ratio * gap).clamp_max(self.margin_cap)
        debt = (target-hit+rival).clamp(0, self.margin_cap)
        # Ignore heads whose body barely participates and rivals supplying
        # almost the same value. Downweight near-ties in the original cache.
        norm = value[:, 4:-4].float().square().sum(-1).mean(-1, True).clamp_min(1.e-8).sqrt()
        h = torch.arange(8, device=q.device)[:, None]
        contrast = (value[h,pos].float()-value[h,neg].float()).norm(dim=-1) / norm
        benefit = debt * ((peak-denom)*0.5).exp() * contrast.clamp_max(3)
        benefit *= (gap / 0.5).clamp_max(1.)
        # Allocate the correction to whichever side actually moved. Do not
        # lower a distractor already far below its original logit.
        up, down = (peak-hit).clamp_min(0), (rival-old).clamp_min(0)
        fraction = (up + 0.02) / (up + down + 0.04)
        share = torch.stack([fraction, 1-fraction], 2)
        score = benefit[:, :, None] * share
        index = torch.stack([pos, neg], 2)
        shift = None
        if self.margin_code:
            # The least-norm signed key shift with q.dk/sqrt(128) equal
            # to the requested repair. Conflicting probes vote by benefit.
            direction = q.float()
            direction *= 128**0.5 / direction.square().sum(-1, True).clamp_min(1.e-6)
            amount = debt[:, :, None] * share * score
            amount[:, :, 1].neg_()
            shift = (amount[:, :, :, None] * direction[:, :, None]).flatten(1, 2)
        return index.flatten(1), score.flatten(1), shift

    def margin_plan(self, kv, queries, ids, scores, payload, rank, rows):
        n = ids.numel()
        probes = None
        if self.margin_source == "probe":
            probes = self.margin_probes(kv, ids, scores)
        expanded = self.expand_rows(payload)
        active = expanded[1]
        # Use the actual provisional PQ codes, gains and calibrated shared
        # rows. Refinement of the latent and nonlocal transfer follow later.
        layers = self.unpack(payload, expanded)
        priority = torch.zeros_like(rank)
        indices, shifts, weights = [], [], []
        for i, ((key, value), (estimate, _, _)) in enumerate(zip(kv, layers)):
            q = probes[i] if probes is not None else self.margin_tail(
                queries[i], key[0], rank[i], active[i])
            index, benefit, shift = self.margin_conflicts(q, key[0], value[0], estimate[0])
            priority[i].scatter_reduce_(1, index, benefit, reduce="amax")
            if self.margin_code:
                head = (i*8 + torch.arange(8, device=ids.device))[:, None]
                indices.append((head*n + index).flatten())
                weights.append(benefit.flatten())
                shifts.append(shift.reshape(-1, 128))
        del layers, expanded
        if self.margin_share:
            # Rescue at most this many rows. Previously protected boundaries
            # and full-precision detail slots stay ineligible.
            budget = min(rows, max(1, int(rows * self.margin_share)))
            eligible = (rank > 0) & (priority >= self.margin_floor)
            prior = rank.clamp_min(0)
            prior = prior / prior.mean().clamp_min(1.e-10)
            chance = priority * prior.clamp(0.02, 100).pow(self.margin_prior)
            chosen = chance.masked_fill(~eligible, -1.).flatten().topk(budget, sorted=False).indices
            rank = rank.clone()
            rank.view(-1)[chosen] = torch.where(eligible.flatten()[chosen],
                                                rank.amax()*2, rank.flatten()[chosen])
        repair = (torch.cat(indices), torch.cat(weights), torch.cat(shifts)) if shifts else None
        return rank, repair

    def margin_delta(self, repair, idx, n):
        # The final support may have changed. Combine votes only for rows
        # still represented, without allocating a dense 36x8xSx128 array.
        keys, votes, vectors = repair
        link = torch.searchsorted(idx, keys).clamp_max_(len(idx)-1)
        keep = idx[link] == keys
        out = vectors.new_zeros(len(idx), 128)
        out.index_add_(0, link, vectors * keep[:, None])
        weight = votes.new_zeros(len(idx)).scatter_add_(0, link, votes * keep)
        out /= weight.clamp_min(max(1.e-6, self.margin_floor))[:, None]
        return rotary(out, idx % n, True) * self.margin_code

    def margin_symbols(self, q, book, bias, direction):
        # Solve the signed-margin surrogate over existing centroids. Only
        # change a subcode if its extra distortion stays inside a trust region.
        # Independent groups make the best few admissible changes exact for
        # the separable shifted squared-error objective at fixed gain.
        ordinary = 2 * (q @ book.transpose(-1, -2)) - bias
        best, first = ordinary.max(-1)
        target = 2 * ((q+direction) @ book.transpose(-1, -2)) - bias
        new, second = target.max(-1)
        base = target.gather(-1, first[..., None]).squeeze(-1)
        cost = best - ordinary.gather(-1, second[..., None]).squeeze(-1)
        mse = (q.square().sum(-1)-best).clamp_min(1.e-7)
        profit = (new-base).masked_fill(cost > self.margin_slack*mse, 0.)
        del ordinary, target
        k = min(q.size(1), max(1, self.margin_groups))
        top, group = profit.topk(k, dim=1, sorted=False)
        change = torch.zeros_like(first, dtype=torch.bool).scatter_(1, group, top > 0.)
        return torch.where(change, second, first).transpose(1, 2)

'''


def apply_margin(raw):
    methods = METHODS if "    def probe_inputs(" in raw else PACKED + METHODS
    raw = swap(raw, "scores.clone(), 0, 0, tight, ids, groups\n",
               "scores.clone(), 0, 0, tight, ids, groups, queries\n")
    raw = swap(raw, "    def allocate(self, kv, scores, side, residual, stats, budget, weight, tight, ids, groups):",
               methods + "    def allocate(self, kv, scores, side, residual, stats, budget, weight, tight, ids, groups, queries=None):")
    raw = swap(raw, """        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)""",
               """        provisional = bool(self.margin_code or self.margin_share)
        repair = None
        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows, repair)""")
    raw = swap(raw, """            if buf.tell() + offset_cost <= limit:
                return payload""",
               """            if buf.tell() + offset_cost <= limit:
                if provisional:
                    rank, repair = self.margin_plan(kv, queries, ids, scores, payload, rank, rows)
                    provisional = False
                    continue
                return payload""")
    raw = swap(raw, "    def pack(self, kv, scores, rows):",
               "    def pack(self, kv, scores, rows, repair=None):")
    raw = swap(raw, "        picked = torch.cat(gathered)",
               """        picked = torch.cat(gathered)
        delta = self.margin_delta(repair, idx, n) if repair is not None else None""")
    raw = swap(raw, """            for row, chunk in zip(heads.split(128), blocks.split(128)):
                layer = row // 8""",
               """            for start, (row, chunk) in enumerate(zip(heads.split(128), blocks.split(128))):
                layer = row // 8""")
    raw = swap(raw, """                sym = (2 * (q @ book.transpose(-1, -2)) - bias).argmax(-1).transpose(1, 2)""",
               """                if j == 0 and delta is not None:
                    ix = padpos[start*128:(start+1)*128]
                    step = delta[ix] @ p["basis"][layer, slot].float()
                    step = (step @ p["rotate"][layer, slot].float()) / p["scale"][layer, slot, None]
                    direction = step.view(b, -1, width, groups).permute(0, 3, 1, 2)
                    sym = self.margin_symbols(q, book, bias, direction)
                else:
                    sym = (2 * (q @ book.transpose(-1, -2)) - bias).argmax(-1).transpose(1, 2)""")
    compile(raw, "compress.py", "exec")
    return raw


def program():
    raw = (SOURCE / "compress.py").read_text()
    assert sha256(raw.encode()).hexdigest() == CODE
    assert sha256((SOURCE / "assets.pt").read_bytes()).hexdigest() == ASSET
    return apply_margin(swap(raw, '"""Parallel rANS and reuse of sparse rows.',
                              '"""asp_margin. Protect the ordering of competing retrieval keys.'))


if __name__ == "__main__":
    materialize("asp_margin", program(), SOURCE / "assets.pt")
