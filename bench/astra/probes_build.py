"""Generate asp_probes, an encoder-only delayed-query modification of asp_swift.

Ask independent contextual questions in one masked pass. Estimate the attention
error of omitting individual K rows and update the fixed-size PQ assignment.
"""

from hashlib import sha256

from build import SUB, materialize, swap


SOURCE = SUB / "asp_swift"
CODE = "67b0874942e895074dc2b6d30ba5d5b0462d89ad6d0349dcb030fff405406c73"
ASSET = "73b92cf184354be055280a8af7b0b9ebbc91e6e15999260a2e2f6ec4666f1e26"


METHODS = r'''
    probe_count = 16
    probe_style = "mixed"
    probe_share = 0.065
    probe_risk = 0.28
    probe_floor = 0.008
    probe_prior = 0.20
    probe_fill = 0.70
    probe_delta = 9.0
    probe_uniform = False

    def probe_inputs(self, ids, scores):
        # One cue per stratum. Prefer rare, high-replay facts over repeated
        # punctuation. Never use external questions, references, or metadata.
        tok = self.tok
        seq = ids.flatten().cpu()
        n = len(seq)
        count = self.probe_count
        if not 1 <= count <= 32 or self.probe_style not in ("mixed", "front", "back", "fact"):
            raise ValueError("invalid probes")
        if not self.probe_uniform:
            weight = scores / scores[:, :, 4:-4].mean(-1, True).clamp_min(1.e-9)
            popularity = weight.clamp(0, 30).mean((0, 1)).cpu()
            labels = self.tclass[seq.clamp_max(len(self.tclass) - 1)]
            rarity = seq.bincount()[seq].float().rsqrt()
            merit = (0.5 + popularity) * (1 + (labels > 0).float()) * (0.3 + rarity)
        tail = tok.apply_chat_template(
            [{"role": "user", "content": "BODY"}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False
        ).split("BODY")[1]
        encode_text = lambda s: tok.encode(s, add_special_tokens=False)
        tail = encode_text(tail)
        prompts = {
            "front": encode_text("\n\nWhich words immediately follow this quote? Give the next few words only.\n"),
            "back": encode_text("\n\nWhich four words immediately precede this quote? Give just those words.\n"),
            "fact": encode_text("\n\nWhat does the text say about the following? Give one specific fact.\n"),
        }
        seq = seq.tolist()
        tokens, select, offsets, owners = [], [], [], []
        for j in range(count):
            lo = 16 + j * (n-32) // count
            hi = 16 + (j+1) * (n-32) // count
            anchor = (lo+hi)//2 if self.probe_uniform else lo + int(merit[lo:hi].argmax())
            mode = ("front", "fact", "back", "fact")[j % 4] if self.probe_style == "mixed" else self.probe_style
            if mode == "front":
                quote = seq[anchor-10:anchor]
                known = seq[anchor:anchor+2]
            elif mode == "back":
                quote = seq[anchor+4:anchor+14]
                known = seq[anchor:anchor+2]
            else:
                quote = seq[anchor-3:anchor+4]
                known = []
            question = prompts[mode] + quote
            packed = question + tail + known
            end = len(tokens) + len(question)
            # Include both the question (lookup) and response (readout).
            select.extend([end-1, end+len(tail)-1,
                           end+len(tail)+len(known)-1 if known else end-3])
            tokens.extend(packed)
            offsets.extend(range(len(packed)))
            owners.extend([j] * len(packed))
        positions = ids.new_tensor([offsets]) + n
        owner = ids.new_tensor(owners)
        local = (owner[:, None] == owner[None, :]).tril_()
        # Each question sees the same prefix and only its own causal history.
        mask = torch.nn.functional.pad(local, (n, 0), value=True)[None, None]
        keep = ids.new_tensor(select)
        return ids.new_tensor([tokens]), positions, mask, keep, local[keep].repeat(4, 1)

    def key_damage(self, keys, value, coarse, q, output, causal):
        # If only K_i changes by dK, a'_i-a_i equals
        # a_i (1-a_i) expm1(q dK / sqrt(d)) / (1 + a_i expm1(...)).
        # The exact change in the head output is (a'_i-a_i)(v_i-o)/(1-a_i).
        # Cancel the (1-a_i) factor before evaluating the expression.
        n = value.size(1)
        v2 = value.float().square().sum(-1)
        peak = torch.zeros_like(v2)
        energy = torch.zeros_like(v2)
        weight = torch.zeros_like(v2[:, :1])
        scale = 128**-0.5
        for start in range(0, q.size(1), 96):
            sl = slice(start, start+96)
            query, y = q[:, sl], output[:, sl]
            logits = (query @ keys.transpose(1, 2)).float().mul_(scale)
            logits[:, :, n:].masked_fill_(~causal[sl][None], -torch.inf)
            a = logits.softmax(-1)[:, :, :n]
            delta = (query @ coarse.transpose(1, 2)).float().mul_(scale).sub_(logits[:, :, :n])
            del logits
            delta[:, :, :4] = delta[:, :, -4:] = 0
            delta.clamp_(-self.probe_delta, self.probe_delta)
            if self.probe_risk:
                # The logit error shared with every visible key has no
                # softmax effect. Project it out before pooling across probes.
                w = a[:, :, 4:-4].amax(-1, True).sqrt()
                centered = delta - (a*delta).sum(-1, True)
                energy.add_((centered.square_()*w).sum(1))
                weight.add_(w.sum(1))
                del centered
            if self.probe_share:
                c = delta.expm1_().mul_(a)
                change = c.abs() / (1+c).clamp_min(1.e-5)
                dist = (y @ value.transpose(1, 2)).float().mul_(-2.)
                dist.add_(y.float().square().sum(-1, True)).add_(v2[:, None])
                damage = change * dist.clamp_min_(0).sqrt_()
                peak = torch.maximum(peak, damage.amax(1))
                del c, change, dist, damage
            del a, delta
        # Normalize away layer-dependent V scales.
        norm = v2[:, 4:-4].mean(1, True).clamp_min(1.e-10).sqrt()
        return peak / norm, (energy / weight.clamp_min(1.e-8)).sqrt()

    def probe_ranking(self, kv, residual, ids, scores, rank, rows):
        n = ids.numel()
        x, positions, mask, keep, causal = self.probe_inputs(ids, scores)
        cache = DynamicCache.from_legacy_cache(kv)
        damage, risk = torch.empty_like(rank), torch.empty_like(rank)
        pos = torch.arange(n, device=ids.device)
        state = {}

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
            o = state.pop("o").reshape(-1, 32, 128).transpose(0, 1).reshape(8, -1, 128)
            k, v = kv[i]
            # Approximate a row decoded without any PQ symbols. The residual
            # was computed from the exact transmitted INT4 latent before fitting.
            mean = rotary(self.params["mean"][i, :8, None].float(), pos)
            coarse = (k[0].float() - residual[i][0][0].float()) * self.probe_fill + mean
            coarse *= self.params["adjust"][i, 0, 0, :, None, None]
            keys = cache.layers[i].keys[0]
            damage[i], risk[i] = self.key_damage(keys, v[0], coarse.bfloat16(), q, o, causal)

        with ExitStack() as stack:
            for block in self.model.model.layers:
                attn = block.self_attn
                stack.callback(attn.q_norm.register_forward_hook(queries).remove)
                stack.callback(attn.o_proj.register_forward_pre_hook(values).remove)
                stack.callback(attn.register_forward_hook(score, with_kwargs=True).remove)
            self.model.model(
                input_ids=x, position_ids=positions, past_key_values=cache,
                attention_mask={"full_attention": mask}, use_cache=True,
            )
        del cache, score
        if self.probe_risk:
            # Extend the measured query directions to non-quoted words.
            floor = risk[:, :, 4:-4].mean(-1, True).clamp_min(1.e-6)
            rank = rank * (risk / floor).clamp(0.35, 3.).pow(self.probe_risk)
        if self.probe_share:
            count = min(rows, max(1, int(rows*self.probe_share)))
            # A small protected set can rescue keys with very weak replay.
            # Leave unused slots in the ordinary PQ auction.
            prior = rank.clamp_min(0)
            prior = prior / prior.mean().clamp_min(1.e-10)
            priority = damage * prior.clamp(0.02, 100).pow(self.probe_prior)
            eligible = (rank > 0) & (damage >= self.probe_floor)
            chosen = priority.masked_fill_(~eligible, -1.).flatten().topk(count, sorted=False).indices
            selected = rank.flatten()[chosen]
            rank.view(-1)[chosen] = torch.where(
                eligible.flatten()[chosen], 2 * rank.amax(), selected
            )
        return rank

'''


def program():
    raw = (SOURCE / "compress.py").read_text()
    assert sha256(raw.encode()).hexdigest() == CODE
    assert sha256((SOURCE / "assets.pt").read_bytes()).hexdigest() == ASSET
    raw = swap(raw, '"""Parallel rANS and reuse of sparse rows.',
               '"""asp_probes. Counterfactual key errors on independent cloze completions.')
    raw = swap(raw, "    def allocate(", METHODS + "    def allocate(")
    raw = swap(raw, "        rank = share_budget(rank, groups, self.repeat_discount)",
               """        rank = share_budget(rank, groups, self.repeat_discount)
        if self.probe_count and (self.probe_risk or self.probe_share):
            rank = self.probe_ranking(kv, residual, ids, scores, rank, rows)""")
    compile(raw, "compress.py", "exec")
    return raw


if __name__ == "__main__":
    materialize("asp_probes", program(), SOURCE / "assets.pt")
