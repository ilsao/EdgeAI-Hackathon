"""v13_exact for an unknown future question and joint sparse fitting for complete prompts.

Derived from dxnn1u v13_r180 and the lossless v13_exact transport.
Standalone Qwen3-8B KV compressor. The decoder needs only assets.pt
and the packaged KV, without model access or a calibration corpus.
"""
import io
import zlib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache


def rotation_table(positions):
    freq = positions.float()[:, None] * 1000000 ** (
        -torch.arange(0, 128, 2, device=positions.device) / 128
    )
    return freq.cos(), freq.sin()


def rotary(x, positions, inverse=False):
    co, si = positions if isinstance(positions, tuple) else rotation_table(positions)
    if inverse:
        si = -si
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * co - b * si, b * co + a * si), -1)


class _ProbeCache(DynamicCache):
    """Borrow an immutable prefix for compression-only Qwen3 forwards.

    DynamicCache.from_legacy_cache concatenates each tensor with an empty
    tensor before concatenating the replay. Initialize the same DynamicLayer
    metadata with zero-length views instead. No writes go to prefix tensors.
    """

    def __init__(self, pairs, *, drop_last=False, single=False):
        super().__init__(ddp_cache_data=(
            (p[0][:, :, :0], p[1][:, :, :0]) for p in pairs
        ))
        for layer, pair in zip(self.layers, pairs, strict=True):
            k, v = pair[:2]
            layer.keys = k[:, :, :-1] if drop_last else k
            layer.values = v[:, :, :-1] if drop_last else v
        self.single = single

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if not self.single:
            # Autoregressive probes require every previous update. The native
            # implementation rebinds keys/values to newly concatenated tensors.
            return super().update(key_states, value_states, layer_idx, cache_kwargs)
        # An independent teacher-forced pass never reads its appended cache
        # again. Keep just the current suffix for the replay scoring hook.
        layer = self.layers[layer_idx]
        self.tail = key_states
        return (torch.cat([layer.keys, key_states], dim=-2),
                torch.cat([layer.values, value_states], dim=-2))


class _CompleteCodec:
    query_window = 32
    # Non-default widths may change BF16 GEMM dispatch.
    block = 128
    dim = 256
    fill = 7
    vfill = 1.0
    gain = (1.0, 1.0)

    def __init__(self, model, tokenizer):
        self.model, self.tok = model, tokenizer
        asset = torch.load(
            Path(__file__).with_name("assets.pt"), map_location="cpu", weights_only=True
        )
        self.dynamic = asset.pop("dynamic").float().cuda()
        center = asset.pop("center")
        freq = asset.pop("freq")
        predictor = asset.pop("predictor")
        self.params = {k: tensor.cuda() for k, tensor in asset.items()}
        self.params.update(center=center, predictor=predictor)
        self.params["enc"], self.params["dec"] = ans_tables(freq)

        # Eight key groups and six value groups. Invert a calibration
        # matrix, independent of model weights or any per-document data.
        self.groups = (16, 21)
        self.params["inverse"] = torch.linalg.inv(self.params["basis"].float()).half()
        axis, step = self.params.pop("axis"), self.params.pop("step")
        self.params["map"] = (axis * step).view(36, -1, self.dim).bfloat16()
        # Token classes from the tokenizer vocabulary only: 1 = contains a digit,
        # 2 = word starting with an upper-case letter. Used to bias residual rows.
        if tokenizer is None:
            return
        vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
        cls = []
        for t in vocab:
            t = t or ""
            w = t.lstrip("\u0120\u010a ")
            cls.append(1 if any(c.isdigit() for c in t) else (2 if w[:1].isupper() else 0))
        self.tclass = torch.tensor(cls, dtype=torch.uint8, device="cpu")

    @torch.inference_mode()
    def importance(self, kv, queries, info, side_out=None):
        """Score each head-position by its peak contribution during reconstruction.

        The model sees the original full cache plus a teacher-forced chunk.
        Score only that chunk against sinks and the causal replay prefix.
        """
        n = kv[0][0].size(2)
        scores = torch.empty(len(kv), 8, n, device="cuda")
        ids = torch.as_tensor(info["input_ids"], device="cuda").reshape(1, -1)
        assert ids.size(1) == n
        inst = self.tok.encode(
            "\n\nRepeat the preceding passage exactly, starting here:\n",
            add_special_tokens=False,
        )
        suffix = self.tok.encode(
            "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False
        )
        grams = []
        for layer in self.model.model.layers:
            # Local compression-only temporaries. Output weights never enter assets or decompression.
            w = (
                layer.self_attn.o_proj.weight.reshape(-1, 32, 128)
                .transpose(0, 1)
                .float()
            )
            grams.append(w.transpose(1, 2) @ w)
        del w
        prompt, end_prompt = ids.new_tensor([inst]), ids.new_tensor([suffix])
        cache = _ProbeCache(kv, single=True)
        for start in range(0, n, 1024):
            stop = min(n, start + 1024)
            replay = torch.cat(
                (
                    prompt,
                    ids[:, max(0, start - 8) : start],
                    end_prompt,
                    ids[:, start:stop],
                ),
                1,
            )

            positions = torch.arange(replay.size(1), device="cuda")
            current = []
            def remember_query(module, args, output):
                current.append(output)
            def score_hook(
                module,
                args,
                kw,
                output,
                *,
                cache=cache,
                start=start,
                stop=stop,
                replay=replay,
            ):
                index = module.layer_idx
                h = kw["hidden_states"]
                q = current.pop().transpose(1, 2)
                co, si = kw["position_embeddings"]
                a, b = q.chunk(2, -1)
                q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
                q = q[0].reshape(8, 4, -1, 128)
                keys = kv[index][0][0]
                local = torch.cat(
                    (keys[:, : min(4, start)], keys[:, start:stop], cache.tail[0]), 1
                )
                skip = min(4, start)
                end = skip + stop - start
                value = kv[index][1][0, :, start:stop].float()[:, None]
                gram = grams[index].reshape(8, 4, 128, 128)
                influence = ((value @ gram) * value).sum(-1).clamp_min(0).sqrt()
                residual_norm = h[0].float().norm(dim=-1).clamp_min(1e-6)
                peak = scores.new_zeros(8, stop - start)
                for i in range(0, replay.size(1), self.block):
                    qq = q[:, :, i : i + self.block]
                    logits = (qq.flatten(1, 2) @ local.transpose(1, 2)).reshape(
                        8, 4, qq.size(2), -1
                    ).float() / 128**0.5
                    logits[..., end:].masked_fill_(
                        positions[None, :] > positions[i : i + self.block, None], -torch.inf
                    )
                    prob = logits.softmax(-1)[..., skip:end]
                    del logits
                    prob.mul_(influence[:, :, None])
                    prob.div_(residual_norm[i : i + qq.size(2)][None, None, :, None])
                    peak = torch.maximum(peak, prob.amax((1, 2)))
                    del prob
                scores[index, :, start:stop] = peak

            with ExitStack() as stack:
                for layer in self.model.model.layers:
                    stack.callback(layer.self_attn.q_norm.register_forward_hook(remember_query).remove)
                    handle = layer.self_attn.register_forward_hook(
                        score_hook, with_kwargs=True
                    )
                    stack.callback(handle.remove)
                self.model.model(
                    input_ids=replay, past_key_values=cache, use_cache=True
                )
            assert not current
            del score_hook
        del cache, grams
        # Calibrate local token importance and compensate for head normalization.
        adjust = gate(features(self, kv, scores, side_out), self.params["gate"])
        new = scores * adjust.clamp(-4, 4).exp()
        ratio = new[:, :, 4:-4].mean(-1, True) / scores[:, :, 4:-4].mean(
            -1, True
        ).clamp_min(1e-10)
        return new * ratio.pow(1.5)

    def select(self, scores, priority):
        scores = scores.clone()
        # Interpolate raw replay peaks and sensitivity-weighted relative peaks.
        mean = scores[:, :, 4:-4].mean(-1, keepdim=True).clamp_min(1e-8)
        scores *= self.params["sensitivity"][:, :, None].pow(priority) / mean.pow(
            priority
        )
        scores *= self.params["delta"][:, :, None].exp()
        scores[:, :, :4] = -1
        scores[:, :, -4:] = -1
        return scores

    def coordinates(self, layer, head, group, code):
        book = self.params["keys" if head < 8 else "values"][layer, head % 8]
        idx = torch.arange(book.size(0), device=code.device)
        z = book[idx[None], code.long()].transpose(1, 2).flatten(1)
        pc = (
            torch.nn.functional.pad(z.float(), (0, 128 - z.size(1)))
            * self.params["scale"][layer, head]
        )
        return pc @ self.params["rotate"][layer, head].float().T

    def quantize(self, x, layer, head, group, power):
        x = x.float() - self.params["mean"][layer, head]
        raw = x @ self.params["basis"][layer, head].float()
        z = (raw @ self.params["rotate"][layer, head].float()) / self.params["scale"][
            layer, head
        ]
        book = self.params["keys" if head < 8 else "values"][layer, head % 8].float()
        bias = book.square().sum(-1)[:, None]
        parts = []
        groups, _, width = book.shape
        for block in z.split(1024):
            q = block[:, : groups * width].view(-1, width, groups).permute(2, 0, 1)
            parts.append((2 * (q @ book.transpose(1, 2)) - bias).argmax(-1).T.byte())
        code = torch.cat(parts)
        approx = self.coordinates(layer, head, group, code)
        gain = (raw.norm(dim=1) / approx.norm(dim=1).clamp_min(1.0e-6)).pow(power)
        return code, (gain * 96).round().clamp(1, 255).byte()

    @torch.inference_mode()
    def prepare(self, kv, queries, info):
        side_out = []
        scores = self.importance(kv, queries, info, side_out)
        # A caller providing cached replay scores may skip the feature pass.
        side = side_out[0] if side_out else encode(self, kv)
        residual = []
        for i, (kp, vp) in enumerate(predicted(self, side)):
            pair = []
            for x, recon in zip(kv[i], (kp, vp)):
                y = torch.empty_like(x)
                y[:, :, :4] = x[:, :, :4]
                y[:, :, -4:] = x[:, :, -4:]
                y[0, :, 4:-4] = (x[0, :, 4:-4].float() - recon[:, 4:-4]).bfloat16()
                pair.append(y)
            residual.append(pair)
        return scores, side, residual

    steps = 16
    recenter = 1.0
    reclaimed = 24
    # Parameters locked during development. All rate control uses real archive bytes.
    residual_budget = 510
    edge_q = 15
    latent_rate = 1.
    sig_rate = 0.
    fringe = 4
    adaptive = 0.
    plain = 0
    field_gain = 0
    field_floor = 0
    detail_bias = 0.
    importance_detail = 0.
    knee = 0.6
    tilt = 0.
    max_extra = 0.
    extra_symbols = 1.
    overhead = 420000
    price = 15
    power = 0.35
    head_power = 0.5
    broad_mix = 0.
    fit_cap = 0
    boost_num = 2.0
    boost_cap = 2.0
    iters = 1
    dz_step = 0.35
    imp_w = 0.0
    smooth = 0.5

    dynamic_gain = 0.8
    dynamic_k = 1.
    dynamic_v = 1.
    dynamic_role = 1.
    dynamic_separate = 1.
    repeat_mix = 1.0
    neighborhood = 32
    donors = 3
    context_prev = 0.57
    context_left = 0.39
    context_next = 0.24
    context_mask = 0.35
    sharpness = 16.0
    min_similarity = 0.16
    repeat_discount = 0.9

    # When False, fit the transfer rule against the pre-refinement latent.
    # True fits the transfer after the latent update.
    postfit = False
    # Independent filter flags. 1 = head gain, 2 = low/high blending,
    # 4 = learned adapter within blending, 8 = per-channel correction.
    # Full v13 filter settings are 15 for both passes.
    fit_filters = 3
    output_filters = 15
    batch_encode = True
    batch_restore = True
    # This switch changes rate and runtime only, not decoded values.
    copy_codes = True
    batch_pq = True
    old_wire = False

    # The sparse branch checks every step through EOS within this limit.
    direct_steps = 32
    direct_demand = 0.0
    direct_floor = 405
    direct_rank = 0.56
    direct_sequential = True
    direct_retry = True
    sparse_rows = 48
    sparse_bits = 0

    # Spend part of the existing PQ budget only if the full chat has not
    # terminated. A zero row cap restores the original direct routing.
    extended_rows = 32
    extended_budget = 62.0
    extended_drop = 0.19
    extended_demand = None
    extended_holdout = 6
    extended_ridge = 1.e-4
    extended_emphasis = 0.6
    extended_margin = 0.02

    # Probe lengths include the logit predicting EOS. Compute the full
    # teacher prefix, then group the fitting queries into temporal strata.
    stretch_steps = 56
    stretch_work = 737280
    stretch_equations = 36
    stretch_pool = 96
    stretch_risk = 1.
    stretch_student = .18
    stretch_scales = .8
    stretch_backup = 12

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        if self.direct_steps and n >= 2048 and self.tok is not None:
            ids = torch.as_tensor(info["input_ids"], device=kv[0][0].device).view(1, -1)
            if ids.numel() == n and complete_prompt(self.tok, ids):
                ready = demand(kv, queries, self.params["demand"])
                short = ready >= self.direct_demand
                threshold = self.direct_demand if self.extended_demand is None else self.extended_demand
                extend = self.extended_rows > 0 and ready >= threshold
                if short or extend:
                    sdpa = torch.nn.attention
                    backend = sdpa.SDPBackend
                    with sdpa.sdpa_kernel([
                        backend.FLASH_ATTENTION, backend.EFFICIENT_ATTENTION, backend.MATH
                    ]):
                        probe = direct_probe(self, kv, ids, extend)
                        if probe is not None:
                            obs, mass, tokens, labels, goal, ended = probe
                            if short and ended and tokens.size(1) <= self.direct_steps:
                                packet = direct_packet(self, kv, ids, obs, mass, tokens, labels)
                                if packet is not None:
                                    return packet
                            if goal is not None:
                                return self.bridge_compress(kv, queries, info, (obs, tokens, goal, ended))
        sdpa = torch.nn.attention
        backend = sdpa.SDPBackend
        with sdpa.sdpa_kernel([
            backend.FLASH_ATTENTION, backend.EFFICIENT_ATTENTION, backend.MATH
        ]):
            return self.bridge_compress(kv, queries, info)

    @torch.inference_mode()
    def bridge_compress(self, kv, queries, info, probe=None):
        if kv[0][0].size(2) < 2048:
            return ("raw", [(k.clone(), v.clone()) for k, v in kv])
        track = [] if probe is not None else None
        payload, coeff = self.encode_packet(kv, queries, info, False, track)
        if self.old_wire:
            wire = self.repack((pack_wire(payload), None))
        else:
            wire = fast_wire(self, payload), None, "parallel"
        packet = wire, coeff
        if probe is not None:
            return extended_packet(self, packet, payload, track.pop(), 0, probe)
        return packet

    def encode_packet(self, kv, queries, info, tight, track=None):
        ids = torch.as_tensor(info["input_ids"], device=kv[0][0].device).reshape(1, -1)
        groups = gram_groups(lexical_rows(ids))
        scores, side, residual = self.prepare(kv, queries, info)
        core = self.allocate(
            kv, scores, side, residual, scores.clone(), 0, 0, tight, ids, groups, track
        )
        del residual
        expanded = self.expand_rows(core)
        layers = self.unpack(core, expanded)
        offsets = torch.stack([
            v[0, :, 4:-4].float().mean(1) - item[1][0, :, 4:-4].float().mean(1)
            for (_, v), item in zip(kv, layers)
        ]) * self.smooth
        scale = (offsets.abs().amax(-1, True).clamp_min(1e-4) / 127).half()
        shift = (offsets / scale).round().clamp(-127, 127).to(torch.int8)
        payload = core, (shift.cpu(), scale.cpu())
        # Reuse the current reconstruction for the offset correction.
        # Apply the rounded shifts in exactly the same order as recover().
        layers = self.shifted(layers, (shift, scale))
        for _ in range(self.iters):
            codes = normalized(self, payload[0][0][1])
            dz = directions(self, kv, layers, scores)
            code = codes + self.dz_step * dz
            side2 = lloyd(code)
            if self.latent_rate != 1 or self.sig_rate:
                scale = side2[1].cuda().float()
                d = torch.arange(4, device=code.device)
                scale = (scale * self.latent_rate * (1 + self.sig_rate * (d - 1.5) / 3)).half()
                x = code.view(len(code), 4, 64)
                c = ((x / scale[:, :, None]).round().clamp(-7, 8) + 7).byte().flatten(1)
                side2 = ((c[:, ::2] + 16 * c[:, 1::2]).cpu(), scale.cpu())
            payload = replace(payload, side2)
            if self.postfit:
                del layers
                layers = self.recover(payload, expanded)
        coeff = transfer_rows(
            self, layers, payload[0][0][1] if self.postfit else side, coded_mask(payload),
            kv=kv, score=scores
        )
        # The encoder can verify a logical payload before entropy coding.
        return payload, coeff

    @torch.inference_mode()
    def decompress(self, packet):
        packet = restore_device(packet)
        if packet[0] == "extended":
            return add_delta(self.base_decode(packet[1]), packet[2])
        return self.base_decode(packet)

    def base_decode(self, packet):
        if packet[0] == "direct":
            return sparse_decode(packet[1])
        if packet[0] == "raw":
            return [
                (k, v, torch.ones(k.shape[:3], dtype=torch.bool, device=k.device))
                for k, v in packet[1]
            ]
        wire, coeff = packet
        payload = wire if len(wire) == 2 and wire[1] is not None else self.inner_packet(wire)
        layers = self.recover(payload)
        sources = coded_mask(payload)
        if self.repeat_mix:
            transfer_rows(
                self, layers, payload[0][0][1], sources,
                scale=coeff
            )
        if self.dynamic_gain:
            weight = self.dynamic.new_tensor([self.dynamic_k, self.dynamic_v])[None, :, None, None, None]
            strength = self.dynamic.new_tensor([1., self.dynamic_separate, self.dynamic_role] * 2)[None, None, :, None, None]
            params = self.dynamic * weight * strength * self.dynamic_gain
            raw = corrected(layers, sources, params)
            return [(k, v, mask) for (k, v), (_, _, mask) in zip(raw, layers)]
        return layers

    @torch.inference_mode()
    def repack(self, packet):
        """Recode the final v13 packet after both allocation passes and fitting."""
        if len(packet) != 2 or packet[0] == "raw":
            return packet
        payload = unpack_wire(packet[0])
        wire, block = pack_exact(self, payload, packet[1])
        candidate = compact_wire(self, wire, payload), block, "v13_exact"
        return candidate if archive_size(candidate) < archive_size(packet) else packet

    def inner_packet(self, packet):
        if len(packet) == 3:
            return unpack_exact(self, (packet[0], None))[0]
        return unpack_wire(packet[0])

    def finalize(self, kv, core, observations, weight):
        layers = self.unpack(core)
        offsets = (
            torch.stack(
                [
                    v[0, :, 4:-4].float().mean(1) - item[1][0, :, 4:-4].float().mean(1)
                    for (_, v), item in zip(kv, layers)
                ]
            )
            * self.smooth
        )
        if weight > 0:
            for (_, v, _), offset in zip(layers, offsets):
                v[0, :, 4:-4] = (v[0, :, 4:-4].float() + offset[:, None]).bfloat16()
            work = self.affine(layers)
            # Fit the attention residual in the span of the seven boundary rows
            # and one shared value offset. Re-use existing INT8 fields.
            correction = solve(fit(work, observations), 0.001) * weight
            offsets += correction[:, :, 4]
            fields = core[0][0]
            codes, step = fields[1:3]
            v = codes[:, 1].cuda().float() * step[:, 1].cuda()
            v[:, :, :4] += correction[:, :, :4]
            v[:, :, 4:7] += correction[:, :, 5:]
            s = (v.abs().amax(-1, True).clamp_min(1e-5) / 127).half()
            codes[:, 1] = (v / s).round().clamp(-127, 127).to(torch.int8).cpu()
            step[:, 1] = s.cpu()
        scale = (offsets.abs().amax(-1, True).clamp_min(1e-4) / 127).half()
        shift = (offsets / scale).round().clamp(-127, 127).to(torch.int8)
        return core, (shift.cpu(), scale.cpu())

    def affine(self, layers):
        return calibrate(layers, stats(layers), self.params["affine"])

    def detail(self, kv, priority, count):
        n = priority.shape[-1]
        priority[:, :, :4] = -1
        priority[:, :, -4:] = -1
        chosen = priority.flatten().topk(count, sorted=False).indices.sort().values
        sizes = torch.bincount(chosen // (8 * n), minlength=36).tolist()
        rows = []
        for pair, idx in zip(kv, chosen.split(sizes)):
            h, p = (idx // n) % 8, idx % n
            rows.append(torch.stack([x[0, h, p] for x in pair], 1))
        x = torch.cat(rows).float().view(count, 2, 4, 32)
        scale = (x.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 7).half()
        code = ((x / scale).round().clamp(-7, 7) + 7).byte()
        return chosen, (
            chosen.int().cpu(),
            (code[..., ::2] + 16 * code[..., 1::2]).cpu(),
            scale.cpu(),
        )

    def overwrite(self, layers, detail):
        indices, codes, scales = detail
        n = layers[0][0].size(2)
        cuts = np.searchsorted(indices.numpy(), np.arange(37) * (8 * n))
        idx = indices.cuda().long()
        h, p = (idx // n) % 8, idx % n
        codes = codes.cuda()
        q = torch.stack([codes % 16, codes // 16], -1).flatten(-2)
        x = ((q.float() - 7) * scales.cuda()).flatten(-2).bfloat16()
        for i, (k, v, _) in enumerate(layers):
            s = slice(cuts[i], cuts[i + 1])
            k[0, h[s], p[s]] = x[s, 0]
            v[0, h[s], p[s]] = x[s, 1]
        return layers

    originality = 0.65
    spread = 1.1
    letter = 0.70
    rarity = 0.25
    tail = 0.55
    density = 0.0
    head_bias = 0.
    share = 0.
    priority_mix = 0.

    def field_priority(self, ids, groups, cls):
        # LOO self-information of an occurrence given 1, 2 or 4 previous tokens.
        n = ids.numel()

        def occurrences(index):
            return torch.zeros(n, device=ids.device).scatter_add_(
                0, index, torch.ones(n, device=ids.device))[index]

        sym, bi, quad, octet, more = [occurrences(g) for g in groups]

        # Novel continuation under a repeated prefix. Absolute rarity applies
        # to short items that occur only once in a vocabulary-rich field.
        def novelty(prefix, joint):
            return ((prefix / joint).clamp_min(1).log() / 4.).clamp_max(1.)

        feat = torch.stack([
            novelty(sym.roll(1), bi), novelty(bi.roll(2), quad), novelty(quad.roll(4), octet)])
        info = feat[0] * .6 + feat[1] * .25 + feat[2] * .15
        info = info + self.rarity * sym.rsqrt()
        tag = (cls == 1).float() + self.letter * (cls == 2)
        near = (0.65 * tag.roll(1) + 0.35 * tag.roll(-1))
        info = info * (.4 + .6 * torch.maximum(tag, near))
        boundary = tag * (1 - tag.roll(-1))
        g = self.originality * info + self.spread * near * (1 - .8 * tag) + self.tail * boundary
        # Longer almost-identical scaffolds are less costly per kept row
        # because of conditional coding. Permit a continuous rate response.
        fraction = ((cls == 1).float().mean() * 4).clamp(0, 1)
        return g, fraction

    def allocate(self, kv, scores, side, residual, stats, budget, weight, tight, ids, groups, track):
        n = scores.size(-1)
        limit = (147456 * n) * 10 // (1740 if tight else 1712) - 1024
        # More high precision rows for prompts with many strong probe contributions.
        cls = self.tclass[ids.flatten().cpu().clamp_max(len(self.tclass) - 1)].to(stats.device)
        boost = torch.ones(n, device=stats.device)
        boost[cls == 1] = self.boost_num
        boost[cls == 2] = self.boost_cap
        count = max(1, int(n * budget / 148))
        stat2 = sample_future(self, kv, ids) if self.plain else stats
        count = max(1, int(n * self.plain / 148))
        priority = stat2 * boost
        if self.importance_detail:
            priority = priority.clamp_min(1e-8).pow(1 - self.importance_detail) * stats.clamp_min(1e-8).pow(self.importance_detail)
        picked, extra = self.detail(kv, priority, count)
        # Reinvest some of the savings from compressing the mask and gains.
        # The archive-size check below is authoritative.
        offset_cost = 36 * 8 * (128 + 2) + 1024
        rows = (
            limit
            - 136 * n
            - 288 * 2080
            - (36 - self.reclaimed) * n
            - 148 * count
            - 8192
            - offset_cost
        ) // 15
        # Favor positions that have both high replay importance and high
        # prediction error in the calibrated key/value projection space.
        rows = max(1, int((self.residual_budget * n - self.overhead - 138 * count) / self.price))
        rank = self.select(scores, self.head_power + 0.1 * weight)
        if self.broad_mix:
            avg = lambda x: x[:, :, 4:-4].mean(-1, True).clamp_min(1e-9)
            broad = stats * (avg(rank) / avg(stats))
            rank = rank.clamp_min(1.e-10).pow(1 - self.broad_mix) * broad.clamp_min(1.e-10).pow(self.broad_mix)
        pos = rotation_table(torch.arange(n, device=stats.device))
        for i, (k, v) in enumerate(residual):
            r = (
                torch.cat((rotary(k[0], pos, True), v[0].float()))
                - self.params["mean"][i, :, None].float()
            )
            err = (r @ self.params["basis"][i].float()).norm(dim=-1)
            z = err / err[:, 4:-4].mean(-1, True).clamp_min(1e-6)
            rank[i] *= (
                z.reshape(2, 8, n).mean(0).clamp(0.25, 4.0).pow(self.power + 0.65 * weight)
            )
        del r, err, z
        rank = rank * boost
        rank[:, :, :4] = rank[:, :, -4:] = -1
        rank.view(-1)[picked] = -1
        extra_rank, fraction = self.field_priority(ids, groups, cls)
        rows = max(1, int(rows * (1 + self.density * (float(fraction) - .36))))
        scale = extra_rank - extra_rank.mean()
        strength = self.field_floor + (1. - self.field_floor) * (fraction / self.knee).clamp(0, 1)
        scale = scale * (strength * self.field_gain)
        if self.head_bias:
            role = (scores[:, :, 4:-4] * scale[4:-4]).mean(-1, True) / scores[:, :, 4:-4].mean(-1, True).clamp_min(1e-8)
            scale = scale + self.head_bias * role.clamp(-.35, .35)
        if self.priority_mix:
            # Sparse high-impact roles receive a floor on per-symbol coverage.
            avg = rank.clamp_min(0).mean((0, 1)).clamp_min(1.e-8)
            scale = scale + self.priority_mix * (avg.mean() / avg).log().clamp(-2, 2)
        rank = rank * scale.clamp(-2., 2.).exp()
        if self.tilt:
            rel = scores / scores[:, :, 4:-4].mean(-1, True).clamp_min(1.e-9)
            diversity = rel.clamp(.03, 16).sqrt().mean(-1, True)
            diversity = (diversity / diversity.mean()).clamp(.35, 3.)
            rank = rank * diversity.pow(self.tilt)
        rank = share_budget(rank, groups, self.repeat_discount + self.share * float(fraction))
        if track is not None:
            track.append(rank)
        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)

            def shrink(g):
                return (10 * (g.float() / 88).log2()).round().clamp(0, 15).byte()

            gains = 16 * shrink(kg) + shrink(vg)
            packed = torch.frombuffer(
                bytearray(zlib.compress(gains.numpy(), 1)), dtype=torch.uint8
            )
            payload = (((counts, edge, step, mask, kc, vc, packed), side), extra)
            buf = io.BytesIO()
            torch.save(payload, buf)
            if buf.tell() + offset_cost <= limit:
                return payload
            rows -= max(128, (buf.tell() + offset_cost - limit + 12) // 13)
            if rows < 1:
                raise ValueError("packet budget")

    @torch.inference_mode()
    def recover(self, payload, expanded=None):
        core, adjust = payload
        return self.shifted(self.unpack(core, expanded), adjust)

    def shifted(self, layers, adjust):
        shift, scale = adjust
        offset = shift.cuda().float() * scale.cuda() * self.recenter
        for i, (_, v, _) in enumerate(layers):
            v[0, :, 4:-4] = (v[0, :, 4:-4].float() + offset[i, :, None]).bfloat16()
        return self.affine(layers)

    def expand_rows(self, payload):
        """Restore active rows as dense blocks of 128 positions per head."""
        if not (self.batch_pq and self.batch_restore):
            return self.serial_rows(payload)
        ((fields, side), _) = payload
        counts, edge, step, packed, kc, vc, encoded = fields
        gains = standardize_bytes(zlib.decompress(encoded.numpy()))

        def scale(g):
            return (88 * torch.exp2(g.float() * 0.1)).round().byte().cuda()

        bits = np.unpackbits(np.frombuffer(zlib.decompress(packed.numpy()), np.uint8))
        index = torch.from_numpy(np.flatnonzero(bits)).cuda()
        active = torch.from_numpy(bits.reshape(36, 8, -1)).cuda().bool()
        n = active.size(2)
        plan = pq_plan(counts, index.device)
        positions = index % n
        raw = []
        for j, code in enumerate((kc, vc)):
            padpos, unpad, heads = plan
            symbols = code.cuda()[padpos]
            norm = scale(gains // 16 if j == 0 else gains % 16)[padpos]
            parts = []
            for row, chunk, mag in zip(heads.split(128), symbols.split(128), norm.split(128)):
                z = pq_coordinates(self, row, j, chunk)
                layer = row // 8
                slot = row % 8 + 8 * j
                x = (z @ self.params["inverse"][layer, slot].float()) * (mag.float()[:, :, None] / 96)
                parts.append(x + self.params["mean"][layer, slot, None])
            x = torch.cat(parts).flatten(0, 1)[unpad]
            if j == 0:
                x = rotary(x, positions)
            raw.append(x.bfloat16())
        sizes = [sum(row) for row in counts]
        pieces = list(zip(
            ((index // n) % 8).split(sizes), positions.split(sizes),
            raw[0].split(sizes), raw[1].split(sizes)
        ))
        edges = (edge.cuda().float() * step.cuda()).bfloat16()
        return edges, active, pieces

    def pack(self, kv, scores, rows):
        if not (self.batch_pq and self.batch_encode):
            return self.serial_pack(kv, scores, rows)
        n = scores.size(2)
        idx = scores.flatten().topk(rows, sorted=False).indices.sort().values
        mask = torch.zeros_like(scores.flatten(), dtype=torch.bool)
        mask[idx] = True
        counts = mask.view_as(scores).sum(-1).tolist()
        plan = pq_plan(counts, idx.device)
        edge, gathered = [], []
        for pair, ids in zip(kv, idx.split([sum(row) for row in counts])):
            edge.append(torch.stack([torch.cat([x[0, :, :4], x[0, :, -4:]], 1) for x in pair]))
            h, t = (ids // n) % 8, ids % n
            gathered.append(torch.stack([x[0, h, t] for x in pair], 1))
        fields = [None] * 4
        picked = torch.cat(gathered)
        del gathered
        for j in range(2):
            padpos, unpad, heads = plan
            real = rotary(picked[:, j], idx % n, True) if not j else picked[:, j].float()
            blocks = real[padpos]
            del real
            codes, gains = [], []
            for row, chunk in zip(heads.split(128), blocks.split(128)):
                layer = row // 8
                slot = row % 8 + 8 * j
                p = self.params
                raw = (chunk - p["mean"][layer, slot, None]) @ p["basis"][layer, slot].float()
                y = (raw @ p["rotate"][layer, slot].float()) / p["scale"][layer, slot, None]
                book = p["values" if j else "keys"][layer, row % 8].float()
                b, groups, _, width = book.shape
                q = y[:, :, :width * groups].reshape(b, -1, width, groups).permute(0, 3, 1, 2)
                bias = book.square().sum(-1)[:, :, None]
                sym = (2 * (q @ book.transpose(-1, -2)) - bias).argmax(-1).transpose(1, 2)
                approx = pq_coordinates(self, row, j, sym)
                gain = (raw.norm(dim=2) / approx.norm(dim=2).clamp_min(1e-6)).pow(self.gain[j])
                codes.append(sym.byte())
                gains.append((gain * 96).round().clamp(1, 255).byte())
            fields[j] = torch.cat(codes).flatten(0, 1)[unpad].cpu()
            fields[j + 2] = torch.cat(gains).flatten()[unpad].cpu()
        edges = torch.stack(edge).float()
        if self.edge_q < 127:
            return self.fringe_encode(edges, mask, counts, fields)
        step = (edges.abs().amax(-1, keepdim=True).clamp_min(1e-5) / 127).half()
        codes = (edges / step).round().clamp(-127, 127).to(torch.int8)
        packed = standardize_bytes(zlib.compress(np.packbits(mask.cpu().numpy()), 1))
        return counts, codes.cpu(), step.cpu(), packed, *fields

    def fringe_encode(self, edges, mask, counts, fields):
        # The trailing keys and values have separate scales. Keep all sink rows
        # at high precision, tune the rest against the number of reinvested codes.
        limit = edges.new_full((1, 1, 1, 8, 1), 127.)
        limit[..., self.fringe:, :] = self.edge_q
        step = (edges.abs().amax(-1, keepdim=True).clamp_min(1e-5) / limit).half()
        for _ in range(3):
            q = (edges / step).round().clamp(-limit, limit)
            fit = (q * edges).sum(-1, True) / q.square().sum(-1, True).clamp_min(1.)
            step = torch.where(limit < 127, fit.clamp_min(1e-7).half(), step)
        q = (edges / step).round().clamp(-limit, limit).to(torch.int8)
        packed = standardize_bytes(zlib.compress(np.packbits(mask.cpu().numpy()), 1))
        return counts, q.cpu(), step.cpu(), packed, *fields

    def serial_rows(self, payload):
        # During compression the PQ indices and gains do not change when
        # the shared sketch is refined. Keep the unshifted rows locally.
        ((fields, side), extra) = payload
        gains = standardize_bytes(zlib.decompress(fields[-1].numpy()))

        def expand(g):
            return (88 * torch.exp2(g.float() * 0.1)).round().byte()

        mask = np.unpackbits(np.frombuffer(zlib.decompress(fields[3].numpy()), dtype=np.uint8))
        n = len(side[0])
        count = np.asarray(fields[0], dtype=np.int32).reshape(-1)
        boundaries = np.cumsum(count.reshape(36, 8).sum(1))
        where = torch.from_numpy(np.flatnonzero(mask)).cuda()
        starts = torch.from_numpy(np.cumsum(count) - count).cuda()
        pos = torch.arange(len(where), device=where.device) - starts[where // n] + 4
        edge = (fields[1].cuda().float() * fields[2].cuda()).bfloat16()
        rows = self.restore((*fields[:-1], expand(gains // 16), expand(gains % 16)))
        full = torch.from_numpy(mask.reshape(36, 8, n)).cuda().bool()
        active = []
        start = 0
        for i, (k, v, m) in enumerate(rows):
            stop = int(boundaries[i])
            h = (where[start:stop] // n) % 8
            t = where[start:stop] % n
            row = pos[start:stop]
            active.append((h, t, k[0, h, row], v[0, h, row]))
            start = stop
        return edge, full, active

    def unpack(self, payload, expanded=None):
        fitting = expanded is not None
        ((fields, side), extra) = payload
        if expanded is None:
            expanded = self.expand_rows(payload)
        edge, mask, active = expanded
        layers = []
        n = side[0].size(0)
        pos = rotation_table(torch.arange(n, device="cuda"))
        visible = torch.ones(1, 8, n, device="cuda", dtype=torch.bool)
        for i, (kp, vp) in enumerate(predicted(self, side)):
            h, t, kr, vr = active[i]
            mean = self.params["mean"][i, :, None].float()
            k = (self.fill * 0.1 * kp + rotary(mean[:8], pos)).bfloat16()
            v = (self.vfill * vp + mean[8:]).bfloat16()
            for j, (x, low, high) in enumerate(((k, kp, kr), (v, vp, vr))):
                x[h, t] = (high.float() + low[h, t]).bfloat16()
                x[:, :4] = edge[i, j, :, :4]
                x[:, -4:] = edge[i, j, :, -4:]
            layers.append((k[None], v[None], visible.clone()))

        # Encoder-only fits may use a reduced calibration pipeline. At
        # decoding time expanded=None selects the independent output policy.
        bits = self.fit_filters if fitting else self.output_filters
        if bits & 1:
            positions = mask.clone()
            positions[:, :, :4] = positions[:, :, -4:] = True
            layers = adjust(layers, positions, self.params["adjust"])
        if bits & 2:
            parts = components(self, (fields, side), layers, mask)
            features = decode_features(parts, mask) if bits & 4 else ((*item, None) for item in parts)
            layers = candidate(features, layers, self.params["adapter"], self.params["blend"])
        if bits & 8:
            layers = channels(channel_parts(layers, mask), layers, self.params["channels"])
        return self.overwrite(layers, extra)

    def serial_pack(self, kv, scores, rows):
        flat = torch.zeros_like(scores.flatten(), dtype=torch.bool)
        flat[scores.flatten().topk(rows, sorted=False).indices] = True
        mask = flat.view_as(scores)
        counts = mask.sum(-1).tolist()
        edges = []
        fields = [[], [], [], []]
        for layer, pair in enumerate(kv):
            edges.append(
                torch.stack([torch.cat((x[0, :, :4], x[0, :, -4:]), 1) for x in pair])
            )
            for h, count in enumerate(counts[layer]):
                if not count:
                    continue
                pos = mask[layer, h].nonzero().flatten()
                for j, stream in enumerate(pair):
                    x = stream[0, h, pos]
                    if j == 0:
                        x = rotary(x, pos, True)
                    code, gain = self.quantize(
                        x, layer, h + 8 * j, self.groups[j], self.gain[j]
                    )
                    fields[j].append(code)
                    fields[j + 2].append(gain)
        edges = torch.stack(edges).float()
        step = (edges.abs().amax(-1, keepdim=True).clamp_min(1e-5) / 127).half()
        codes = (edges / step).round().clamp(-127, 127).to(torch.int8)
        bits = np.packbits(mask.cpu().numpy())
        packed = torch.frombuffer(bytearray(zlib.compress(bits, 1)), dtype=torch.uint8)
        return (
            counts,
            codes.cpu(),
            step.cpu(),
            packed,
            *(torch.cat(xs).cpu() for xs in fields),
        )

    def restore(self, compressed):
        counts, codes, step, packed, *streams = compressed
        edges = (codes.cuda().float() * step.cuda()).bfloat16()
        bits = np.frombuffer(zlib.decompress(packed.cpu().numpy()), dtype=np.uint8)
        mask = torch.from_numpy(np.unpackbits(bits).reshape(288, -1)).cuda()
        positions = mask.nonzero()[:, 1]
        kc, vc, kg, vg = [t.cuda() for t in streams]
        offset = 0
        result = []
        for layer, sizes in enumerate(counts):
            width = max(sizes) + 8
            out = edges.new_zeros((2, 1, 8, width, 128))
            out[:, 0, :, :4] = edges[layer, :, :, :4]
            for h, n in enumerate(sizes):
                out[:, 0, h, n + 4 : n + 8] = edges[layer, :, h, 4:]
                if n == 0:
                    continue
                sl = slice(offset, offset + n)
                for j, (codes, gains) in enumerate(((kc, kg), (vc, vg))):
                    idx = h + 8 * j
                    z = self.coordinates(layer, idx, self.groups[j], codes[sl])
                    x = (z @ self.params["inverse"][layer, idx].float()) * (
                        gains[sl, None].float() / 96
                    )
                    x += self.params["mean"][layer, idx]
                    if j == 0:
                        x = rotary(x, positions[sl])
                    out[j, 0, h, 4 : 4 + n] = x.bfloat16()
                offset += n
            valid = (
                torch.arange(width, device=out.device)[None]
                < torch.tensor(sizes, device=out.device)[:, None] + 8
            )
            result.append((out[0], out[1], valid[None]))
        assert offset == positions.numel()
        return result


def features(obj, kv, scores, side_out=None):
    n = scores.size(-1)
    pos = torch.arange(n, device="cuda")
    log = scores.clamp_min(1e-10).log()
    global_log = log.mean((0, 1))
    support = (log > log.mean(-1, keepdim=True)).float().mean((0, 1))

    def smooth(x):
        return torch.nn.functional.avg_pool1d(x, 5, 1, 2, count_include_pad=False)

    common = [global_log, smooth(global_log[None, None])[0, 0], support, pos / n]
    pos = rotation_table(pos)
    chunks = torch.empty((len(kv), 8, n, 41), dtype=torch.float16, device=scores.device)
    if side_out is not None:
        reduced = torch.zeros(n, obj.dim, device=scores.device)
    for i, (k, v) in enumerate(kv):
        x = (
            torch.cat((rotary(k[0], pos, True), v[0].float()), 0)
            - obj.params["mean"][i, :, None].float()
        )
        pc = x @ obj.params["basis"][i].float()
        if side_out is not None:
            # Identical FP32 projection to encode(). Keep the layer order
            # and cast before the second matmul, just as in that routine.
            y = pc / obj.params["rms"][i, :, None]
            z = y.transpose(0, 1).reshape(n, -1)
            reduced += (z.bfloat16() @ obj.params["map"][i]).float()
            del y, z
        kn, vn = pc.norm(dim=-1).clamp_min(1e-8).log().chunk(2, 0)
        a = log[i]
        stats = torch.stack(
            [
                a,
                smooth(a[None])[0],
                torch.nn.functional.max_pool1d(a[None], 5, 1, 2)[0],
                kn,
                vn,
                *[c.expand_as(a) for c in common],
            ],
            -1,
        )
        m = torch.cat((stats, pc[:8, :, :16], pc[8:, :, :16]), -1)
        std, mean = torch.std_mean(m[:, 4:-4], 1, keepdim=True)
        z = ((m - mean) / std.clamp_min(1e-7)).clamp(-3, 3)
        z[:, :, :9] *= 2
        chunks[i].copy_(z)
    if side_out is not None:
        side_out.append(encode_latent(obj, reduced))
    return chunks


def gate(feat, w):
    return (
        torch.bmm(feat.flatten(0, 1).float(), w.reshape(288, -1, 1)).reshape(
            *feat.shape[:3]
        )
        * 0.15
    )


def encode(obj, kv):
    n = kv[0][0].size(2)
    pos = rotation_table(torch.arange(n, device="cuda"))
    reduced = torch.zeros(n, obj.dim, device="cuda")
    for i, (k, v) in enumerate(kv):
        x = (
            torch.cat((rotary(k[0], pos, True), v[0].float()))
            - obj.params["mean"][i, :, None]
        )
        y = (x @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
        z = y.transpose(0, 1).reshape(n, -1)
        reduced += (z.bfloat16() @ obj.params["map"][i]).float()
    return encode_latent(obj, reduced)


def encode_latent(obj, reduced):
    n = reduced.size(0)
    proj = (reduced / obj.params["sigma"]).view(n, -1, 64)
    step = (proj.abs().amax(-1).clamp_min(1e-7) / 7).half()
    code = (proj / step[:, :, None]).round().clamp(-7, 7).byte() + 7
    code = code.flatten(1)
    return (code[:, ::2] + 16 * code[:, 1::2]).cpu(), step.cpu()


def predicted(obj, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    z = ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)
    y = (z * obj.params["sigma"]).bfloat16()
    n = y.size(0)
    pos = rotation_table(torch.arange(n, device="cuda"))
    for i in range(36):
        z = (y @ obj.params["map"][i].T).view(n, 16, 128).transpose(0, 1)
        x = (z.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()
        yield rotary(x[:8], pos), x[8:]


def adjust(layers, mask, scale):
    # k and v are newly allocated reconstructions owned by unpack().
    for i, (k, v, m) in enumerate(layers):
        for j, x in enumerate((k, v)):
            weights = torch.where(
                mask[i, :, 4:-4], scale[i, j, 1, :, None], scale[i, j, 0, :, None]
            )
            middle = x[:, :, 4:-4] * weights[None, :, :, None]
            x[:, :, 4:-4].copy_(middle.to(x.dtype))
    return layers


def shared(obj, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    z = ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)
    y = (z * obj.params["sigma"]).bfloat16()
    for i in range(36):
        z = (y @ obj.params["map"][i].T).view(y.size(0), 16, 128).transpose(0, 1)
        yield (z.float() * obj.params["rms"][i, :, None]) @ obj.params["inverse"][
            i
        ].float()


def components(obj, packet, layers, masks):
    pos = rotation_table(torch.arange(masks.size(2), device="cuda"))
    for i, z in enumerate(shared(obj, packet[1])):
        k, v, _ = layers[i]
        sel = masks[i].repeat(2, 1)
        mean = obj.params["mean"][i, :, None].float()
        x = torch.cat((rotary(k[0], pos, True), v[0].float()))
        # The restored value already includes the head's offline output multiplier.
        s = obj.params["adjust"][i].transpose(1, 2).reshape(16, 2)
        gain = torch.where(sel, s[:, 1, None], s[:, 0, None])[:, :, None]
        proj = z * gain
        # Estimate what is missing when the correction is not stored.
        nominal = torch.where(
            sel,
            1.0,
            torch.where(torch.arange(16, device="cuda")[:, None] < 8, 0.70, 0.85),
        )
        innovation = (x - gain * mean - nominal[:, :, None] * proj) * sel[:, :, None]
        level = (z.square().mean(-1) + 1.0e-10).log()
        std, avg = torch.std_mean(level[:, 4:-4], 1, keepdim=True)
        strength = ((level - avg) / std.clamp_min(0.1)).clamp(-2, 2)
        yield x.bfloat16(), proj.bfloat16(), innovation.bfloat16(), sel, strength


def statistics(parts, scale):
    x, proj, err, sel, level = parts

    def length(t):
        return (t.float().square().mean(-1) + 1.0e-10).log()

    local = proj.roll(1, 1)
    values = [
        length(x),
        length(proj),
        length(err),
        length(x - proj),
        length(proj - local),
        length(proj - proj.roll(-1, 1)),
        (x.float() * proj.float()).mean(-1),
        proj.float().abs().amax(-1),
        x.float().abs().amax(-1),
        level.mean(0, True).expand_as(level),
        sel.float().mean(0, True).expand_as(level),
        scale.expand_as(level),
    ]
    feat = torch.stack(values, -1)
    # A head-specific model sees only reconstructed features, no IDs or labels.
    std, mean = torch.std_mean(feat[:, 4:-4], 1, keepdim=True)
    a = ((feat - mean) / std.clamp_min(1.0e-6)).clamp(-2.5, 2.5)
    a = torch.cat((torch.ones_like(a[:, :, :1]), a * 0.5), 2)
    return a.bfloat16()


def candidate(parts, layers, params, prior):
    n = layers[0][0].size(2)
    pos = rotation_table(torch.arange(n, device="cuda"))
    for i, (x, proj, err, sel, level, feat) in enumerate(parts):
        # Learn a bounded deviation from the synthetic-only blended reconstruction.
        low, high = prior[i].unbind(1)
        c = torch.where(sel[:, :, None], high[:, None], low[:, None])
        base = c[:, :, :5] + level[:, :, None] * c[:, :, 5:] * 0.4
        adapted = 0.0
        if feat is not None:
            m = feat.float() @ params[i].reshape(16, feat.size(-1), -1)
            a, b = m.chunk(2, -1)
            adapted = 0.09 * torch.where(sel[:, :, None], b, a).tanh()
        coeff = (base + adapted).bfloat16()
        y = x + (
            x * coeff[:, :, 0, None]
            + proj * coeff[:, :, 1, None]
            + err * coeff[:, :, 2, None]
            + proj.roll(1, 1) * coeff[:, :, 3, None]
            + proj.roll(-1, 1) * coeff[:, :, 4, None]
        )
        k, v, m = layers[i]
        k[0, :, 4:-4].copy_(rotary(y[:8], pos).bfloat16()[:, 4:-4])
        v[0, :, 4:-4].copy_(y[8:, 4:-4])
    return layers


def decode_features(parts, mask):
    scale = mask.float().mean((0, 1))[None]
    for item in parts:
        yield (*item, statistics(item, scale))


def channel_parts(layers, mask):
    n = mask.size(-1)
    pos = rotation_table(torch.arange(n, device="cuda"))
    for i, (k, v, _) in enumerate(layers):
        x = torch.cat((rotary(k[0], pos, True), v[0].float()))
        # Calculate the scale of typical deviations for each channel, irrespective of fidelity.
        std, mu = torch.std_mean(x[:, 4:-4], 1, keepdim=True)
        std = std.clamp_min(1.0e-7)
        z = ((x - mu) / std).clamp(-4, 4)
        yield x.bfloat16(), z.bfloat16(), std, mask[i].repeat(2, 1)


def channels(parts, layers, coefficients):
    n = layers[0][0].size(2)
    pos = torch.arange(n, device="cuda")
    pos = rotation_table(pos[4:-4])
    for i, (x, z, std, sel) in enumerate(parts):
        w = coefficients[i]
        offset, scale = w.unbind(1)
        u = sel[:, :, None]
        b = torch.where(u, offset[:, 1, None], offset[:, 0, None])
        a = torch.where(u, scale[:, 1, None], scale[:, 0, None])
        y = x + ((a * z + b) * std).bfloat16()
        k, v, m = layers[i]
        k[0, :, 4:-4].copy_(rotary(y[:8, 4:-4], pos).bfloat16())
        v[0, :, 4:-4].copy_(y[8:, 4:-4])
    return layers


def measure(obj, kv, ids, extend):
    ids = ids.reshape(1, -1).cuda()
    n = ids.numel()
    cache = DynamicCache.from_legacy_cache(
        [(k[:, :, :-1], v[:, :, :-1]) for k, v in kv]
    )
    token = ids[:, -1:]
    # Continuation probes are transient. The packet stores only quantized KV residuals.
    tokens = []
    samples = [[] for _ in kv]
    stops = obj.model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, (tuple, list)) else [stops])

    with ExitStack() as stack:

        def hook(mod, args, kw, out):
            h = kw["hidden_states"]
            q = mod.q_norm(mod.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
            co, si = kw["position_embeddings"]
            a, b = q.chunk(2, -1)
            q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
            samples[mod.layer_idx].append(q[0, :, 0])

        for layer in obj.model.model.layers:
            h = layer.self_attn.register_forward_hook(hook, with_kwargs=True)
            stack.callback(h.remove)
        for t in range(32 if extend else obj.steps):
            tokens.append(token)
            pos = token.new_tensor([n - 1 + t])
            out = obj.model(
                input_ids=token,
                past_key_values=cache,
                cache_position=pos,
                position_ids=pos[None],
                attention_mask={"full_attention": None},
                use_cache=True,
                logits_to_keep=1,
            )
            p = out.logits[0, -1].float().softmax(-1)

            token = p.argmax().view(1, 1)
            if token.item() in stops:
                break

    def capture(width):

        obs = []
        stats = []
        for i, group in enumerate(samples):
            q = (
                torch.stack(group[:width], 0)
                .view(width, 8, 4, 128)
                .transpose(0, 1)
                .flatten(1, 2)
            )
            k, v = cache.layers[i].keys[0], cache.layers[i].values[0]
            k, v = k[:, : n - 1 + width], v[:, : n - 1 + width]
            logits = (q @ k.transpose(1, 2)).float() / 128**0.5
            right = logits[:, :, n - 1 :]
            pos = torch.arange(width, device=q.device)
            right.masked_fill_(
                pos.repeat_interleave(4)[:, None] < pos[None, :], -torch.inf
            )
            att = logits.softmax(-1)
            peak = att[:, :, :n].amax(1)
            strength = v[:, :n].float().norm(dim=-1)
            stats.append(peak * strength / strength.mean().clamp_min(1e-8))
            obs.append(
                (q, right.contiguous(), v[:, n - 1 :].clone(), att.bfloat16() @ v)
            )
        return torch.stack(stats), obs

    width = len(samples[0])
    peaks, obs = capture(min(width, obj.steps))
    full = obs if width <= obj.steps else capture(width)[1]
    return peaks, obs, full, torch.cat(tokens, dim=1)


def fit(layers, obs):
    records = []
    for (k, v, _), (q, right, end, target) in zip(layers, obs):
        logits = (q @ k[0, :, :-1].transpose(1, 2)).float() / 128**0.5
        prob = torch.cat([logits, right], -1).softmax(-1)
        resid = (
            target.float()
            - (prob.bfloat16() @ torch.cat([v[0, :, :-1], end], 1)).float()
        )
        a = prob[:, :, : k.size(2) - 1]
        design = torch.cat([a[:, :, :4], a[:, :, 4:-3].sum(-1, True), a[:, :, -3:]], 2)
        records.append((design, resid))
    return records


def solve(records, ridge):
    a, err = (torch.stack(t) for t in zip(*records))
    step = torch.arange(a.size(2), device=a.device) // 4
    w = torch.where(step < 2, 1.0, 0.15 / (step.float() - 1).clamp_min(1.0))
    at = (a * w[:, None]).transpose(-1, -2)
    mat = at @ a + torch.eye(8, device=a.device) * ridge
    return torch.linalg.solve_ex(mat, at @ err)[0]


def future_queries(obj, kv, ids):
    tok = obj.tok

    def tokens(t):
        return tok.encode(t, add_special_tokens=False)

    tail = tok.apply_chat_template(
        [{"role": "user", "content": "BODY"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("BODY")[1]
    n = ids.numel()
    seq = ids.flatten().tolist()

    # Mix instruction types and positions. No input matching or label access.
    def quote(f, length):
        start = int(f * n)
        return seq[start : start + length]

    prefixes = [
        tokens(
            "\n\nProvide a concise description of the text above. What happens and why? Include the important names and events."
            + tail
            + "The"
        ),
        tokens("\n\n請根據前文概括重點並指出文中的一項證據。" + tail + "這"),
        tokens(
            "\n\nWho or what is related to the following passage? Give a short answer.\n"
        )
        + quote(0.58, 25)
        + tokens(tail),
        tokens(
            "\n\nWhich item best represents the main idea? Write one choice only.\n1. "
        )
        + quote(0.12, 14)
        + tokens("\n2. ")
        + quote(0.37, 20)
        + tokens("\n3. ")
        + quote(0.84, 19)
        + tokens(tail),
        tokens(
            "\n\nExtract the material following this quote. Return the continuation without commentary:\n"
        )
        + quote(0.22, 18)
        + tokens(tail)
        + quote(0.22, 33)[18:],
        tokens("\n\nConsider these notes:\n")
        + quote(0.64, 43)
        + tokens("\n")
        + quote(0.43, 55)
        + tokens(
            "\n\nDoes the description fit the text? Give a brief justification."
            + tail
            + "Yes"
        ),
    ]
    parts = [[] for _ in kv]
    for s in prefixes:
        cache = DynamicCache.from_legacy_cache(kv)
        seq_ids = ids.new_tensor([s])
        with ExitStack() as stack:

            def observe(mod, args, kw, out, *, cache=cache):
                i = mod.layer_idx
                h = kw["hidden_states"]
                q = mod.q_norm(mod.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
                co, si = kw["position_embeddings"]
                a, b = q.chunk(2, -1)
                q = (q * co[:, None] + torch.cat((-b, a), -1) * si[:, None])[0].reshape(
                    8, 4, -1, 128
                )
                w = q.size(2)
                keep = torch.arange(0, w, 3, device=q.device)
                keep = torch.unique(
                    torch.cat([keep, torch.arange(max(0, w - 12), w, device=q.device)])
                )
                q = q[:, :, keep].flatten(1, 2)
                k = cache.layers[i].keys[0, :, n:]
                logits = (q @ k.transpose(1, 2)).float() / 128**0.5
                logits.masked_fill_(
                    torch.arange(w, device=q.device)[None, :] > keep.repeat(4)[:, None],
                    -torch.inf,
                )
                parts[i].append((q, logits.logsumexp(-1)))

            for block in obj.model.model.layers:
                handle = block.self_attn.register_forward_hook(
                    observe, with_kwargs=True
                )
                stack.callback(handle.remove)
            obj.model.model(input_ids=seq_ids, past_key_values=cache, use_cache=True)
        del observe, cache
    return [
        (torch.cat(u, 1), torch.cat(z, 1)) for u, z in (zip(*part) for part in parts)
    ]


def sample_future(obj, kv, ids):
    scores = []
    for (k, v), (q, z) in zip(kv, future_queries(obj, kv, ids)):
        logits = (q @ k[0].transpose(1, 2)).float() / 128**0.5
        total = logits.logsumexp(-1)
        prob = (logits - total[:, :, None]).exp()
        peak = (prob * (total - z).sigmoid()[:, :, None]).amax(1)
        strength = v[0].float().norm(dim=-1)
        scores.append(peak * strength / strength.mean().clamp_min(1e-6))
    return torch.stack(scores)


def stats(layers):
    return torch.stack(
        [
            torch.stack(
                [x[0, :, 4:-4].float().square().mean(1).sqrt() for x in pair[:2]]
            )
            for pair in layers
        ]
    )


def calibrate(layers, scales, coeff):
    for i, pair in enumerate(layers):
        for j, x in enumerate(pair[:2]):
            off, mul = coeff[i, j].unbind(0)
            y = x[0, :, 4:-4]
            update = (off * scales[i, j]).bfloat16()[:, None] + mul.bfloat16()[
                :, None
            ] * y
            y.add_(update)
    return layers


def signature(kv, queries):
    features = []
    for (k, _), q in zip(kv, queries):
        # Same four GQA queries as the final input position.
        q = q[0, :, -1].reshape(8, 4, 128)
        a = ((q @ k[0].transpose(1, 2)).float() / 128**0.5).softmax(-1)
        fields = [a[:, :, :4].sum(-1), a[:, :, -64:].sum(-1), a.square().sum(-1)]
        features.append(torch.stack(fields, 2).clamp_min(1e-6).log())
    return torch.stack(features).flatten()


def demand(kv, queries, params):
    return (signature(kv, queries) @ params[:-1] + params[-1]).item()


def normalized(obj, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    return ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)


def lloyd(z):
    # Retain the canonical INT4 decoder. Find a least-squares scale for each
    # group with range -7...8; initialize several scale alternatives.
    z = z.reshape(len(z), -1, 1, 64)
    step = z.abs().amax(-1, True).clamp_min(1e-7) / 7
    step = step * z.new_tensor([0.70, 0.82, 0.91, 1.0, 1.07]).view(1, 1, -1, 1)
    for _ in range(4):
        c = (z / step).round().clamp(-7, 8)
        step = (
            (z * c).sum(-1, True) / c.square().sum(-1, True).clamp_min(1.0)
        ).clamp_min(1e-7)
    step = step.half()
    c = (z / step).round().clamp(-7, 8)
    losses = (c * step - z).square().sum(-1)
    take = losses.argmin(-1, keepdim=True)
    scales = step.squeeze(-1).gather(-1, take)
    codes = (((z.squeeze(2) / scales).round().clamp(-7, 8) + 7).byte()).flatten(1)
    return (codes[:, ::2] + 16 * codes[:, 1::2]).cpu(), scales.squeeze(-1).cpu()


def deproject(x, pos):
    co, si = pos
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * co + b * si, b * co - a * si), -1)


def replace(core, side):
    ((fields, _), extra), offsets = core
    return ((fields, side), extra), offsets


def directions(obj, kv, restored, scores):
    n = kv[0][0].size(2)
    pos = rotation_table(torch.arange(n, device="cuda"))
    # Diagonal normal equations for each token, in units of normalized PCA features.
    num = torch.zeros(n, obj.dim, device="cuda")
    denom = torch.zeros_like(num)
    for i, ((k, v), (kh, vh, _)) in enumerate(zip(kv, restored)):
        raw = torch.cat(
            [deproject(k[0].float() - kh[0].float(), pos), v[0].float() - vh[0].float()]
        )
        err = (raw @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
        mag = err.square().mean(-1).sqrt().clamp_min(1.0e-4)
        err = err * (3.0 / mag).clamp_max(1.0)[:, :, None]
        m = obj.params["map"][i]
        diag = m.float().square().view(16, 128, -1).sum(1)

        w = (scores[i] / scores[i][:, 4:-4].mean(-1, True).clamp_min(1e-10)).clamp(0.25, 4.0).pow(obj.imp_w)
        w = torch.cat([w, 1.0 * w])
        a = (err * w[:, :, None]).transpose(0, 1).reshape(n, -1)
        num += (a.bfloat16() @ m).float()
        denom += w.T.contiguous() @ diag
    dz = num / denom.clamp_min(0.03) / obj.params["sigma"]
    dz[:4] = 0
    dz[-4:] = 0
    return dz.clamp(-2, 2)


def archive_size(packet):
    stream = io.BytesIO()
    torch.save(packet, stream)
    return stream.tell()


def pack_bytes(x):
    plain = x.contiguous().numpy().tobytes()
    h = zlib.compressobj(1, zlib.DEFLATED, 15, 8, zlib.Z_HUFFMAN_ONLY)
    data = h.compress(plain) + h.flush()
    if len(data) >= len(plain):
        return False, x
    return True, torch.frombuffer(bytearray(data), dtype=torch.uint8)


def unpack_bytes(pair, dtype, shape, bank=None):
    if len(pair) == 5:
        return latent_decode(pair, shape, bank)
    if len(pair) == 4:
        return nibble_decode(pair, shape, bank)
    coded, x = pair
    if not coded:
        return x
    return torch.frombuffer(bytearray(zlib.decompress(x.numpy())), dtype=dtype).view(
        shape
    )


def pack_wire(packet):
    (((counts, edge, s, mask, k, v, g), (code, step)), (idx, detail, scale)), offset = (
        packet
    )
    gaps = torch.cat([idx[:1], idx[1:] - idx[:-1]])
    index = torch.frombuffer(
        bytearray(zlib.compress(gaps.numpy(), 1)), dtype=torch.uint8
    )
    fields = (counts, pack_bytes(edge), s, mask, k, v, g)
    return (
        (fields, (pack_bytes(code), step)),
        (index, pack_bytes(detail), scale),
    ), offset


def unpack_wire(wire):
    (((counts, e, s, mask, k, v, g), (code, step)), (index, d, scale)), offset = wire
    edge = unpack_bytes(e, torch.int8, (36, 2, 8, 8, 128))
    code = unpack_bytes(code, torch.uint8, (-1, 128))
    idx = torch.frombuffer(
        bytearray(zlib.decompress(index.numpy())), dtype=torch.int32
    ).cumsum(0, dtype=torch.int32)
    detail = unpack_bytes(d, torch.uint8, (-1, 2, 4, 16))
    fields = (counts, edge, s, mask, k, v, g)
    return ((fields, (code, step)), (idx, detail, scale)), offset


def capacity(wire, n):
    return max(
        0, min(48, (147456 * n * 10 // 1766 - archive_size(wire) - 4096) // (288 * 74))
    )


def encode_delta(idx, x):
    x = x.reshape(*idx.shape, 4, 32)
    scale = (x.abs().amax(-1, True).clamp_min(1.0e-5) / 7).half()
    val = ((x / scale).round().clamp(-7, 7) + 7).byte()
    return idx.short().cpu(), (val[..., ::2] + 16 * val[..., 1::2]).cpu(), scale.cpu()


def add_delta(layers, block, alpha=1.0):
    if block is not None:
        idx, data, scale = block
        idx = idx.cuda().long()
        data = data.cuda()
        q = torch.stack([data % 16, data // 16], -1).flatten(-2)
        delta = ((q.float() - 7) * scale.cuda()).flatten(-2)
        h = torch.arange(8, device=delta.device)[:, None]
        for i, (_, v, _) in enumerate(layers):
            item = v[0, h, idx[i]].float() + alpha * delta[i]
            v[0, h, idx[i]] = item.bfloat16()
    return layers


def continuation_fit(layers, obs, count, ridge, emphasis):
    basis = []
    target = []
    ids = []
    for (k, v, _), (q, right, end, y) in zip(layers, obs):
        n = k.size(2) - 1
        logits = (q @ k[0, :, :n].transpose(1, 2)).float() / 128**0.5
        a = torch.cat([logits, right], -1).softmax(-1)
        err = y.float() - (a.bfloat16() @ torch.cat([v[0, :, :n], end], 1)).float()
        a = a[:, :, :n]
        # Cover the maxima across all teacher time steps, including the first.
        t = torch.arange(a.size(1), device=a.device) // 4
        w = (1 + t.float()).pow(-emphasis)
        priority = (a.square() * w[:, None]).sum(1)
        idx = priority.topk(count, dim=1).indices
        basis.append(a.gather(-1, idx[:, None].expand(-1, a.size(1), -1)))
        ids.append(idx)
        target.append(err)
    design = torch.stack(basis)
    residual = torch.stack(target)
    wt = design.transpose(-1, -2) * w
    reg = ridge * torch.eye(count, device=design.device)
    sol = torch.linalg.solve_ex(wt @ design + reg, wt @ residual)[0]
    return encode_delta(torch.stack(ids), sol)


def local_logits(model, kv, tokens):
    cache = _ProbeCache(kv, drop_last=True, single=True)
    out = model(
        input_ids=tokens,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=tokens.size(1),
    )
    return out.logits[0].float().log_softmax(-1)


def fit_cost(model, layers, tokens, goal):
    pred = local_logits(model, layers, tokens)
    kl = (goal.exp() * (goal - pred)).sum(1)
    missed = (goal.argmax(1) != pred.argmax(1)).float()
    err = kl + 0.15 * missed
    return (0.35 * err[:4].mean() + 0.65 * err.mean()).item()


def online_fit(obj, kv, layers, tokens, obs, full, count):
    # Compare candidate V updates by replaying the same inputs at the same positions.
    goal = local_logits(obj.model, kv, tokens)
    best = fit_cost(obj.model, layers, tokens, goal)
    result = None
    choices = [(full, 5e-5, 0.5), (full, 1e-5, 1.5), (obs, 3e-4, 0.5), (obs, 4e-5, 2.0)]
    for probe, ridge, exponent in choices:
        block = continuation_fit(layers, probe, count, ridge, exponent)
        trial = add_delta([(k, v.clone(), m) for k, v, m in layers], block)
        loss = fit_cost(obj.model, trial, tokens, goal)
        del trial
        if loss < best:
            result, best = block, loss
    return result


def ans_tables(freq):
    # Low 12 bits store the start of an interval. The upper bits store its length.
    freq = freq.cuda().int().reshape(-1, 256)
    start = freq.cumsum(1, dtype=torch.int32) - freq
    enc = (freq << 12) + start
    symbols = torch.arange(256, device=freq.device, dtype=torch.int32)
    lookup = (enc << 8) | symbols[None]
    dec = torch.repeat_interleave(
        lookup.flatten(), freq.flatten(), output_size=freq.size(0) * 4096
    )
    return enc.flatten(), dec


def ans_rows(counts, lanes):
    widths = torch.tensor(counts, dtype=torch.int32, device="cpu").flatten()
    total = int(widths.sum())
    groups = torch.repeat_interleave(
        torch.arange(288, device="cuda", dtype=torch.int32),
        widths.cuda(),
        output_size=total,
    )
    chan = torch.arange(15, device="cuda", dtype=torch.int32)
    rows = (groups[:, None] * 15 + chan).flatten()
    pad = (-rows.numel()) % lanes
    if pad:
        rows = torch.nn.functional.pad(rows, (0, pad))
    return rows.view(-1, lanes), total, pad


def ans_encode(counts, k, v, gains, enc, initial=None):
    # Each lane operates on its own unsigned 32-bit state in [2^16,2^32).
    # Split the flat stream into rounds. One renormalization emits at most one word.
    lanes = 4096 if initial is None else len(initial) // 2
    rows, _, pad = ans_rows(counts, lanes)
    gain = torch.frombuffer(
        bytearray(zlib.decompress(gains.numpy())), dtype=torch.uint8
    )
    data = torch.cat([k, v, gain[:, None]], 1).flatten().cuda()
    if pad:
        data = torch.nn.functional.pad(data, (0, pad))
    entry = enc[rows * 256 + data.view_as(rows).int()]
    if initial is None:
        state = torch.full((lanes,), 65536, device="cuda", dtype=torch.long)
    else:
        # A full-width interval is the identity transform on a state.
        if pad:
            entry[-1, -pad:] = 4096 << 12
        state = (initial.view(torch.int16).cuda().long() & 65535) | 65536
    freq = (entry >> 12).long()
    start = entry & 4095
    emitted = torch.empty_like(entry)
    for j in range(len(rows) - 1, -1, -1):
        f = freq[j]
        active = state >= (f << 20)
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode="floor")
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return state.int().cpu(), words.cpu()


def ans_decode(counts, packed, dec, seeded=False):
    seed, words = packed
    rows, total, pad = ans_rows(counts, len(seed))
    base = rows * 4096
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    decoded = torch.empty(rows.shape, device="cuda", dtype=torch.uint8)
    for j in range(len(rows)):
        m = state.int() & 4095
        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        if seeded and pad and j == len(rows) - 1:
            u[-pad:] = state[-pad:]
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    data = decoded.flatten()[: 15 * total].view(total, 15).cpu()
    k, v, g = data.split([8, 6, 1], dim=1)
    gains = torch.frombuffer(
        bytearray(zlib.compress(g.contiguous().numpy(), 1)), dtype=torch.uint8
    )
    return k.contiguous(), v.contiguous(), gains, state.short().view(torch.uint8).cpu()


def scale_encode(s, step, scale):
    flat = torch.cat([s.flatten(), step.flatten(), scale.flatten()])
    fields = flat.view(torch.uint8).view(-1, 2).T.contiguous().numpy()
    return torch.frombuffer(bytearray(zlib.compress(fields, 1)), dtype=torch.uint8)


def scale_decode(blob, n):
    planes = torch.frombuffer(
        bytearray(zlib.decompress(blob.numpy())), dtype=torch.uint8
    )
    flat = planes.view(2, -1).T.contiguous().view(torch.float16).flatten()
    s = 36 * 2 * 8 * 8
    return (
        flat[:s].view(36, 2, 8, 8, 1),
        flat[s : s + 4 * n].view(n, 4),
        flat[s + 4 * n :].view(-1, 2, 4, 1),
    )


def wire185(obj, packet):
    (
        (((counts, _edge, s, mask, k, v, g), (code, step)), (idx, detail, scale)),
        offset,
    ) = packet
    gaps = torch.cat([idx[:1], idx[1:] - idx[:-1]])
    index = torch.frombuffer(
        bytearray(zlib.compress(gaps.numpy(), 1)), dtype=torch.uint8
    )
    ans = ans_encode(counts, k, v, g, obj.params["enc"])
    if sum(t.nbytes for t in ans) >= k.nbytes + v.nbytes + g.nbytes:
        ans = (k, v, g)
    edge_blob = None
    steps = scale_encode(s, step, scale)
    return (
        counts,
        edge_blob,
        mask,
        ans,
        steps,
        len(step),
        pack_bytes(code),
        index,
        pack_bytes(detail),
        offset,
    )


def standardize_bytes(x):
    return torch.frombuffer(bytearray(x), dtype=torch.uint8)


def best_compress(x):
    # Compare raw, LZ and byte-Huffman coding on the same contiguous bytes.
    y = x.contiguous().numpy().tobytes()
    first = zlib.compress(y, 1)
    h = zlib.compressobj(1, zlib.DEFLATED, 15, 8, zlib.Z_HUFFMAN_ONLY)
    second = h.compress(y) + h.flush()
    best = first if len(first) < len(second) else second
    return (
        (True, standardize_bytes(best))
        if len(best) < len(y)
        else (False, standardize_bytes(y))
    )


def plain_bytes(y, dtype, shape):
    flag, arr = y
    if flag:
        arr = standardize_bytes(zlib.decompress(arr.numpy()))
    return arr.view(dtype).reshape(shape)


def boundary_prediction(pred, n, s):
    # Predict in pre-RoPE coordinates, then rotate to each actual position.
    # Evaluate on CPU using the same function in both processes.
    pos = torch.tensor([0, 1, 2, 3, n - 4, n - 3, n - 2, n - 1], device="cpu")
    x = pred.float().clone()
    x[:, 0] = rotary(x[:, 0], pos)
    return (x / s.float()).nan_to_num().round().clamp(-127, 127).to(torch.int8)


def boundary_pack(edge, center, pred, n, s):
    est = boundary_prediction(pred, n, s)
    sub = edge - est
    chunks = []
    for j in range(2):
        for start, end in [(0, 3), (3, 4), (4, 8)]:
            raw = edge[:, j, :, start:end]
            diff = raw - center[:, j] if not start else sub[:, j, :, start:end]
            # Compare per-layer blocks in a single compressed stream.
            a = best_compress(raw)
            b = best_compress(diff)
            chunks.append((True, b) if b[1].nbytes < a[1].nbytes else (False, a))
    return chunks


def boundary_unpack(chunks, center, pred, n, s, bank=None):
    p = boundary_prediction(pred, n, s)
    if len(chunks) == 3:
        p[:, :, :, 3:] = edge_decode(chunks[2], p, edge_laws(), ans_tables, bank)
        for j, (use, blob) in enumerate(chunks[:2]):
            codes = plain_bytes(blob, torch.int8, (36, 8, 3, 128))
            p[:, j, :, :3] = codes + center[:, j] if use else codes
        return p
    p[:, :, :, :3] = center
    for j in range(2):
        for off, (start, end) in enumerate([(0, 3), (3, 4), (4, 8)]):
            use, blob = chunks[j * 3 + off]
            delta = plain_bytes(blob, torch.int8, (36, 8, end - start, 128))
            part = p[:, j, :, start:end]
            if use:
                part.add_(delta)
            else:
                part.copy_(delta)
    return p


def mask_tables(counts, n):
    # The number of selected positions is known to the decoder per head.
    p = np.asarray(counts, dtype=np.float64).reshape(288, 1) / n
    t = (
        np.unpackbits(np.arange(256, dtype=np.uint8).reshape(256, 1), axis=1)
        .sum(1)
        .astype(np.float64)
    )
    w = (p**t) * (1 - p) ** (8 - t)
    # Deterministic largest-remainder normalization of a byte model.
    weights = np.rint(w * 1.0e10).astype(np.int64)
    total = weights.sum(1, keepdims=True)
    norm = weights * 3840
    freq = norm // total + 1
    miss = 4096 - freq.sum(1, keepdims=True)
    order = (-(norm % total)).argsort(axis=1, kind="stable").argsort(axis=1)
    freq += order < miss
    return torch.from_numpy(freq)


def mask_encode(counts, n, mask):
    x = np.frombuffer(zlib.decompress(mask.numpy()), np.uint8)
    cols = np.packbits(np.unpackbits(x).reshape(288, n), axis=1)
    width = cols.shape[1]
    values = torch.from_numpy(cols).cuda().long()
    freq = mask_tables(counts, n).cuda().int()
    start = freq.cumsum(1, dtype=torch.int32) - freq
    lanes = 4
    pad = (-width) % lanes
    if pad:
        values = torch.nn.functional.pad(values, (0, pad))
    # Each head has four independent states, always using its own mass function.
    f = (
        freq.gather(1, values)
        .view(288, -1, lanes)
        .transpose(0, 1)
        .reshape(-1, 288 * lanes)
        .long()
    )
    st = start.gather(1, values).view(288, -1, lanes).transpose(0, 1).reshape_as(f)
    state = torch.full((288 * lanes,), 65536, device="cuda", dtype=torch.long)
    emit = torch.empty_like(st)
    for i in range(len(st) - 1, -1, -1):
        active = state >= (f[i] << 20)
        emit[i] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        t = torch.div(u, f[i], rounding_mode="floor")
        state = (t << 12) + u - t * f[i] + st[i]
    ans = state.int().cpu(), emit[emit >= 0].short().cpu()
    return ans if sum(z.nbytes for z in ans) < mask.nbytes else mask


def mask_decode(counts, n, mask, bank=None):
    if isinstance(mask, tuple) and len(mask) == 4:
        if isinstance(mask[2], int) and mask[2] == n:
            return quick_unbitmap(counts, n, mask, bank)
        return decode_bitmap(counts, n, mask, bank)
    if isinstance(mask, torch.Tensor):
        return mask
    initial, words = mask
    state = initial.cuda().long() & 4294967295
    lanes = len(state) // 288
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    dec = ans_tables(mask_tables(counts, n))[1]
    base = (
        torch.arange(288, device="cuda", dtype=torch.int32).repeat_interleave(lanes)
        * 4096
    )
    width = (n + 7) // 8
    out = torch.empty(
        ((width + lanes - 1) // lanes, len(state)), device="cuda", dtype=torch.uint8
    )
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    for i in range(len(out)):
        m = state.int() & 4095
        entry = dec[base + m]
        out[i] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    arr = out.view(-1, 288, lanes).transpose(0, 1).reshape(288, -1).cpu().numpy()
    raw = np.packbits(np.unpackbits(arr, axis=1)[:, :n])
    return standardize_bytes(zlib.compress(raw, 1))


def block_pack(block):
    if block is not None and len(block) == 2:
        return tuple(block_pack(x) for x in block)
    if block is None:
        return None
    idx, code, scale = block
    s = scale.flatten().view(torch.uint8).view(-1, 2).T
    return idx, best_compress(code), best_compress(s)


def block_unpack(block):
    if block is not None and len(block) == 2:
        return tuple(block_unpack(x) for x in block)
    if block is None:
        return None
    idx, blob, side = block
    code = plain_bytes(blob, torch.uint8, (*idx.shape, 4, 16))
    s = (
        plain_bytes(side, torch.uint8, (2, -1))
        .T.contiguous()
        .flatten()
        .view(torch.float16)
    )
    return idx, code, s.reshape(*idx.shape, 4, 1)


def pack_exact(obj, inner, block):
    (((_num, edge, s, _m, _k, _v, _g), (_code, _step)), _detail), _off = inner
    counts, _edge, mask, ans, steps, n, side, index, d, offset = wire185(obj, inner)
    pred = boundary_pack(edge, obj.params["center"], obj.params["predictor"], n, s)
    mask = mask_encode(counts, n, mask)
    return (counts, pred, mask, ans, steps, n, side, index, d, offset), block_pack(
        block
    )


def unpack_exact(obj, packet):
    (counts, pred, mask, ans, steps, n, code, index, d, offset), block = packet
    # Undo all accepted fields in reverse order. Never modify the packet.
    bank = ans[0].clone() if len(ans) == 2 else None
    detail = unpack_bytes(d, torch.uint8, (-1, 2, 4, 16), bank)
    side = unpack_bytes(code, torch.uint8, (-1, 128), bank)
    sparse = mask_decode(counts, n, mask, bank)
    s, step, scale = scale_decode(steps, n)
    edge = boundary_unpack(
        pred, obj.params["center"], obj.params["predictor"], n, s, bank
    )
    if bank is not None:
        if len(offset) == 3 and isinstance(offset[2], torch.Tensor):
            k, v, g, prefix = copy_decode(
                obj.params, counts, (side, step), sparse, (bank, ans[1]), offset[2]
            )
        else:
            k, v, g, prefix = ans_decode(
                counts, (bank, ans[1]), obj.params["dec"], len(offset) == 3
            )
    else:
        k, v, g = ans
    if len(offset) == 3:
        (flag, rest), shift_scale, _ = offset
        offset = (flag, torch.cat((prefix, rest))), shift_scale
    shift, shift_scale = offset[:2]
    offset = (
        (
            shift
            if isinstance(shift, torch.Tensor)
            else plain_bytes(shift, torch.int8, (36, 8, 128))
        ),
        shift_scale,
    )
    idx = (
        standardize_bytes(zlib.decompress(index.numpy()))
        .view(torch.int32)
        .cumsum(0, dtype=torch.int32)
    )
    fields = counts, edge, s, sparse, k, v, g
    inner = (
        (
            (fields, (side, step)),
            (idx, detail, scale),
        ),
        offset,
    )
    return inner, block_unpack(block)


def nibble_model(hist):
    # The two 4-bit marginal histograms avoid fitting a sparse joint table.
    # Quantize the 256-product distribution to small integers exactly.
    a, b = hist.cuda().long().square().unbind(1)
    w = ((a[:, :, None] + 1) * (b[:, None, :] + 1)).reshape(-1, 256)
    total = w.sum(1, keepdim=True)
    norm = w * 3840
    freq = norm // total + 1
    miss = 4096 - freq.sum(1, keepdim=True)
    order = (-(norm % total)).argsort(dim=1, stable=True).argsort(dim=1)
    return (freq + (order < miss)).int()


def nibble_encode(x, lanes=2048, bank=None):
    d = x.flatten().view(-1, 128).cuda().long()
    count = torch.zeros(128, 2, 16, dtype=torch.int32, device=d.device)
    digits = torch.stack([d >> 4, d & 15], 2).permute(1, 2, 0)
    count.scatter_add_(2, digits, torch.ones_like(digits, dtype=torch.int32))
    hist = count.float().sqrt().round().byte().cpu()
    prob = nibble_model(hist)
    base = prob.cumsum(1, dtype=torch.int32) - prob
    pad = (-d.numel()) % lanes
    if pad:
        d = torch.nn.functional.pad(d, (0, 0, 0, pad // 128))
    freq = prob.gather(1, d.T).T.contiguous().view(-1, lanes).long()
    start = base.gather(1, d.T).T.contiguous().view(-1, lanes)
    state = (
        torch.full((lanes,), 65536, device="cuda", dtype=torch.long)
        if bank is None
        else (bank[:lanes].cuda().long() & 4294967295)
    )
    emitted = torch.empty_like(start)
    for j in range(len(start) - 1, -1, -1):
        f = freq[j]
        active = state >= (f << 20)
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode="floor")
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return len(x), hist, state.int().cpu(), words.cpu()


def nibble_decode(pair, shape, bank=None):
    count, hist, seed, words = pair
    if isinstance(seed, int):
        seed = bank[:seed]
    lanes = len(seed)
    freq = nibble_model(hist)
    lookup = ((freq << 12) + freq.cumsum(1, dtype=torch.int32) - freq) << 8
    lookup = lookup | torch.arange(256, device=freq.device, dtype=torch.int32)[None]
    dec = torch.repeat_interleave(
        lookup.flatten(), freq.flatten(), output_size=128 * 4096
    )
    base = (torch.arange(lanes, device=freq.device, dtype=torch.int32) % 128) * 4096
    steps = (count * 128 + lanes - 1) // lanes
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    decoded = torch.empty((steps, lanes), device="cuda", dtype=torch.uint8)
    for j in range(steps):
        m = state.int() & 4095
        entry = dec[base + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]

    if bank is not None:
        bank[:lanes].copy_(state.int().cpu())
    return decoded.flatten()[: count * 128].view(shape).cpu()


def compact_wire(obj, wire, payload):
    # Preserve all allocation decisions. Only re-code logical fields once
    # the final corrections have been chosen.
    fields = list(wire)
    # The next stream begins at the previous stream's terminal state.
    bank = None
    shift, scale = fields[-1]
    flag, raw = best_compress(shift)
    fields[-1] = (flag, raw), scale
    if len(wire[3]) == 2:
        bank = wire[3][0].clone()
        fields[3] = (bank, wire[3][1])
        take = 16384 if len(raw) >= 16384 and fields[5] >= 7168 else 8192
        if len(raw) >= take:
            new, table = copy_encode(
                obj.params, payload[0][0][0], payload[0][0][1], raw[:take]
            )
            if new[1].nbytes + 2048 + take >= wire[3][1].nbytes + bank.nbytes:
                take = 8192
                counts, _, _, _, k, v, gains = payload[0][0][0]
                new = ans_encode(counts, k, v, gains, obj.params["enc"], raw[:take])
                table = True
            if new[1].nbytes + 512 + take < wire[3][1].nbytes + bank.nbytes:
                fields[3] = new
                bank = new[0]
                fields[-1] = (flag, raw[take:].clone()), scale, table

    def handoff(packet):
        new_state = packet[-2]
        if bank is None:
            return packet
        return (*packet[:-2], len(new_state), packet[-1])

    def accept(packet):
        if bank is not None:
            bank[: len(packet[-2])].copy_(packet[-2])

    edge, step = payload[0][0][0][1:3]
    est = boundary_prediction(obj.params["predictor"], fields[5], step)
    encoded = edge_encode(edge, est, edge_laws(), bank)
    bundle = fields[1][0], fields[1][3], handoff(encoded)
    if archive_size(bundle) < archive_size(fields[1]):
        accept(encoded)
        fields[1] = bundle
    # Use the token counts across KV heads as a second marginal of the sparse mask.
    candidate = encode_bitmap(fields[0], fields[5], payload[0][0][0][3], bank=bank)
    if archive_size(handoff(candidate)) < archive_size(fields[2]):
        accept(candidate)
        fields[2] = handoff(candidate)
    for j, x in [(6, payload[0][0][1][0]), (8, payload[0][1][1])]:
        if 2000 <= len(x) <= 32767:
            candidate = nibble_encode(x, bank=bank)
            if j == 6:
                other = latent_encode(x, bank=bank)
                if archive_size(handoff(other)) < archive_size(handoff(candidate)):
                    candidate = other
            if archive_size(handoff(candidate)) < archive_size(fields[j]):
                accept(candidate)
                fields[j] = handoff(candidate)
    return tuple(fields)


def mask_model(degrees, heights):
    # Quantized odds relative to the available fraction of the column.
    mult = degrees.astype(np.int64)[:, None]
    k = np.arange(289, dtype=np.int64)[None, :]
    left = (65535 - mult) * np.maximum(heights[:, None] - k, 0)
    right = mult * k
    total = np.maximum(left + right, 1)
    p = (4096 * right + total // 2) // total
    return np.where(
        k == 0, 0, np.where(k >= heights[:, None], 4096, p.clip(1, 4095))
    ).astype(np.int32)


def encode_bitmap(counts, n, mask, lanes=1024, order=1, bank=None):
    rows = np.array(counts).reshape(-1)
    perm = (order * rows).argsort(kind="stable")
    x = np.unpackbits(np.frombuffer(zlib.decompress(mask.numpy()), np.uint8)).reshape(
        -1, n
    )[perm]
    heights = np.arange(len(perm), 0, -1, dtype=np.int64)
    remain = x[::-1].cumsum(0, dtype=np.int32)[::-1]
    index = remain + 289 * np.arange(len(perm), dtype=np.int32)[:, None]
    hist = np.bincount(index.ravel(), minlength=len(perm) * 289).reshape(len(perm), 289)
    positive = np.arange(289, dtype=np.float64)[None, :]
    negative = (heights[:, None] - positive).clip(min=0)
    lo = np.full(len(perm), 1, dtype=np.int64)
    hi = np.full(len(perm), 65534, dtype=np.int64)
    for _ in range(16):
        mid = (lo + hi) // 2
        w = mid[:, None] * positive
        p = w / (w + (65535 - mid[:, None]) * negative)
        choose = (p * hist).sum(1) >= rows[perm]
        hi = np.where(choose, mid, hi)
        lo = np.where(choose, lo, mid + 1)
    prob = mask_model(hi, heights).ravel()[index]
    freq = np.where(x > 0, prob, 4096 - prob)
    start = np.where(x > 0, 4096 - prob, 0)
    pad = (-n) % lanes
    freq = np.pad(freq, ((0, 0), (0, pad)), constant_values=4096).reshape(-1, lanes)
    start = np.pad(start, ((0, 0), (0, pad))).reshape(-1, lanes)
    state = (
        np.full(lanes, 65536, dtype=np.int64)
        if bank is None
        else bank[:lanes].numpy().astype(np.int64) & 4294967295
    )
    stream = np.empty_like(freq, dtype=np.int32)
    for j in range(len(freq) - 1, -1, -1):
        f = freq[j].astype(np.int64)
        emit = state >= (f << 20)
        stream[j] = np.where(emit, state & 65535, -1)
        u = np.where(emit, state >> 16, state)
        q = u // f
        state = (q << 12) + u - q * f + start[j]
    info = (
        np.concatenate([hi, remain[0]])
        .astype(np.uint16)
        .view(np.uint8)
        .reshape(-1, 2)
        .T.copy()
    )
    return (
        order,
        torch.frombuffer(bytearray(zlib.compress(info, 1)), dtype=torch.uint8),
        torch.from_numpy(state.astype(np.int32)),
        torch.from_numpy(stream[stream >= 0].astype(np.int16)),
    )


def decode_bitmap(counts, n, packet, bank=None):
    order, meta, initial, words = packet
    rows = np.array(counts).reshape(-1)
    perm = (order * rows).argsort(kind="stable")
    height = np.arange(len(perm), 0, -1, dtype=np.int64)
    hints = (
        np.frombuffer(zlib.decompress(meta.numpy()), dtype=np.uint8)
        .reshape(2, -1)
        .T.copy()
        .view(np.uint16)
        .flatten()
    )
    tables = mask_model(hints[: len(perm)], height)
    if isinstance(initial, int):
        initial = bank[:initial]
    state = initial.numpy().astype(np.int64) & 4294967295
    lanes = len(state)
    remain = np.pad(hints[len(perm) :].astype(np.int32), (0, (-n) % lanes)).reshape(
        -1, lanes
    )
    out = np.empty((len(perm), *remain.shape), dtype=np.uint8)
    at = 0
    stream = words.numpy().astype(np.int32) & 65535
    for k, i in enumerate(perm):
        q = 4096 - tables[k, remain]
        for j, t in enumerate(q):
            m = state & 4095
            bit = m >= t
            out[i, j] = bit
            remain[j] -= bit
            f = np.where(bit, 4096 - t, t)
            u = (state >> 12) * f + m - t * bit
            need = u < 65536
            size = np.count_nonzero(need)
            u[need] = (u[need] << 16) + stream[at : at + size]
            at += size
            state = u
    assert at == len(stream) and not remain.any()
    if bank is None:
        assert (state == 65536).all()
    else:
        bank[:lanes].copy_(torch.from_numpy(state.astype(np.int32)))
    bits = np.packbits(out.reshape(len(perm), -1)[:, :n])
    return torch.frombuffer(bytearray(zlib.compress(bits, 1)), dtype=torch.uint8)


def edge_laws():
    # Symmetric wrapped residuals; a choice between thin and heavy tails.
    d = np.arange(256, dtype=np.float64)
    d = np.minimum(d, 256 - d)[None, :]
    scales = (2.0 ** (np.arange(-8, 32) / 4))[:, None]
    w = np.concatenate(
        [
            np.exp(-d / scales),
            np.exp(-0.5 * (d / scales) ** 2),
            (1 + (d / scales) ** 2) ** (-1.5),
            np.ones_like(d),
        ],
        axis=0,
    )
    probs = w / w.sum(1, keepdims=True)
    # Normalize with at least one ANS slot per possible signed byte.
    lo = np.zeros((len(w), 1))
    hi = np.full_like(lo, 4096.0)
    for _ in range(18):
        m = (lo + hi) / 2
        small = np.maximum(1, probs * m).sum(1, keepdims=True) <= 4096
        lo = np.where(small, m, lo)
        hi = np.where(small, hi, m)
    counts = np.maximum(1, probs * lo)
    freq = counts.astype(np.int64)
    left = 4096 - freq.sum(1, keepdims=True)
    rank = (freq - counts).argsort(axis=1, kind="stable").argsort(axis=1)
    return torch.from_numpy(freq + (rank < left))


def edge_encode(raw, pred, table, bank=None):
    original = raw[:, :, :, 3:].reshape(-1, 128).cuda()
    diff = original - pred[:, :, :, 3:].reshape(-1, 128).cuda()
    data = torch.stack([original, diff], 1).byte().long()
    freq_table = table.cuda().int()
    hist = torch.zeros((*data.shape[:2], 256), device=data.device, dtype=torch.int32)
    hist.scatter_add_(2, data, torch.ones_like(data, dtype=torch.int32))
    score = hist.float() @ freq_table.float().log().T
    pick = score.flatten(1).argmax(-1)
    model = pick % len(table)
    symbol = data[torch.arange(len(data), device=data.device), pick // len(table)]
    start_table = freq_table.cumsum(1, dtype=torch.int32) - freq_table
    lanes = 8192 if bank is not None and len(bank) >= 8192 else 1024
    freq = freq_table[model[:, None], symbol].view(-1, lanes).long()
    start = start_table[model[:, None], symbol].view(-1, lanes)
    state = (
        torch.full((lanes,), 65536, device="cuda", dtype=torch.long)
        if bank is None
        else (bank[:lanes].cuda().long() & 4294967295)
    )
    emitted = torch.empty_like(start)
    for j in range(len(start) - 1, -1, -1):
        f = freq[j]
        active = state >= (f << 20)
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode="floor")
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return pick.byte().cpu(), state.int().cpu(), words.cpu()


def edge_decode(packed, pred, table, make_tables, bank=None):
    pick, seed, words = packed
    if isinstance(seed, int):
        seed = bank[:seed]
    model = pick.cuda().int()
    lanes = len(seed)
    base = ((model % len(table)) * 4096)[:, None].expand(-1, 128).reshape(-1, lanes)
    dec = make_tables(table)[1]
    steps = base.size(0)
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    decoded = torch.empty((steps, lanes), device="cuda", dtype=torch.uint8)
    for j in range(steps):
        m = state.int() & 4095
        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]

    if bank is not None:
        bank[:lanes].copy_(state.int().cpu())
    v = decoded.flatten().view(-1, 128).to(torch.int8)
    which = model >= len(table)
    add = pred[:, :, :, 3:].reshape(-1, 128).cuda()
    return (v + which[:, None] * add).cpu().view(36, 2, 8, 5, 128)


def previous_rows(side, bits):
    # Nearest earlier positions in the same head among the 64 closest latents.
    # Round in FP64 then use integer-valued dot products and an explicit tie break.
    code, step = side
    n = len(code)
    x = code.cuda()
    x = (
        torch.stack([x % 16, x // 16], -1).flatten(1).double() - 7
    ) * step.cuda().repeat_interleave(64, 1).double()
    x = (
        (x * (384 / x.norm(dim=1, keepdim=True).clamp_min(1.0e-5)))
        .round()
        .clamp(-120, 120)
        .float()
    )
    idx = torch.arange(n, device=x.device, dtype=torch.long)
    order = []
    for j in range(0, n, 512):
        y = x[j : j + 512] @ x.T
        y.masked_fill_(idx[None, :] >= idx[j : j + 512, None], -200000)
        if n <= 16384:
            # Map the masked score -1 to INT32_MIN before the 14-bit tie break.
            rank = (y.int().clamp(-1, 262142) - 131071) * 16384 + idx.int()
            top = rank.topk(64, dim=1).values
            order.append(((top.long() >> 14) + 131071) * 65536 + (top & 16383))
        else:
            order.append(((y.long() << 16) + idx).topk(64, dim=1).values)
    order = torch.cat(order, 0)
    scores = order >> 16
    positions = order & 65535
    mask = (
        torch.from_numpy(
            np.unpackbits(np.frombuffer(zlib.decompress(bits.numpy()), np.uint8))
        )
        .cuda()
        .reshape(288, n)
    )
    loc = mask.flatten().cumsum(0, dtype=torch.int32).view_as(mask) * mask
    row, col = mask.nonzero(as_tuple=True)
    ids = loc[row[:, None], positions[col]]
    score = scores[col].masked_fill(ids == 0, -200001)
    pick = torch.where(score >= 0, 64 - torch.arange(64, device=ids.device), 0)
    vals, hits = pick.topk(4, dim=1)
    near = ids.gather(1, hits).long() - 1
    sim = score.gather(1, hits)
    cls = torch.where(
        vals > 0, (row[:, None] // 48) * 12 + sim.clamp(0, 147455) // 12288, 72
    )
    return near.clamp_min(0), cls


def intervals(table, cls, pad, lanes):
    # Fit disjoint slots in parent order, keeping at least 4096 in the
    # ordinary alphabet for every possible 12-bit boundary.
    left = torch.full((len(cls), 2), 16384, dtype=torch.int32, device=cls.device)
    marks = []
    for j, c in enumerate(cls.unbind(1)):
        rate = table[j, c].int()
        left = (left - ((left * rate + 8192) >> 14)).clamp_min(4096)
        marks.append(left)
    k, v = torch.stack(marks, -1).unbind(1)
    limits = torch.cat(
        [
            k[:, None].expand(-1, 8, -1),
            v[:, None].expand(-1, 6, -1),
            k.new_full((len(k), 1, 4), 16384),
        ],
        1,
    )
    return torch.nn.functional.pad(
        limits.flatten(0, 1), (0, 0, 0, pad), value=16384
    ).view(-1, lanes, 4)


def copy_encode(params, fields, side, initial):
    counts, _, _, mask, k, v, gains = fields
    parent, cls = previous_rows(side, mask)
    lanes = len(initial) // 2
    rows, _total, pad = ans_rows(counts, lanes)
    gain = torch.frombuffer(
        bytearray(zlib.decompress(gains.numpy())), dtype=torch.uint8
    )
    symbols = torch.cat([k, v, gain[:, None]], 1).cuda()
    # Estimate conditional copy probabilities only on symbols still unmatched.
    available = torch.ones_like(symbols, dtype=torch.bool)
    tables = []
    for j, c in enumerate(cls.unbind(1)):
        hit = (symbols == symbols[parent[:, j]]) & available
        sample = torch.stack(
            [
                available[:, :8].sum(1),
                available[:, 8:14].sum(1),
                hit[:, :8].sum(1),
                hit[:, 8:14].sum(1),
            ],
            1,
        )
        hist = torch.zeros(73, 4, device=c.device, dtype=torch.int32)
        hist.index_add_(0, c, sample.int())
        count, yes = hist.long().chunk(2, dim=1)
        rate = (yes * 16384 + count // 2) // count.clamp_min(1)
        rate = torch.where((rate >= 320) & (count >= 64), rate, 0).clamp_max(12288)
        rate[72] = 0
        tables.append(rate.short())
        prob = rate[c]
        available[:, :8] &= ~(hit[:, :8] & (prob[:, :1] > 0))
        available[:, 8:14] &= ~(hit[:, 8:14] & (prob[:, 1:] > 0))
    table = torch.stack(tables)
    borders = intervals(table, cls, pad, lanes)
    table = table.cpu()
    width = borders[:, :, 3]
    data = torch.nn.functional.pad(symbols.flatten(), (0, pad)).view_as(rows)
    entry = params["enc"][rows * 256 + data.int()]
    lo = entry & 4095
    hi = lo + (entry >> 12)
    start = (lo * width + 4095) >> 12
    end = (hi * width + 4095) >> 12
    for j in range(3, -1, -1):
        same = torch.nn.functional.pad(
            (symbols == symbols[parent[:, j]]).flatten(), (0, pad)
        ).view_as(rows)
        high = borders[:, :, j - 1] if j else 16384
        low = borders[:, :, j]
        use = same & (low < high)
        start = torch.where(use, low, start)
        end = torch.where(use, high, end)
    freq = (end - start).long()
    if pad:
        start[-1, -pad:] = 0
        freq[-1, -pad:] = 16384
    state = (initial.view(torch.int16).cuda().long() & 65535) | 65536
    emitted = torch.empty_like(entry)
    for j in range(len(rows) - 1, -1, -1):
        f = freq[j]
        active = state >= (f << 18)
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode="floor")
        state = (quotient << 14) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return (state.int().cpu(), words.cpu()), table


def copy_decode(params, counts, side, mask, packed, table):
    seed, words = packed
    parent, cls = previous_rows(side, mask)
    rows, total, pad = ans_rows(counts, len(seed))
    borders = intervals(table.cuda(), cls, pad, len(seed))
    width = borders[:, :, 3].contiguous()
    bounds = torch.nn.functional.pad(borders, (1, 0), value=16384)
    lanes = torch.arange(len(seed), device=cls.device)
    base = rows * 4096
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    decoded = torch.empty(rows.shape, device="cuda", dtype=torch.int16)
    dec = params["dec"]
    for j in range(len(rows)):
        m = state.int() & 16383
        w = width[j]
        pred = m >= w
        # The smallest rank matching the interval is the parent of this symbol.
        choice = (m[:, None] < borders[j]).sum(1).clamp_max(3)
        z = torch.div(m << 12, w, rounding_mode="floor").clamp_max(4095)
        entry = dec[base[j] + z]
        decoded[j] = torch.where(pred, 256 + choice, entry & 255)
        lo = (entry >> 8) & 4095
        hi = lo + ((entry >> 20) & 4095)
        start = torch.where(pred, bounds[j, lanes, choice + 1], (lo * w + 4095) >> 12)
        freq = (
            torch.where(pred, bounds[j, lanes, choice], (hi * w + 4095) >> 12) - start
        )
        u = (state >> 14) * freq + m - start
        if pad and j == len(rows) - 1:
            u[-pad:] = state[-pad:]
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    # Resolve only the sparse subset that are references, with independent
    # parent choices per channel. All references point to earlier rows.
    data = decoded.flatten()[: 15 * total].view(total, 15)
    row, col = (data >= 256).nonzero(as_tuple=True)
    ptr = parent[row, data[row, col].long() - 256]
    slot = torch.empty((total, 15), device=data.device, dtype=torch.int32)
    slot[row, col] = torch.arange(len(ptr), device=data.device, dtype=torch.int32)
    for _ in range(len(side[0]).bit_length()):
        # Clamp the lookup on terminal rows by looking up the current slot.
        target = torch.where(data[ptr, col] >= 256, ptr, row)
        ptr = ptr[slot[target, col].long()]
    data[row, col] = data[ptr, col]
    k, v, g = data.byte().cpu().split([8, 6, 1], dim=1)
    gain = torch.frombuffer(
        bytearray(zlib.compress(g.contiguous().numpy(), 1)), dtype=torch.uint8
    )
    return k.contiguous(), v.contiguous(), gain, state.short().view(torch.uint8).cpu()


def latent_parents(x):
    # One causal link per shared code. Transmit the link, no floating point
    # similarity calculation is needed when reading the stream.
    a = x.flatten(1).float()
    n = len(a)
    norm = a.square().sum(1)
    pos = torch.arange(n, device=x.device)
    refs = []
    for i in range(0, n, 512):
        cost = norm - 2 * (a[i : i + 512] @ a.T)
        cost.masked_fill_(pos[None, :] >= pos[i : i + 512, None], torch.inf)
        refs.append(cost.argmin(-1))
    return torch.cat(refs)


def latent_classes(c):
    col = torch.arange(128, device=c.device)
    return torch.where(c[:, None] > 0, 127 + c[:, None].long(), col[None, :])


def latent_plan(x):
    d = x.cuda()
    a = torch.stack([d >> 4, d & 15], 2)
    n = len(a)
    parent = latent_parents(a)
    residual = (a - a[parent]) & 15
    sd = (((residual.float() + 8) % 16 - 8).square().mean((1, 2))).sqrt()
    cutoff = sd.new_tensor([0.35, 0.70, 1.05, 1.4, 1.75, 2.1, 2.5])
    group = 1 + (sd[:, None] > cutoff).sum(1)
    dist = (residual[:, :, 0] * 16 + residual[:, :, 1]).long()
    cls = torch.zeros_like(parent)
    cols = torch.arange(128, device=d.device)

    def fit(data, ix):
        hist = torch.zeros((136 * 16, 2), device=d.device, dtype=torch.int32)
        cells = 16 * latent_classes(ix)[:, :, None] + data.long()
        hist.scatter_add_(
            0,
            cells.flatten(0, 1),
            torch.ones_like(cells.flatten(0, 1), dtype=torch.int32),
        )
        return hist.view(136, 16, 2).transpose(1, 2)

    # Fit marginal laws for literal and residual symbols, then price each
    # optional link against transmitting the row literally.
    def to_hist(count):
        h = count.float().sqrt()
        return (
            (h * (240 / h.amax((1, 2), keepdim=True).clamp_min(240)))
            .round()
            .byte()
            .cpu()
        )

    count = fit(a, cls)
    count[128:] = fit(residual, group)[128:]
    cost = -nibble_model(to_hist(count)).float().log2()
    saving = (cost[cols, d.long()] - cost[127 + group[:, None], dist]).sum(1)
    use = (saving > 20) & (torch.arange(n, device=d.device) > 0)
    cls = torch.where(use, group, 0)
    digits = torch.where(use[:, None, None], residual, a)
    hist = to_hist(fit(digits, cls))
    offset = (torch.arange(n, device=d.device) - parent) * use
    meta = torch.cat([cls.byte(), offset.short().view(torch.uint8)]).cpu()
    blob = standardize_bytes(zlib.compress(meta.numpy(), 1))
    return (digits[:, :, 0] * 16 + digits[:, :, 1]).long(), cls, hist, blob


def latent_encode(x, lanes=2048, bank=None):
    d, cls, hist, blob = latent_plan(x)
    prob = nibble_model(hist)
    base = prob.cumsum(1, dtype=torch.int32) - prob
    pad = (-d.numel()) % lanes
    if pad:
        d = torch.nn.functional.pad(d, (0, 0, 0, pad // 128))
        cls = torch.nn.functional.pad(cls, (0, pad // 128))
    tables = latent_classes(cls)
    freq = prob[tables, d].view(-1, lanes).long()
    start = base[tables, d].view(-1, lanes)
    state = (
        torch.full((lanes,), 65536, device="cuda", dtype=torch.long)
        if bank is None
        else (bank[:lanes].cuda().long() & 4294967295)
    )
    emitted = torch.empty_like(start)
    for j in range(len(start) - 1, -1, -1):
        f = freq[j]
        active = state >= (f << 20)
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode="floor")
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return len(x), hist, blob, state.int().cpu(), words.cpu()


def latent_decode(pair, shape, bank=None):
    count, hist, blob, seed, words = pair
    if isinstance(seed, int):
        seed = bank[:seed]
    lanes = len(seed)
    steps = (count * 128 + lanes - 1) // lanes
    meta = standardize_bytes(zlib.decompress(blob.numpy())).cuda()
    cls = meta[:count].int()
    delta = meta[count:].clone().view(torch.int16).long()
    cls = torch.nn.functional.pad(cls, (0, steps * lanes // 128 - count))
    base = (latent_classes(cls) * 4096).int().view(-1, lanes)
    freq = nibble_model(hist)
    lookup = ((freq << 12) + freq.cumsum(1, dtype=torch.int32) - freq) << 8
    lookup = lookup | torch.arange(256, device=freq.device, dtype=torch.int32)[None]
    dec = torch.repeat_interleave(
        lookup.flatten(), freq.flatten(), output_size=136 * 4096
    )
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    decoded = torch.empty((steps, lanes), device="cuda", dtype=torch.uint8)
    for j in range(steps):
        m = state.int() & 4095
        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]

    if bank is not None:
        bank[:lanes].copy_(state.int().cpu())
    raw = decoded.flatten()[: count * 128].view(count, 128)
    x = torch.stack([(raw >> 4), raw & 15], 2)
    idx = torch.arange(count, device=x.device)
    parent = idx - delta
    root = delta == 0
    # Stop at a literal. At each step add the accumulated deltas up to
    # the next unresolved link. Addition is in Z/16 per channel.
    value = torch.where(root[:, None, None], 0, x)
    for _ in range(count.bit_length()):
        value = (value + value[parent]) & 15
        parent = parent[parent]
    x = (value + x[parent]) & 15
    return ((x[:, :, 0] * 16 + x[:, :, 1]).view(shape)).cpu()


def coded_mask(payload):
    ((fields, _), detail), _ = payload
    raw = np.frombuffer(zlib.decompress(fields[3].numpy()), dtype=np.uint8)
    core = torch.from_numpy(np.unpackbits(raw).reshape(36, 8, -1)).cuda().bool()
    core[:, :, :4] = core[:, :, -4:] = True
    core.view(-1)[detail[0].cuda().long()] = True
    return core


def lexical_rows(ids):
    """Losslessly identify equivalence classes of positions, without vocabulary IDs."""
    raw = ids.detach().cpu().reshape(-1).numpy()
    _, groups = np.unique(raw, return_inverse=True)
    return torch.from_numpy(groups.astype(np.int16))


def share_budget(rank, groups, power):
    """Expected gain of a group representative versus an independent row.

    For a transferable fraction rho^2 of squared error, one selected row
    saves rho^2 times the sum of scores squared of matching occurrences.
    Additional selections save only the remaining unpredictable parts.
    The longest matching left context determines the nested fraction.
    """
    if not power:
        return rank
    score = rank.flatten(0, 1).clamp_min(0)
    expected = score.square()
    for group, rho2 in zip(groups, (0.075, 0.15, 0.28, 0.44, 0.55)):
        # Credit only the largest remaining opportunity in each group.
        members = group[None].expand_as(score)
        peak = torch.zeros_like(score).scatter_reduce_(1, members, score, reduce="amax")
        winner = score == peak.gather(1, members)
        total = torch.zeros_like(score, dtype=torch.float64).scatter_add_(
            1, members, expected.double()).float()
        bundled = total.gather(1, members) * winner
        expected.lerp_(bundled, min(0.99, power * rho2))
    return torch.where(rank > 0, expected.sqrt().reshape_as(rank), rank)


def nearby_contexts(obj, side, core):
    """Find reusable positions from the decoded packet alone.

    Compare the current token and a local window in the global latent
    representation. The relative pattern of the selected PQ heads supplies
    a second signal of a position's role in the document. Compute in blocks
    so neither pass needs the square matrix of all pairwise similarities.
    """
    n = core.size(2)
    f = torch.nn.functional.normalize
    z = normalized(obj, side) * obj.params["sigma"].float().sqrt()
    z = f(z - z.mean(0, True), dim=-1)
    # Causal history plus the local right boundary (known article only).
    padded = torch.nn.functional.pad(z, (0, 0, 5, 1))
    previous = padded[4:-2]
    following = padded[6:]
    earlier = sum(padded[j:j + n] for j in range(4))
    role = core.flatten(0, 1).T.float()
    rate = role.mean(0, True)
    role = (role - rate) / (rate + 0.01).pow(0.25)
    context = torch.cat([
        z,
        obj.context_prev * previous,
        obj.context_left * f(earlier, dim=-1),
        obj.context_next * following,
        obj.context_mask * f(role, dim=-1),
    ], -1)
    context = f(context, dim=-1).half()
    donor = core.any((0, 1))
    donor[:4] = donor[-4:] = False
    candidates, similarities = [], []
    width = min(obj.neighborhood, n)
    index = torch.arange(n, device=core.device, dtype=torch.int32)
    invalid = ~donor
    for start in range(0, n, 512):
        stop = min(n, start + 512)
        # Round to fixed bins and break ties by position. Quantized cosine
        # scores and keys fit in signed int32 for N <= 16384.
        dot = (context[start:stop] @ context.T).float()
        dot.masked_fill_(invalid[None], -1)
        dot[:, start:stop].fill_diagonal_(-1)
        key = (dot * 32768).round().int() * n + index
        pick = key.topk(width, sorted=False).indices
        candidates.append(pick)
        similarities.append(dot.gather(1, pick))
    return torch.cat(candidates), torch.cat(similarities)


def neighbor_average(obj, support, index, similarity, innovation):
    """Mix a few coded neighbors separately for each KV head."""
    available = support[:, index]
    score = similarity[None].expand_as(available).masked_fill(~available, -1)
    top, offset = score.topk(min(obj.donors, index.size(-1)), sorted=True)
    source = index[None].expand_as(available).gather(2, offset)
    valid = (top >= obj.min_similarity) & ~support[:, :, None]
    w = (top.masked_fill(~valid, -1e4) * obj.sharpness).softmax(-1) * valid
    # Never use another imputed row as a source. Limit temporary gathers
    # to one neighbor per position regardless of the size of the shortlist.
    out = torch.zeros_like(innovation)
    for slot in range(w.size(2)):
        pos = source[:, :, slot].repeat(2, 1)[:, :, None]
        item = innovation.gather(1, pos.expand_as(innovation))
        out.addcmul_(item, w[:, :, slot].repeat(2, 1)[:, :, None])
    peak = top[:, :, 0]
    bucket = (peak >= 0.43).long() + (peak >= 0.70).long()
    return out, bucket.repeat(2, 1), valid[:, :, 0].repeat(2, 1)


def transfer_rows(obj, layers, side, core, *, kv=None, score=None, scale=None):
    """Regress the missing residual on the neighboring residual estimate.

    Each slope is shared by a layer, KV head, stream type (K or V) and
    similarity band. The 36 x 16 x 3 int8 slopes are the only per-document
    side information. No labels, donor lists or original token IDs are sent.
    """
    index, similarity = nearby_contexts(obj, side, core)
    pos = rotation_table(torch.arange(core.size(2), device=core.device))
    fill = torch.tensor([0.1 * obj.fill] * 8 + [obj.vfill] * 8, device=core.device)[:, None, None]
    coefficients = []
    if scale is not None:
        scale = scale.cuda()
    for i, ((k, v, _), prediction) in enumerate(zip(layers, shared(obj, side))):
        obs = torch.cat([rotary(k[0], pos, True), v[0].float()])
        innovation = obs - obj.params["mean"][i, :, None] - prediction * fill
        delta, band, valid = neighbor_average(obj, core[i], index, similarity, innovation)
        if kv is not None:
            target = torch.cat([rotary(kv[i][0][0], pos, True), kv[i][1][0].float()])
            basis = obj.params["basis"][i].float()
            error = (target - obs) @ basis
            step = delta @ basis
            w = score[i] / score[i, :, 4:-4].mean(-1, True).clamp_min(1e-8)
            w = w.sqrt().clamp(0.25, 4.0).repeat(2, 1) * valid

            def pool(x):
                return torch.stack([(x * (band == b)).sum(1) for b in range(3)], 1)

            numer = pool(w * (error * step).sum(-1))
            denom = pool(w * step.square().sum(-1))
            size = pool(w)
            coeff = numer / denom.clamp_min(1e-8) * (size / (size + 3))
            encoded = (coeff.nan_to_num().clamp(-0.15, 1.25) * 100).round().to(torch.int8)
            coefficients.append(encoded)
        else:
            strength = (scale[i].float() / 100).gather(1, band) * obj.repeat_mix
            adjusted = obs + strength[:, :, None] * delta
            key = rotary(adjusted[:8], pos).bfloat16()
            value = adjusted[8:].bfloat16()
            change = valid & (strength != 0)
            k[0].copy_(torch.where(change[:8, :, None], key, k[0]))
            v[0].copy_(torch.where(change[8:, :, None], value, v[0]))
    if kv is not None:
        return torch.stack(coefficients).cpu()


def fast_wire(obj, payload):
    """Seed a wide rANS stream with the raw per-document INT8 shifts.

    Charge every final state and encoded word once. Edge, bitmap and
    latent passes reuse the same state bank and are decoded in reverse.
    """
    ((fields, (code, step)), (idx, detail, scale)), (shift, shift_scale) = payload
    counts, edge, s, mask, k, v, gains = fields
    n = len(code)
    lanes = 16384 if n > 8192 else 8192
    raw = shift.contiguous().view(torch.uint8).flatten()
    if obj.copy_codes:
        ans, table = copy_encode(obj.params, fields, (code, step), raw[:2 * lanes])
    else:
        ans = ans_encode(counts, k, v, gains, obj.params["enc"], raw[:2 * lanes])
        table = True
    bank = ans[0]
    offset = (False, raw[2 * lanes:].clone()), shift_scale, table
    gaps = torch.cat([idx[:1], idx[1:] - idx[:-1]])
    indexes = standardize_bytes(zlib.compress(gaps.numpy(), 1))
    steps = scale_encode(s, step, scale)
    pred = boundary_prediction(obj.params["predictor"], n, s)
    delta = edge[:, :, :, :3] - obj.params["center"]
    left = tuple((True, best_compress(delta[:, j])) for j in range(2))

    def handoff(data):
        state = data[-2]
        bank[:len(state)].copy_(state)
        return (*data[:-2], len(state), data[-1])

    marked = handoff(edge_encode(edge, pred, edge_laws(), bank))
    sparse = handoff(quick_bitmap(counts, n, mask, bank))
    latent = handoff(latent_encode(code, lanes=lanes, bank=bank))
    return (counts, (*left, marked), sparse, ans, steps, n, latent,
            indexes, (False, detail), offset)


def quick_bitmap(counts, n, mask, bank):
    # Process all token positions concurrently, one range update per head.
    rows = np.array(counts).reshape(-1)
    perm = rows.argsort(kind="stable")
    bits = np.unpackbits(np.frombuffer(zlib.decompress(mask.numpy()), np.uint8))
    x = torch.from_numpy(bits.reshape(288, n)[perm]).cuda()
    remain = x.flip(0).cumsum(0, dtype=torch.int32).flip(0)
    degrees = remain.long()
    histogram = torch.zeros(288, 289, device="cuda", dtype=torch.int32)
    histogram.scatter_add_(1, degrees, torch.ones_like(remain))
    hist = histogram.cpu().numpy()
    heights = np.arange(288, 0, -1, dtype=np.int64)
    positive = np.arange(289, dtype=np.float64)[None, :]
    negative = (heights[:, None] - positive).clip(min=0)
    lo = np.full(288, 1, dtype=np.int64)
    hi = np.full(288, 65534, dtype=np.int64)
    for _ in range(16):
        mid = (lo + hi) // 2
        w = mid[:, None] * positive
        p = w / (w + (65535 - mid[:, None]) * negative)
        choose = (p * hist).sum(1) >= rows[perm]
        hi = np.where(choose, mid, hi)
        lo = np.where(choose, lo, mid + 1)
    model = torch.from_numpy(mask_model(hi, heights)).cuda()
    prob = model.gather(1, degrees)
    freq = torch.where(x.bool(), prob, 4096 - prob).long()
    start = torch.where(x.bool(), 4096 - prob, 0)
    state = bank[:n].cuda().long() & 4294967295
    stream = torch.empty_like(start)
    for j in range(287, -1, -1):
        f = freq[j]
        emit = state >= (f << 20)
        stream[j] = torch.where(emit, state & 65535, -1)
        u = torch.where(emit, state >> 16, state)
        q = u // f
        state = (q << 12) + u - q * f + start[j]
    info = np.concatenate([hi, remain[0].cpu().numpy()]).astype(np.uint16)
    meta = info.view(np.uint8).reshape(-1, 2).T.copy()
    return (1, standardize_bytes(zlib.compress(meta, 1)),
            state.int().cpu(), stream[stream >= 0].short().cpu())


def quick_unbitmap(counts, n, packet, bank):
    _, meta, lanes, words = packet
    rows = np.array(counts).reshape(-1)
    perm = rows.argsort(kind="stable")
    height = np.arange(288, 0, -1, dtype=np.int64)
    hints = np.frombuffer(zlib.decompress(meta.numpy()), dtype=np.uint8)
    info = hints.reshape(2, -1).T.copy().view(np.uint16).flatten()
    tables = torch.from_numpy(mask_model(info[:288], height)).cuda()
    remain = torch.from_numpy(info[288:].astype(np.int64)).cuda()
    state = bank[:lanes].cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device=state.device, dtype=torch.int32)
    out = torch.empty((288, n), device=state.device, dtype=torch.uint8)
    for k, i in enumerate(perm):
        t = 4096 - tables[k, remain]
        m = state.int() & 4095
        bit = m >= t
        out[int(i)] = bit
        remain -= bit.long()
        f = torch.where(bit, 4096 - t, t)
        u = (state >> 12) * f + m - t * bit
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        state = torch.where(need, (u << 16) + stream[at + rank], u)
        at = at + rank[-1]
    bank[:lanes].copy_(state.int().cpu())
    return standardize_bytes(zlib.compress(np.packbits(out.cpu().numpy()), 1))


def pq_plan(counts, device, width=128):
    """Right-pad each head separately without interleaving its coded rows."""
    sizes = np.array(counts).flatten()
    tiles = (sizes + width - 1) // width
    heads = torch.from_numpy(np.repeat(np.arange(288), tiles)).to(device)
    shift = np.cumsum(tiles * width - sizes) - (tiles * width - sizes)
    padded = torch.arange(len(heads) * width, device=device).view(-1, width)
    padded = padded - torch.from_numpy(shift).to(device)[heads, None]
    total = int(sizes.sum())
    compact = torch.arange(total, device=device) + torch.from_numpy(np.repeat(shift, sizes)).to(device)
    return padded.clamp_max_(total - 1), compact, heads


def pq_coordinates(obj, heads, j, syms):
    params = obj.params
    layer = heads // 8
    slot = heads % 8 + 8 * j
    book = params["values" if j else "keys"][layer, heads % 8]
    idx = syms.transpose(1, 2).long().unsqueeze(-1).expand(-1, -1, -1, book.size(-1))
    z = book.gather(2, idx).permute(0, 2, 3, 1).flatten(2)
    raw = torch.nn.functional.pad(z.float(), (0, 128 - z.size(2))) * params["scale"][layer, slot, None]
    return raw @ params["rotate"][layer, slot].float().transpose(1, 2)


def gram_groups(labels):
    # A sorted pair of L-gram IDs gives the same equivalence relation and
    # row order as sorting the original 2L-gram token tuples lexicographically.
    groups = [labels.long()]
    n = len(labels)
    for width in (1, 2, 4, 8):
        prev = groups[-1].numpy()
        key = np.pad(prev[:-width] + 1, (width, 0)) * (n + 1) + prev
        _, index = np.unique(key, return_inverse=True)
        groups.append(torch.from_numpy(index.reshape(-1)).long())
    return torch.stack(groups).cuda()


def dynamic_affine(j, x, coef, kept, popularity):
    y = x[0, :, 4:-4]
    st = y.float().square().mean(1, True).clamp_min(1.e-10).sqrt()
    a, b, c, d, e, f = coef[j].unbind(0)
    # Interpolate channel-wise corrections by the availability of a PQ
    # refinement and the density of other heads also refined at this token.
    g = kept[:, :, None]
    offset = a[:, None] + g * b[:, None] + popularity * c[:, None]
    factor = d[:, None] + g * e[:, None] + popularity * f[:, None]
    y.add_((offset * st + factor * y).bfloat16())
    return x


def corrected(layers, mask, params):
    density = mask[:, :, 4:-4].float().sum((0, 1))
    density = ((density - density.mean()) / density.std().clamp_min(2)).clamp(-2, 2)[None, :, None]
    output = []
    for i, row in enumerate(layers):
        m = mask[i, :, 4:-4].float()
        output.append(tuple(dynamic_affine(j, x, params[i], m, density) for j, x in enumerate(row[:2])))
    return output


def complete_prompt(tok, ids):
    # Match the complete assistant header from the non-thinking chat template.
    # A long document with a high concentration of terminal attention alone
    # must still use the delayed-query path.
    text = tok.apply_chat_template(
        [{"role": "user", "content": "BODY"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    tail = text.partition("BODY")[2]
    if not tail.startswith("<|im_end|>\n<|im_start|>assistant\n"):
        return False
    suffix = tok.encode(tail, add_special_tokens=False)
    return bool(suffix) and torch.equal(ids[0, -len(suffix):], ids.new_tensor(suffix))


def direct_packet(obj, kv, ids, obs, mass, tokens, labels):
    n = ids.numel()
    # The inexpensive candidate uses only merged rows and the last KV pair.
    # If it changes any greedy choice, use a second, joint eviction/precision
    # allocation. Check the bytes of the entire packet, including metadata.
    for retry in range(1 + int(obj.direct_retry)):
        wire = sparse_encode(obj, kv, obs, mass, n, retry)
        packet = "direct", wire
        if archive_size(packet) * obj.direct_floor <= n * 147456 and check_sparse(
            obj.model, wire, tokens, labels, obj.direct_sequential
        ):
            return packet
    return None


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


def stretch_hooks(model, stack, capture_output):
    """Reuse q_norm and attention inputs. Batch the RoPE math after probing."""
    layers = model.model.layers
    samples = [[] for _ in layers]
    outputs = [[] for _ in layers]
    phases = []

    def key_angles(mod, args, kw, output):
        co, si = kw["position_embeddings"]
        phases.append((co.reshape(-1, 128), si.reshape(-1, 128)))

    def record(group):
        def capture(mod, args, out):
            group.append(out.reshape(-1, 32, 128))

        return capture

    def before(group):
        def capture(mod, args):
            group.append(args[0].reshape(-1, 32, 128))

        return capture

    for j, layer in enumerate(layers):
        attn = layer.self_attn
        stack.callback(attn.q_norm.register_forward_hook(record(samples[j])).remove)
        if capture_output:
            stack.callback(attn.o_proj.register_forward_pre_hook(before(outputs[j])).remove)
    stack.callback(layers[0].self_attn.register_forward_hook(key_angles, with_kwargs=True).remove)
    return samples, outputs, phases


def stretch_observations(recording, cache, n, direct=False, student=False):
    """Return equations in time-major GQA order, with causal suffix logits."""
    samples, outputs, phases = recording
    co, si = (torch.cat(xs, 0)[:, None] for xs in zip(*phases))
    width = len(co)
    pos = torch.arange(width, device=co.device)
    future = pos.repeat_interleave(4)[:, None] < pos[None, :]
    observations, mass = [], []
    for i, group in enumerate(samples):
        x = torch.cat(group, 0)
        a, b = x.chunk(2, -1)
        q = x * co + torch.cat((-b, a), -1) * si
        q = q.view(width, 8, 4, 128).transpose(0, 1).flatten(1, 2)
        key, value = cache.suffix[i]
        end = value[0].contiguous()
        if direct:
            # Only short answers need the entire prefix for the mass fit.
            k = torch.cat((cache.layers[i].keys[0], key[0]), dim=1)
            v = torch.cat((cache.layers[i].values[0], end), dim=1)
            logits = (q @ k.transpose(1, 2)).float() / 128**.5
            right = logits[:, :, n - 1:]
            right.masked_fill_(future, -torch.inf)
            target = logits.softmax(-1).bfloat16() @ v
            mass.append(logits[:, :, :n - 1].logsumexp(-1))
            del k, v, logits
        else:
            # Only the suffix competes with the fitted prefix equations.
            right = (q @ key[0].contiguous().transpose(1, 2)).float() / 128**.5
            right.masked_fill_(future, -torch.inf)
            target = None if student else torch.cat(outputs[i], 0).view(
                width, 8, 4, 128).transpose(0, 1).flatten(1, 2)
        observations.append((q, right.contiguous(), end, target))
    return observations, torch.cat(mass) if mass else None


def direct_probe(obj, kv, ids, extend):
    ids = ids.reshape(1, -1).cuda()
    n = ids.numel()
    cache = _PassageCache(kv)
    token = ids[:, -1:]
    teacher, labels, tokens = [], [], []
    stops = obj.model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, (tuple, list)) else [stops])
    count = obj.direct_steps
    if extend:
        count = max(count, min(obj.stretch_steps, obj.stretch_work // n))
    ended = False
    with ExitStack() as stack:
        recording = stretch_hooks(obj.model, stack, extend)
        steps = min(96, count)
        positions = torch.arange(n - 1, n - 1 + steps, device=ids.device, dtype=ids.dtype)
        for t in range(steps):
            tokens.append(token)
            pos = positions[t:t + 1]
            out = obj.model(
                input_ids=token,
                past_key_values=cache,
                cache_position=pos,
                position_ids=pos[None],
                attention_mask={"full_attention": torch.ones(
                    1, 32, 1, n + t, dtype=torch.bool, device=ids.device)},
                use_cache=True,
                logits_to_keep=1,
            )
            token = out.logits[0, -1].argmax().view(1, 1)
            labels.append(token)
            if extend:
                teacher.append(out.logits[0, -1])
            if token.item() in stops:
                ended = True
                break
    if not extend and not ended:
        return None
    direct = ended and len(tokens) <= obj.direct_steps
    obs, mass = stretch_observations(recording, cache, n, direct=direct)
    goal = torch.stack(teacher).float().log_softmax(-1) if extend else None
    return obs, mass, torch.cat(tokens, dim=1), torch.cat(labels, dim=1)[0], goal, ended


def stretch_student(model, layers, tokens):
    """One forced forward with the actual pruned KV, excluding holdout."""
    n = layers[0][0].size(2)
    cache = _PassageCache(layers)
    with ExitStack() as stack:
        recording = stretch_hooks(model, stack, False)
        model.model(input_ids=tokens, past_key_values=cache, use_cache=True)
    return stretch_observations(recording, cache, n, student=True)[0]

# Each 128-channel vector uses four FP16 scales. Row costs include both K and V.
PRECISIONS = (2, 4, 8)
ROW_BYTES = (0, 80, 144, 272)


def scalar_code(x, bits):
    # Mid-rise two-bit quantization, mid-tread for four and eight bits.
    z = x.float().unflatten(-1, (4, 32))
    center = 1.5 if bits == 2 else (1 << (bits - 1)) - 1
    if bits == 2:
        step = z.square().mean(-1, True).sqrt()
    else:
        step = z.abs().amax(-1, True) / center
    for _ in range(2 if bits < 8 else 0):
        a = (z / step.clamp_min(1e-7) + center).round().clamp(0, 2**bits - 1) - center
        step = (a * z).sum(-1, True) / a.square().sum(-1, True).clamp_min(1)
    step = step.clamp(1e-7, 65504).half()
    codes = (z / step + center).round().clamp(0, 2**bits - 1).byte()
    approx = ((codes.float() - center) * step).flatten(-2).bfloat16()
    return approx, codes, step


def put_rows(x, bits):
    _, codes, scales = scalar_code(x, bits)
    codes = codes.unflatten(-1, (-1, 8 // bits))
    y = codes[..., 0]
    for j in range(1, 8 // bits):
        y = y | (codes[..., j] << (j * bits))
    return y.contiguous().cpu(), scales.cpu()


def get_rows(data, bits):
    codes, scales = data
    codes = codes.cuda()
    center = 1.5 if bits == 2 else (1 << (bits - 1)) - 1
    z = torch.stack([(codes >> j) & (2**bits - 1) for j in range(0, 8, bits)], -1)
    return ((z.flatten(-2).float() - center) * scales.cuda()).flatten(-2).bfloat16()


def price_rows(errors, budget, fixed):
    # For each head find the smallest price making the discrete choices fit.
    # Precision upgrades and extra rows draw from exactly the same byte pool.
    cost = errors.new_tensor(ROW_BYTES)
    allowed = [0, *([PRECISIONS.index(fixed) + 1] if fixed else [1, 2, 3])]
    e = errors[:, :, allowed]
    b = cost[allowed]
    scale = e.amax((1, 2), keepdim=True).clamp_min(1e-20)
    e = e / scale
    low = e.new_full((len(e), 1, 1), -70.0)
    high = torch.zeros_like(low)
    for _ in range(20):
        mid = (low + high) * 0.5
        pick = (e + mid.exp2() * b).argmin(-1)
        fits = (b[pick].sum(-1) <= budget)[:, None, None]
        low, high = torch.where(fits, low, mid), torch.where(fits, mid, high)
    pick = (e + high.exp2() * b).argmin(-1)
    return pick if not fixed else pick * allowed[1]


def distortion(k, v, obs, count):
    q, right, _, target = obs
    logits = (q @ k.transpose(1, 2)).float() / 128**0.5
    z = torch.logaddexp(logits.logsumexp(-1), right.logsumexp(-1))
    p = (logits - z.unsqueeze(-1)).exp()
    # Shortlist more locations than could fit even at the minimum rate.
    salience = p.amax(1) * v.float().square().mean(-1).sqrt().clamp_min(1e-7)
    idx = salience.topk(count, dim=1).indices
    sel = idx[:, :, None].expand(-1, -1, 128)
    key = k.gather(1, sel)
    value = v.gather(1, sel)
    loc = idx[:, None].expand(-1, p.size(1), -1)
    p = p.gather(2, loc)
    logits = logits.gather(2, loc)
    y, x = target.float(), value.float()
    # Exact isolated change of one attention response, including the change
    # in softmax denominator. Compute pairwise norms without a [H,Q,S,D] tensor.
    d = (
        x.square().sum(-1)[:, None]
        + y.square().sum(-1, True)
        - 2 * (y @ x.transpose(1, 2))
    ).clamp_min(0)
    t = torch.arange(y.size(1), device=y.device) // 4
    w = (1 + t.float()).pow(-0.65)[None, :, None]
    errors = [(w * (p / (1 - p).clamp_min(1e-5)).square() * d).sum(1)]
    for bits in PRECISIONS:
        kq = scalar_code(key, bits)[0]
        dv = scalar_code(value, bits)[0].float() - x
        gain = (
            ((q @ kq.transpose(1, 2)).float() / 128**0.5 - logits).clamp(-16, 16).exp()
        )
        r = gain - 1
        cross = (x * dv).sum(-1)[:, None] - y @ dv.transpose(1, 2)
        norm = r.square() * d + gain.square() * dv.square().sum(-1)[:, None]
        norm = (norm + 2 * r * gain * cross).clamp_min(0)
        change = p / (1 + p * r).clamp_min(1e-5)
        errors.append((w * change.square() * norm).sum(1))
    return torch.stack(errors, -1), torch.stack((key, value), 2), z


def direct_rows(obj, kv, obs, n, budget):
    count = min(n - 1, budget // 80 + 24)
    scores, pairs, norms = zip(
        *(
            distortion(k[0, :, :-1], v[0, :, :-1], sample, count)
            for (k, v), sample in zip(kv, obs)
        )
    )
    choices = price_rows(torch.cat(scores), budget, obj.sparse_bits)
    # One mandatory anchor only for heads with a degenerate response.
    empty = ~choices.any(1)
    choices[empty, 0] = 2
    rows = torch.cat(pairs)
    key, value = rows.unbind(2)
    approx = torch.zeros_like(key)
    for j, bits in enumerate(PRECISIONS, 1):
        m = choices == j
        approx[m] = scalar_code(key[m], bits)[0]
    q = torch.cat([sample[0] for sample in obs])
    a = (q @ approx.transpose(1, 2)).float() / 128**0.5
    a.masked_fill_(choices[:, None] == 0, -torch.inf)
    result = []
    counts = []
    rounded = torch.zeros_like(value)
    for j, bits in enumerate(PRECISIONS, 1):
        m = choices == j
        counts.append(m.sum(1))
        data = put_rows(rows[m], bits)
        result.append(data)
        rounded[m] = get_rows(data, bits)[:, 1]
    return torch.stack(counts, 1).short().cpu(), result, a, rounded, torch.cat(norms)


def sparse_encode(obj, kv, obs, mass, n, retry):
    q, right, suffix, target = [torch.cat(group) for group in zip(*obs)]
    width = q.size(1) // 4
    # 512 raw bytes per head per token. Reserve 272 for the final KV pair
    # and another 48 for counts and torch.save overhead per head.
    available = max(512, int(n * 512 / obj.direct_floor) - 320)
    last = torch.stack([torch.stack([k[0, :, -1], v[0, :, -1]], 1) for k, v in kv])
    last = put_rows(last, 8)
    if retry:
        budget = min(144 * min(obj.sparse_rows, 5 + width), int(0.29 * available))
        counts, data, logits, rounded, total = direct_rows(obj, kv, obs, n, budget)
        active = torch.cat((logits, right), -1)
        remaining = (1 - (active.logsumexp(-1) - total).exp()).clamp_min(0.18)
        missing = total + remaining.log()
        other = torch.cat((rounded, suffix), dim=1)
        room = available - budget
        # At high rates, an extra independent merged row is often worth
        # more than doubling precision on all rows.
        if room >= q.size(1) * 272:
            bits, cost = (8, 8), 272
        elif room >= q.size(1) * 164:
            bits, cost = (4, 8), 208
        else:
            bits, cost = (4, 4), 144
        rank = min(q.size(1), max(4, room // cost))
    else:
        counts, data = None, ()
        active, other, missing = right, suffix, mass
        bits = (4, 4)
        rank = min(q.size(1), available // 144, max(4, int(q.size(1) * obj.direct_rank + 0.5)))
    summary = merge_tail(q, missing, active, target, other, rank, bits)
    return n, counts, data, last, summary


def merge_tail(q, missing, active, target, other, rank, bits):
    """Preserve the omitted log-partition and the weighted attention output.

    Use query directions as representatives. After K has been rounded, solve
    for V against the normalized softmax using those actual quantized keys.
    Both fits give earlier steps in the continuation greater weight.
    """
    u = q.float() / 128**0.5
    dots = u @ u.transpose(1, 2)
    scale = dots.diagonal(dim1=1, dim2=2).clamp_min(1e-6).rsqrt()
    cos = dots * scale[:, None, :] * scale[:, :, None]
    step = torch.arange(q.size(1), device=q.device) // 4
    weight = (1 + step.float()).pow(-0.35)
    if rank < q.size(1):
        # Farthest-first covering, independent for each KV head. Favor
        # directions for which the prefix accounts for substantial mass.
        prior = (missing - torch.logaddexp(missing, active.logsumexp(-1))).exp()
        prior = weight[None] * (0.2 + prior)
        nearest = torch.full_like(prior, 2.)
        columns = []
        for _ in range(rank):
            choice = (prior * nearest).argmax(1, keepdim=True)
            matches = cos.gather(2, choice[:, None].expand(-1, q.size(1), -1))
            columns.append(matches)
            nearest = torch.minimum(nearest, (1 - matches[..., 0]).clamp_min(0))
            nearest.scatter_(1, choice, -1.)
        cos = torch.cat(columns, -1)
    basis = (cos * 12).log_softmax(-1) + missing[:, :, None]
    dual = torch.linalg.solve_ex(dots + torch.diag(0.002 / weight), basis)[0]
    k = dual.transpose(1, 2) @ u
    keys = put_rows(k.nan_to_num().clamp(-80, 80), bits[0])
    logits = (q @ get_rows(keys, bits[0]).transpose(1, 2)).float() / 128**0.5
    p = torch.cat((active, logits), dim=-1).softmax(-1)
    m = active.size(-1)
    design = p[:, :, m:]
    error = target.float() - p[:, :, :m] @ other.float()
    at = design.transpose(1, 2) * weight
    eye = torch.eye(rank, device=q.device)
    v = torch.linalg.solve_ex(at @ design + 1e-6 * eye, at @ error)[0]
    return bits, keys, put_rows(v.nan_to_num().clamp(-64, 64), bits[1])


def sparse_decode(wire):
    n, counts, data, last, (bits, keys, values) = wire
    summary = torch.stack((get_rows(keys, bits[0]), get_rows(values, bits[1])), 2)
    rank = summary.size(1)
    # Unpack in a compact work area, then pad each layer once to preserve
    # absolute positions and compatibility with last-token replay.
    width = int(counts.sum(1).max()) if counts is not None else 0
    device = summary.device
    packed = summary.new_zeros((288, width + rank + 1, 2, 128))
    if counts is not None:
        counts = counts.to(device=device, dtype=torch.long)
        start = width - counts.sum(1)
        begins = start.clone()
        pos = torch.arange(width, device=device)[None]
        for j, precision in enumerate(PRECISIONS):
            end = start + counts[:, j]
            packed[:, :width][(pos >= start[:, None]) & (pos < end[:, None])] = get_rows(data[j], precision)
            start = end
    else:
        begins = torch.zeros(288, dtype=torch.long, device=device)
    packed[:, width:-1] = summary
    packed[:, -1] = get_rows(last, 8).view(288, 2, 128)
    offset = n - packed.size(1)
    visible = torch.arange(n, device=device)[None] >= (begins[:, None] + offset)

    def pad(rows):
        return torch.nn.functional.pad(rows, (0, 0, offset, 0))[None]

    return [
        (pad(pair[:, :, 0]), pad(pair[:, :, 1]), keep[None])
        for pair, keep in zip(packed.view(36, 8, -1, 2, 128), visible.view(36, 8, n))
    ]


def check_sparse(model, wire, tokens, labels, sequential):
    """Check every greedy choice including termination on the rounded KV."""
    cut = wire[0] - 1
    width = tokens.size(1)
    layers = sparse_decode(wire)
    cache = _ProbeCache(layers, drop_last=True)
    t = torch.arange(width, device=tokens.device)
    causal = t[:, None] >= t[None]
    with ExitStack() as stack:
        for mod, (_, _, mask) in zip(model.model.layers, layers):
            left = mask[:, :, None, :cut]
            if sequential:
                full = torch.nn.functional.pad(left, (0, width), value=True)
            else:
                full = torch.cat((left.expand(1, 8, width, cut), causal.expand(1, 8, width, width)), -1)
            full = full.repeat_interleave(4, dim=1)

            def mask_prefix(module, args, kw, *, full=full):
                kw["attention_mask"] = full[..., :cut + end]
                return args, kw

            h = mod.self_attn.register_forward_pre_hook(mask_prefix, with_kwargs=True)
            stack.callback(h.remove)
        # Each mask is now captured by its hook. Let the cache
        # release each initial K/V tensor as that layer appends its first row.
        del layers
        stride = 1 if sequential else width
        for start in range(0, width, stride):
            end = start + stride
            pos = t[start:end] + cut
            out = model(
                input_ids=tokens[:, start:end],
                past_key_values=cache,
                use_cache=True,
                cache_position=pos,
                position_ids=pos[None],
                attention_mask={"full_attention": None},
                logits_to_keep=stride,
            )
            if not torch.equal(out.logits[0].argmax(-1), labels[start:end]):
                return False
    return True


def trim_residual(payload, rank, remove):
    ((fields, side), detail), shift = payload
    counts, edge, step, mask, kc, vc, gains = fields
    n = rank.size(2)
    index = np.flatnonzero(np.unpackbits(np.frombuffer(zlib.decompress(mask.numpy()), np.uint8)))
    if len(index) <= 1:
        return payload
    idx = torch.from_numpy(index).cuda()
    benefit = rank.flatten()[idx]
    drop = benefit.topk(min(remove, len(index) - 1), largest=False, sorted=False).indices.cpu()
    keep = torch.ones(len(index), dtype=torch.bool, device="cpu")
    keep[drop] = False
    idx = idx[keep.cuda()]
    flags = torch.zeros_like(rank, dtype=torch.bool)
    flags.view(-1)[idx] = True
    counts = flags.sum(-1).tolist()
    mask = standardize_bytes(zlib.compress(np.packbits(flags.cpu().numpy()), 1))
    raw = standardize_bytes(zlib.decompress(gains.numpy()))
    gains = standardize_bytes(zlib.compress(raw[keep].numpy(), 1))
    return ((((counts, edge, step, mask, kc[keep], vc[keep], gains), side), detail), shift)


def stretch_check(model, layers, tokens, goal, split, need_risk=True):
    # The complete rollout may be longer than any training sequence below.
    # All scores are computed only by the encoder and discarded afterwards.
    pred = local_logits(model, layers, tokens)
    wrong = pred.argmax(-1) != goal.argmax(-1)
    kl = (goal.exp() * (goal - pred)).sum(1).clamp_min(0.)
    loss = kl + .15 * wrong.float()
    avg = .28 * loss[:4].mean() + .72 * loss.mean()
    unseen = loss[split:].mean() if split < len(loss) else avg
    prefix = (~wrong).int().cumprod(0).sum()
    summary = torch.stack([avg, unseen, prefix.float(), wrong.float().mean()])
    if not need_risk:
        return summary.tolist(), None
    # Avoid treating the many easy high-margin steps like the informative
    # choices. Weights and equation selection only see the training prefix.
    p = goal[:split].topk(2, dim=-1).values
    vulnerable = (p[:, 1] - p[:, 0]).clamp_max(0.).exp()
    risk = kl[:split].clamp(0., 3.).sqrt() + vulnerable + 1.5 * wrong[:split].float()
    return summary.tolist(), risk


def stretch_times(risk, count):
    """Always include the beginning, then take one decision per time bin."""
    clock = torch.arange(len(risk), device=risk.device)
    if count >= len(risk):
        return clock
    head = min(8, count // 2)
    group = (clock[head:] - head) * (count - head) // (len(clock) - head)
    rows = torch.arange(count - head, device=clock.device)[:, None]
    choice = risk[None, head:].expand(len(rows), -1).masked_fill(group[None] != rows, -1)
    return torch.cat([clock[:head], head + choice.argmax(1)])


def stretch_system(obj, layers, obs, student, risk, count):
    """Build weighted normal equations only for plausible column candidates."""
    use = stretch_times(risk, max(4, obj.stretch_equations))
    rows = (use[:, None] * 4 + torch.arange(4, device=use.device)).flatten()
    weight = (1. + use.float()).pow(-obj.extended_emphasis)
    extra = 1. + obj.stretch_risk * risk[use]
    weight = (weight * (extra / extra.mean().clamp_min(1.e-6))).repeat_interleave(4)
    if student is not None:
        w = min(.8, max(0., obj.stretch_student))
        weight = torch.cat([weight * (1. - w), weight * w])
    design, target, columns = [], [], []
    for i, ((k, v, _), teacher) in enumerate(zip(layers, obs)):
        n = k.size(2) - 1
        length = min(n, max(count, min(obj.stretch_pool, max(48, count * 4))))
        states = (teacher,) if student is None else (teacher, student[i])
        residual, basis = [], []
        desired = teacher[3][:, rows].float()
        for q, right, suffix, _ in states:
            logits = (q[:, rows] @ k[0, :, :n].transpose(1, 2)).float() / 128**.5
            a = torch.cat([logits, right[:, rows]], -1).softmax(-1)
            y = a.bfloat16() @ torch.cat([v[0, :, :n], suffix], 1)
            residual.append(desired - y.float())
            basis.append(a[:, :, :n])
        b = torch.cat(residual, 1)
        A = torch.cat(basis, 1)
        # Candidate bound accounts for query-specific output errors. The
        # final active set is selected jointly by conditional ridge gains.
        mag = b.square().mean(2).sqrt()
        demand = (mag / mag.mean(1, True).clamp_min(1.e-6)).clamp(.25, 4.)
        score = ((weight * demand)[:, None] @ A.square()).squeeze(1)
        col = score.topk(length, dim=1).indices
        columns.append(col)
        design.append(A.gather(2, col[:, None].expand(-1, A.size(1), -1)))
        target.append(b)
        del A, b, basis, residual, logits, a
    A = torch.cat(design)
    wt = A.transpose(1, 2) * weight
    gram = wt @ A
    gram.diagonal(dim1=1, dim2=2).add_(obj.extended_ridge)
    cross = wt @ torch.cat(target)
    return gram, cross, torch.cat(columns)


def stretch_select(gram, cross, index, count):
    """Pivot by the exact improvement in regularized value reconstruction.

    Conditional on the active columns, G and C are Schur complements of
    A'WA + ridge I and A'W(error). The next column's reduction in loss
    is ||C_j||^2 / G_jj. This suppresses redundant high-attention rows.
    """
    G, C = gram.clone(), cross.clone()
    owner = torch.arange(len(G), device=G.device)
    used = torch.zeros_like(index, dtype=torch.bool)
    picks = []
    for _ in range(count):
        diag = G.diagonal(dim1=1, dim2=2).clamp_min(1.e-8)
        gain = C.square().sum(-1) / diag
        j = gain.masked_fill_(used, -torch.inf).argmax(1)
        picks.append(j)
        used[owner, j] = True
        scale = diag[owner, j].rsqrt()[:, None]
        g = G[owner, j] * scale
        c = C[owner, j] * scale
        G.baddbmm_(g[:, :, None], g[:, None, :], alpha=-1.)
        C.baddbmm_(g[:, :, None], c[:, None, :], alpha=-1.)
    take = torch.stack(picks, 1)
    h = owner[:, None]
    gram = gram[h, take].gather(2, take[:, None].expand(-1, count, -1))
    return gram, cross[h, take], index[h, take]


def stretch_encode(gram, cross, index, response):
    """INT4 value increments with scales optimized in attention space."""
    count = index.size(1)
    v = torch.linalg.solve_ex(gram, cross)[0].nan_to_num().clamp(-64., 64.)
    if not response:
        return encode_delta(index.reshape(36, 8, count), v.view(36, 8, count, 128))
    x = v.view(len(v), count, 4, 32)
    scale = x.abs().amax(3).clamp_min(1.e-5) / 7.
    for _ in range(2):
        q = (x / scale[:, :, :, None]).round().clamp(-7., 7.)
        scale = ((x * q).sum(3) / q.square().sum(3).clamp_min(1.)).clamp_min(1.e-6)
    # Fixed integer directions Q_i admit another small ridge system for
    # the per-row scales: (G .* QQ')s = diag(CQ'). A prior keeps these
    # near the individual least-squares scales in ill-conditioned heads.
    Q = q.transpose(1, 2)
    B = cross.reshape_as(q).transpose(1, 2)
    lhs = gram[:, None] * (Q @ Q.transpose(-1, -2))
    rhs = (B * Q).sum(3)
    diag = lhs.diagonal(dim1=-2, dim2=-1)
    prior = .08 * diag + 1.e-8
    diag.add_(prior)
    ref = scale.transpose(1, 2)
    rhs = rhs + ref * prior
    sol = torch.linalg.solve_ex(lhs, rhs[..., None])[0].squeeze(-1)
    ratio = (sol / ref).nan_to_num(nan=1.).clamp(.65, 1.4)
    s = (scale * (1. + response * (ratio.transpose(1, 2) - 1.))).half()
    u = (q + 7).byte()
    code = u[..., ::2] + 16 * u[..., 1::2]
    return (index.view(36, 8, count).short().cpu(),
            code.reshape(36, 8, count, 4, 16).cpu(),
            s.reshape(36, 8, count, 4, 1).cpu())


def stretch_fit(obj, layers, obs, tokens, risk, count):
    student = None
    if obj.stretch_student:
        student = stretch_student(obj.model, layers, tokens[:, :len(risk)])
    equations = stretch_system(obj, layers, obs, student, risk, count)
    return stretch_encode(*stretch_select(*equations, count), obj.stretch_scales)


def stretch_trial(model, layers, block, tokens, goal, split):
    """Restore altered rows exactly before evaluating a competing block."""
    index = block[0].cuda().long()
    h = torch.arange(8, device=index.device)[:, None]
    saved = [v[0, h, idx] for idx, (_, v, _) in zip(index, layers)]
    try:
        score, _ = stretch_check(model, add_delta(layers, block), tokens, goal, split, need_risk=False)
        return score
    finally:
        for idx, original, (_, v, _) in zip(index, saved, layers):
            v[0, h, idx] = original


def extended_packet(obj, packet, payload, rank, limit, probe):
    """Spend saved PQ bytes on a validated correction without increasing size."""
    obs, tokens, goal, ended = probe
    width = tokens.size(1)
    if width < 4 or obj.old_wire:
        return packet
    # For an unfinished response keep a contiguous, strictly later holdout.
    # A completed trajectory can instead be checked through its actual EOS.
    hold = 0 if ended else min(width // 3, max(obj.extended_holdout, width // 6))
    split = width - hold
    _, coeff = packet
    base, risk = stretch_check(obj.model, obj.base_decode((payload, coeff)), tokens, goal, split)
    if base[2] == width:
        return packet

    n = rank.size(-1)
    original = archive_size(packet)
    cap = min(original, limit) if limit else original
    row_bytes = 288 * 74
    retained = len(payload[0][0][0][4])
    target = min(int(n * obj.extended_budget), obj.extended_rows * row_bytes)
    drop = min(int(retained * obj.extended_drop),
               int((original - cap + target + 4096) / 13.5) + 128)
    if drop <= 0 or target < row_bytes:
        return packet
    pruned = trim_residual(payload, rank, drop)
    candidate = ((fast_wire(obj, pruned), None, "parallel"), coeff)
    room = min(target, cap - archive_size(candidate) - 2048)
    count = min(obj.extended_rows, 4 * split, room // row_bytes)
    if count < 2:
        return packet

    layers = obj.base_decode((pruned, coeff))
    best = None
    quality = float("inf")
    for mode in range(1 + int(obj.stretch_backup > 0)):
        if mode == 0:
            block = stretch_fit(obj, layers, obs, tokens, risk, count)
        else:
            # Competing short-horizon fit, judged on exactly the same long
            # sequence. No additional autoregressive decode is needed.
            horizon = min(split, obj.stretch_backup)
            first = [
                (q[:, :4 * horizon], right[:, :4 * horizon, :horizon],
                 suffix[:, :horizon], tgt[:, :4 * horizon])
                for q, right, suffix, tgt in obs
            ]
            block = continuation_fit(layers, first, count, obj.extended_ridge,
                                     obj.extended_emphasis)
        result = "extended", candidate, block
        if archive_size(result) > cap:
            continue
        value = stretch_trial(obj.model, layers, block, tokens, goal, split)
        avg, unseen, matched, miss = value
        if ended and matched == width:
            return result
        if matched < base[2] or avg > (1. - obj.extended_margin) * base[0]:
            continue
        if not ended and unseen > 1.15 * base[1] + .015:
            continue
        loss = avg + .25 * unseen + .15 * miss + .06 * (1. - matched / width)
        if loss < quality:
            best = result
            quality = loss
    return best if best is not None else packet


def restore_device(x):
    # torch.save normally preserves the original CPU location. Tolerate
    # runtimes that remap every storage to CUDA before calling decompress.
    if isinstance(x, torch.Tensor):
        return x.cpu() if x.is_cuda else x
    if isinstance(x, tuple):
        return tuple(restore_device(item) for item in x)
    if isinstance(x, list):
        return [restore_device(item) for item in x]
    return x


def article_rotary(x, positions, inverse=False):
    freq = positions.float()[:, None] * 1000000 ** (-torch.arange(0, 128, 2, device=x.device) / 128)
    co, si = (freq.cos(), freq.sin())
    if inverse:
        si = -si
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * co - b * si, b * co + a * si), -1)

class _ArticleCodec:
    query_window = 32
    dim = 256
    fill = 7
    vfill = 1.0
    gain = (1.0, 1.0)

    def __init__(self, source):
        self.model, self.tok = (source.model, source.tok)
        self.params, self.groups = (source.params, source.groups)
        if source.tok is not None:
            self.tclass = source.tclass

    @torch.inference_mode()
    def importance(self, kv, queries, info):
        """Score each head-position by its peak contribution during reconstruction.

        The model sees the original full cache plus a teacher-forced chunk.
        Score only that chunk against sinks and the causal replay prefix.
        """
        n = kv[0][0].size(2)
        scores = torch.empty(len(kv), 8, n, device='cuda')
        ids = torch.as_tensor(info['input_ids'], device='cuda').reshape(1, -1)
        assert ids.size(1) == n
        inst = self.tok.encode('\n\nRepeat the preceding passage exactly, starting here:\n', add_special_tokens=False)
        suffix = self.tok.encode('<|im_end|>\n<|im_start|>assistant\n', add_special_tokens=False)
        grams = []
        for layer in self.model.model.layers:
            w = layer.self_attn.o_proj.weight.reshape(-1, 32, 128).transpose(0, 1).float()
            grams.append(w.transpose(1, 2) @ w)
        for start in range(0, n, 1024):
            stop = min(n, start + 1024)
            replay = torch.cat((ids.new_tensor([inst]), ids[:, max(0, start - 8):start], ids.new_tensor([suffix]), ids[:, start:stop]), 1)
            cache = DynamicCache.from_legacy_cache(kv)

            def score_hook(module, args, kw, output, *, cache=cache, start=start, stop=stop, replay=replay):
                index = module.layer_idx
                h = kw['hidden_states']
                q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
                co, si = kw['position_embeddings']
                a, b = q.chunk(2, -1)
                q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
                q = q[0].reshape(8, 4, -1, 128)
                keys = cache.layers[index].keys[0]
                local = torch.cat((keys[:, :min(4, start)], keys[:, start:stop], keys[:, n:]), 1)
                skip = min(4, start)
                end = skip + stop - start
                value = kv[index][1][0, :, start:stop].float()[:, None]
                gram = grams[index].reshape(8, 4, 128, 128)
                influence = (value @ gram * value).sum(-1).clamp_min(0).sqrt()
                residual_norm = h[0].float().norm(dim=-1).clamp_min(1e-06)
                peak = scores.new_zeros(8, stop - start)
                positions = torch.arange(replay.size(1), device='cuda')
                for i in range(0, replay.size(1), 128):
                    qq = q[:, :, i:i + 128]
                    logits = (qq.flatten(1, 2) @ local.transpose(1, 2)).reshape(8, 4, qq.size(2), -1).float() / 128 ** 0.5
                    logits[..., end:].masked_fill_(positions[None, :] > positions[i:i + 128, None], -torch.inf)
                    prob = logits.softmax(-1)[..., skip:end]
                    weighted = prob * influence[:, :, None] / residual_norm[i:i + qq.size(2)][None, None, :, None]
                    peak = torch.maximum(peak, weighted.amax((1, 2)))
                scores[index, :, start:stop] = peak
            with ExitStack() as stack:
                for layer in self.model.model.layers:
                    handle = layer.self_attn.register_forward_hook(score_hook, with_kwargs=True)
                    stack.callback(handle.remove)
                self.model.model(input_ids=replay, past_key_values=cache, use_cache=True)
            del score_hook, cache
        adjust = article_gate(article_features(self, kv, scores), self.params['gate'])
        new = scores * adjust.clamp(-4, 4).exp()
        ratio = new[:, :, 4:-4].mean(-1, True) / scores[:, :, 4:-4].mean(-1, True).clamp_min(1e-10)
        return new * ratio.pow(1.5)

    def select(self, scores, priority):
        scores = scores.clone()
        mean = scores[:, :, 4:-4].mean(-1, keepdim=True).clamp_min(1e-08)
        scores *= self.params['sensitivity'][:, :, None].pow(priority) / mean.pow(priority)
        scores *= self.params['delta'][:, :, None].exp()
        scores[:, :, :4] = -1
        scores[:, :, -4:] = -1
        return scores

    def coordinates(self, layer, head, group, code):
        book = self.params['keys' if head < 8 else 'values'][layer, head % 8]
        idx = torch.arange(book.size(0), device=code.device)
        z = book[idx[None], code.long()].transpose(1, 2).flatten(1)
        pc = torch.nn.functional.pad(z.float(), (0, 128 - z.size(1))) * self.params['scale'][layer, head]
        return pc @ self.params['rotate'][layer, head].float().T

    def quantize(self, x, layer, head, group, power):
        x = x.float() - self.params['mean'][layer, head]
        raw = x @ self.params['basis'][layer, head].float()
        z = raw @ self.params['rotate'][layer, head].float() / self.params['scale'][layer, head]
        book = self.params['keys' if head < 8 else 'values'][layer, head % 8].float()
        bias = book.square().sum(-1)[:, None]
        parts = []
        groups, _, width = book.shape
        for block in z.split(1024):
            q = block[:, :groups * width].view(-1, width, groups).permute(2, 0, 1)
            parts.append((2 * (q @ book.transpose(1, 2)) - bias).argmax(-1).T.byte())
        code = torch.cat(parts)
        approx = self.coordinates(layer, head, group, code)
        gain = (raw.norm(dim=1) / approx.norm(dim=1).clamp_min(1e-06)).pow(power)
        return (code, (gain * 96).round().clamp(1, 255).byte())

    @torch.inference_mode()
    def prepare(self, kv, queries, info):
        scores = self.importance(kv, queries, info)
        side = article_encode(self, kv)
        residual = []
        for i, (kp, vp) in enumerate(article_predicted(self, side)):
            pair = []
            for x, recon in zip(kv[i], (kp, vp)):
                y = x.clone()
                y[0, :, 4:-4] = (x[0, :, 4:-4].float() - recon[:, 4:-4]).bfloat16()
                pair.append(y)
            residual.append(pair)
        return (scores, side, residual)
    steps = 16
    recenter = 1.0
    reclaimed = 24
    reserve = 96
    boost_num = 2.0
    boost_cap = 2.0
    iters = 1
    dz_step = 0.35
    imp_w = 0.0
    smooth = 0.5

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        if kv[0][0].size(2) < 2048:
            return ('raw', [(k.clone(), v.clone()) for k, v in kv])
        n = kv[0][0].size(2)
        packet = self.encode_packet(kv, queries, info, False)
        if article_archive_size(packet) * 1766 > 1474560 * n:
            packet = self.encode_packet(kv, queries, info, True)
        assert article_archive_size(packet) * 1766 <= 1474560 * n
        return self.repack(packet)

    @torch.inference_mode()
    def repack(self, packet):
        """Recode the final v13 packet after both allocation passes and fitting."""
        if len(packet) != 2 or packet[0] == 'raw':
            return packet
        payload = article_unpack_wire(packet[0])
        wire, block = article_pack_exact(self, payload, packet[1])
        candidate = (article_compact_wire(self, wire, payload), block, 'v13_exact')
        return candidate if article_archive_size(candidate) < article_archive_size(packet) else packet

    def encode_packet(self, kv, queries, info, tight):
        ids = torch.as_tensor(info['input_ids'], device=kv[0][0].device).reshape(1, -1)
        readiness = article_demand(kv, queries, self.params['demand'])
        weight = min(1.0, max(0.0, (readiness - 0.45) / 0.27))
        peaks, observations, full, tokens = article_measure(self, kv, ids, True and weight >= 0.5)
        n = ids.numel()
        budget = self.reserve + (96 - self.reserve) * weight
        if weight < 1:
            broad = article_sample_future(self, kv, ids)
            peaks = peaks * weight + broad * (1 - weight)
            del broad
        state = self.prepare(kv, queries, info)
        core = self.allocate(kv, *state, peaks, budget, weight, tight, ids)
        scores = state[0]
        del state
        payload = self.finalize(kv, core, observations, weight)
        if weight < 0.5:
            for _ in range(self.iters):
                codes = article_normalized(self, payload[0][0][1])
                dz = article_directions(self, kv, self.recover(payload), scores)
                payload = article_replace(payload, article_lloyd(codes + self.dz_step * dz))
        wire = article_pack_wire(payload)
        count = article_capacity(wire, n)
        block = None
        if count and weight >= 0.5:
            block = article_online_fit(self, kv, self.recover(payload), tokens, observations, full, count)
        return (wire, block)

    def inner_packet(self, packet):
        if len(packet) == 3:
            return article_unpack_exact(self, (packet[0], None))[0]
        return article_unpack_wire(packet[0])

    @torch.inference_mode()
    def decompress(self, packet):
        if packet[0] == 'raw':
            return [(k, v, torch.ones(k.shape[:3], dtype=torch.bool, device=k.device)) for k, v in packet[1]]
        if len(packet) == 3:
            payload, block = article_unpack_exact(self, packet[:2])
        else:
            payload, block = (article_unpack_wire(packet[0]), packet[1])
        return article_add_delta(self.recover(payload), block)

    def finalize(self, kv, core, observations, weight):
        layers = self.unpack(core)
        offsets = torch.stack([v[0, :, 4:-4].float().mean(1) - item[1][0, :, 4:-4].float().mean(1) for (_, v), item in zip(kv, layers)]) * self.smooth
        if weight > 0:
            for (_, v, _), offset in zip(layers, offsets):
                v[0, :, 4:-4] = (v[0, :, 4:-4].float() + offset[:, None]).bfloat16()
            work = self.affine(layers)
            correction = article_solve(article_fit(work, observations), 0.001) * weight
            offsets += correction[:, :, 4]
            fields = core[0][0]
            codes, step = fields[1:3]
            v = codes[:, 1].cuda().float() * step[:, 1].cuda()
            v[:, :, :4] += correction[:, :, :4]
            v[:, :, 4:7] += correction[:, :, 5:]
            s = (v.abs().amax(-1, True).clamp_min(1e-05) / 127).half()
            codes[:, 1] = (v / s).round().clamp(-127, 127).to(torch.int8).cpu()
            step[:, 1] = s.cpu()
        scale = (offsets.abs().amax(-1, True).clamp_min(0.0001) / 127).half()
        shift = (offsets / scale).round().clamp(-127, 127).to(torch.int8)
        return (core, (shift.cpu(), scale.cpu()))

    def affine(self, layers):
        return article_calibrate(layers, article_stats(layers), self.params['affine'])

    def detail(self, kv, priority, count):
        n = priority.shape[-1]
        priority[:, :, :4] = -1
        priority[:, :, -4:] = -1
        chosen = priority.flatten().topk(count, sorted=False).indices.sort().values
        sizes = torch.bincount(chosen // (8 * n), minlength=36).tolist()
        rows = []
        for pair, idx in zip(kv, chosen.split(sizes)):
            h, p = (idx // n % 8, idx % n)
            rows.append(torch.stack([x[0, h, p] for x in pair], 1))
        x = torch.cat(rows).float().view(count, 2, 4, 32)
        scale = (x.abs().amax(-1, keepdim=True).clamp_min(1e-06) / 7).half()
        code = ((x / scale).round().clamp(-7, 7) + 7).byte()
        return (chosen, (chosen.int().cpu(), (code[..., ::2] + 16 * code[..., 1::2]).cpu(), scale.cpu()))

    def overwrite(self, layers, detail):
        indices, codes, scales = detail
        n = layers[0][0].size(2)
        cuts = np.searchsorted(indices.numpy(), np.arange(37) * (8 * n))
        idx = indices.cuda().long()
        h, p = (idx // n % 8, idx % n)
        codes = codes.cuda()
        q = torch.stack([codes % 16, codes // 16], -1).flatten(-2)
        x = ((q.float() - 7) * scales.cuda()).flatten(-2).bfloat16()
        for i, (k, v, _) in enumerate(layers):
            s = slice(cuts[i], cuts[i + 1])
            k[0, h[s], p[s]] = x[s, 0]
            v[0, h[s], p[s]] = x[s, 1]
        return layers

    def allocate(self, kv, scores, side, residual, stats, budget, weight, tight, ids):
        n = scores.size(-1)
        limit = 147456 * n * 10 // (1740 if tight else 1712) - 1024
        cls = self.tclass[ids.flatten().cpu().clamp_max(len(self.tclass) - 1)].to(stats.device)
        boost = torch.ones(n, device=stats.device)
        boost[cls == 1] = self.boost_num
        boost[cls == 2] = self.boost_cap
        count = max(1, int(n * budget / 148))
        picked, extra = self.detail(kv, stats * boost, count)
        offset_cost = 36 * 8 * (128 + 2) + 1024
        rows = (limit - 136 * n - 288 * 2080 - (36 - self.reclaimed) * n - 148 * count - 8192 - offset_cost) // 15
        rank = self.select(scores, 0.5 + 0.1 * weight)
        pos = torch.arange(n, device=stats.device)
        for i, (k, v) in enumerate(residual):
            r = torch.cat((article_rotary(k[0], pos, True), v[0].float())) - self.params['mean'][i, :, None].float()
            err = (r @ self.params['basis'][i].float()).norm(dim=-1)
            z = err / err[:, 4:-4].mean(-1, True).clamp_min(1e-06)
            rank[i] *= z.reshape(2, 8, n).mean(0).clamp(0.25, 4.0).pow(0.35 + 0.65 * weight)
        rank = rank * boost
        rank[:, :, :4] = rank[:, :, -4:] = -1
        rank.view(-1)[picked] = -1
        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)

            def shrink(g):
                return (10 * (g.float() / 88).log2()).round().clamp(0, 15).byte()
            gains = 16 * shrink(kg) + shrink(vg)
            packed = torch.frombuffer(bytearray(zlib.compress(gains.numpy(), 1)), dtype=torch.uint8)
            payload = (((counts, edge, step, mask, kc, vc, packed), side), extra)
            buf = io.BytesIO()
            torch.save(payload, buf)
            if buf.tell() + offset_cost <= limit:
                return payload
            rows -= max(128, (buf.tell() + offset_cost - limit + 12) // 13)
            if rows < 1:
                raise ValueError('packet budget')

    @torch.inference_mode()
    def recover(self, payload):
        core, adjust = payload
        layers = self.unpack(core)
        shift, scale = adjust
        offset = shift.cuda().float() * scale.cuda() * self.recenter
        for i, (_, v, _) in enumerate(layers):
            v[0, :, 4:-4] = (v[0, :, 4:-4].float() + offset[i, :, None]).bfloat16()
        return self.affine(layers)

    def unpack(self, payload):
        (fields, side), extra = payload
        gains = torch.frombuffer(bytearray(zlib.decompress(fields[-1].numpy())), dtype=torch.uint8)
        core = ((*fields[:-1], gains), side)
        return self.overwrite(self.decode(core), extra)

    @torch.inference_mode()
    def decode(self, compressed):
        blob, side = compressed
        *fields, gains = blob

        def expand(g):
            return (88 * torch.exp2(g.float() * 0.1)).round().byte()
        layers = self.restore((*fields, expand(gains // 16), expand(gains % 16)))
        n = side[0].size(0)
        bits = np.frombuffer(zlib.decompress(blob[3].numpy()), dtype=np.uint8)
        mask = torch.from_numpy(np.unpackbits(bits).reshape(36, 8, n)).cuda().bool()
        pos = torch.arange(n, device='cuda')
        for i, (kp, vp) in enumerate(article_predicted(self, side)):
            k, v, m = layers[i]
            lengths = m[0].sum(-1)
            sel = (pos[None, :k.size(2)] >= 4) & (pos[None, :k.size(2)] < lengths[:, None] - 4)
            for x, recon in zip((k, v), (kp, vp)):
                x[0, sel] = (x[0, sel].float() + recon[mask[i]]).bfloat16()
            if self.fill:
                row = mask[i]
                row[:, :4] = row[:, -4:] = True
                mean = self.params['mean'][i, :, None].float()
                k2 = (self.fill * 0.1 * kp + article_rotary(mean[:8], pos)).bfloat16()
                v2 = (self.vfill * vp + mean[8:]).bfloat16()
                k2[row] = k[m]
                v2[row] = v[m]
                layers[i] = (k2[None], v2[None], torch.ones_like(row[None]))
        if 'adjust' in self.params:
            layers = article_adjust(layers, mask, self.params['adjust'])
            mask[:, :, :4] = mask[:, :, -4:] = False
            features = article_decode_features(article_components(self, compressed, layers), mask)
            adjusted = article_candidate(features, layers, self.params['adapter'], self.params['blend'])
            return article_channels(article_channel_parts(adjusted, mask), adjusted, self.params['channels'])
        return layers

    def pack(self, kv, scores, rows):
        flat = torch.zeros_like(scores.flatten(), dtype=torch.bool)
        flat[scores.flatten().topk(rows, sorted=False).indices] = True
        mask = flat.view_as(scores)
        counts = mask.sum(-1).tolist()
        edges = []
        fields = [[], [], [], []]
        for layer, pair in enumerate(kv):
            edges.append(torch.stack([torch.cat((x[0, :, :4], x[0, :, -4:]), 1) for x in pair]))
            for h, count in enumerate(counts[layer]):
                if not count:
                    continue
                pos = mask[layer, h].nonzero().flatten()
                for j, stream in enumerate(pair):
                    x = stream[0, h, pos]
                    if j == 0:
                        x = article_rotary(x, pos, True)
                    code, gain = self.quantize(x, layer, h + 8 * j, self.groups[j], self.gain[j])
                    fields[j].append(code)
                    fields[j + 2].append(gain)
        edges = torch.stack(edges).float()
        step = (edges.abs().amax(-1, keepdim=True).clamp_min(1e-05) / 127).half()
        codes = (edges / step).round().clamp(-127, 127).to(torch.int8)
        bits = np.packbits(mask.cpu().numpy())
        packed = torch.frombuffer(bytearray(zlib.compress(bits, 1)), dtype=torch.uint8)
        return (counts, codes.cpu(), step.cpu(), packed, *(torch.cat(xs).cpu() for xs in fields))

    def restore(self, compressed):
        counts, codes, step, packed, *streams = compressed
        edges = (codes.cuda().float() * step.cuda()).bfloat16()
        bits = np.frombuffer(zlib.decompress(packed.cpu().numpy()), dtype=np.uint8)
        mask = torch.from_numpy(np.unpackbits(bits).reshape(288, -1)).cuda()
        positions = mask.nonzero()[:, 1]
        kc, vc, kg, vg = [t.cuda() for t in streams]
        offset = 0
        result = []
        for layer, sizes in enumerate(counts):
            width = max(sizes) + 8
            out = edges.new_zeros((2, 1, 8, width, 128))
            out[:, 0, :, :4] = edges[layer, :, :, :4]
            for h, n in enumerate(sizes):
                out[:, 0, h, n + 4:n + 8] = edges[layer, :, h, 4:]
                if n == 0:
                    continue
                sl = slice(offset, offset + n)
                for j, (codes, gains) in enumerate(((kc, kg), (vc, vg))):
                    idx = h + 8 * j
                    z = self.coordinates(layer, idx, self.groups[j], codes[sl])
                    x = z @ self.params['inverse'][layer, idx].float() * (gains[sl, None].float() / 96)
                    x += self.params['mean'][layer, idx]
                    if j == 0:
                        x = article_rotary(x, positions[sl])
                    out[j, 0, h, 4:4 + n] = x.bfloat16()
                offset += n
            valid = torch.arange(width, device=out.device)[None] < torch.tensor(sizes, device=out.device)[:, None] + 8
            result.append((out[0], out[1], valid[None]))
        assert offset == positions.numel()
        return result

def article_features(obj, kv, scores):
    n = scores.size(-1)
    pos = torch.arange(n, device='cuda')
    log = scores.clamp_min(1e-10).log()
    global_log = log.mean((0, 1))
    support = (log > log.mean(-1, keepdim=True)).float().mean((0, 1))

    def smooth(x):
        return torch.nn.functional.avg_pool1d(x, 5, 1, 2, count_include_pad=False)
    common = [global_log, smooth(global_log[None, None])[0, 0], support, pos / n]
    chunks = []
    for i, (k, v) in enumerate(kv):
        x = torch.cat((article_rotary(k[0], pos, True), v[0].float()), 0) - obj.params['mean'][i, :, None].float()
        pc = x @ obj.params['basis'][i].float()
        kn, vn = pc.norm(dim=-1).clamp_min(1e-08).log().chunk(2, 0)
        a = log[i]
        stats = torch.stack([a, smooth(a[None])[0], torch.nn.functional.max_pool1d(a[None], 5, 1, 2)[0], kn, vn, *[c.expand_as(a) for c in common]], -1)
        m = torch.cat((stats, pc[:8, :, :16], pc[8:, :, :16]), -1)
        std, mean = torch.std_mean(m[:, 4:-4], 1, keepdim=True)
        z = ((m - mean) / std.clamp_min(1e-07)).clamp(-3, 3)
        z[:, :, :9] *= 2
        chunks.append(z.half())
    return torch.stack(chunks)

def article_gate(feat, w):
    return torch.bmm(feat.flatten(0, 1).float(), w.reshape(288, -1, 1)).reshape(*feat.shape[:3]) * 0.15

def article_encode(obj, kv):
    n = kv[0][0].size(2)
    pos = torch.arange(n, device='cuda')
    reduced = torch.zeros(n, obj.dim, device='cuda')
    for i, (k, v) in enumerate(kv):
        x = torch.cat((article_rotary(k[0], pos, True), v[0].float())) - obj.params['mean'][i, :, None]
        y = x @ obj.params['basis'][i].float() / obj.params['rms'][i, :, None]
        z = y.transpose(0, 1).reshape(n, -1)
        reduced += (z.bfloat16() @ obj.params['map'][i]).float()
    proj = (reduced / obj.params['sigma']).view(n, -1, 64)
    step = (proj.abs().amax(-1).clamp_min(1e-07) / 7).half()
    code = (proj / step[:, :, None]).round().clamp(-7, 7).byte() + 7
    code = code.flatten(1)
    return ((code[:, ::2] + 16 * code[:, 1::2]).cpu(), step.cpu())

def article_predicted(obj, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    z = ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)
    y = (z * obj.params['sigma']).bfloat16()
    n = y.size(0)
    pos = torch.arange(n, device='cuda')
    for i in range(36):
        z = (y @ obj.params['map'][i].T).view(n, 16, 128).transpose(0, 1)
        x = z.float() * obj.params['rms'][i, :, None] @ obj.params['inverse'][i].float()
        yield (article_rotary(x[:8], pos), x[8:])

def article_adjust(layers, mask, scale):
    results = []
    for i, (k, v, m) in enumerate(layers):
        pair = []
        for j, x in enumerate((k, v)):
            weights = torch.where(mask[i, :, 4:-4], scale[i, j, 1, :, None], scale[i, j, 0, :, None])
            middle = x[:, :, 4:-4] * weights[None, :, :, None]
            pair.append(torch.cat((x[:, :, :4], middle.to(x.dtype), x[:, :, -4:]), 2))
        results.append((*pair, m))
    return results

def article_shared(obj, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    z = ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)
    y = (z * obj.params['sigma']).bfloat16()
    for i in range(36):
        z = (y @ obj.params['map'][i].T).view(y.size(0), 16, 128).transpose(0, 1)
        yield (z.float() * obj.params['rms'][i, :, None] @ obj.params['inverse'][i].float())

def article_components(obj, packet, layers):
    bits = np.frombuffer(zlib.decompress(packet[0][3].numpy()), dtype=np.uint8)
    masks = torch.from_numpy(np.unpackbits(bits).reshape(36, 8, -1)).cuda().bool()
    pos = torch.arange(masks.size(2), device='cuda')
    for i, z in enumerate(article_shared(obj, packet[1])):
        k, v, _ = layers[i]
        sel = masks[i].repeat(2, 1)
        mean = obj.params['mean'][i, :, None].float()
        x = torch.cat((article_rotary(k[0], pos, True), v[0].float()))
        s = obj.params['adjust'][i].transpose(1, 2).reshape(16, 2)
        gain = torch.where(sel, s[:, 1, None], s[:, 0, None])[:, :, None]
        proj = z * gain
        nominal = torch.where(sel, 1.0, torch.where(torch.arange(16, device='cuda')[:, None] < 8, 0.7, 0.85))
        innovation = (x - gain * mean - nominal[:, :, None] * proj) * sel[:, :, None]
        level = (z.square().mean(-1) + 1e-10).log()
        std, avg = torch.std_mean(level[:, 4:-4], 1, keepdim=True)
        strength = ((level - avg) / std.clamp_min(0.1)).clamp(-2, 2)
        yield (x.bfloat16(), proj.bfloat16(), innovation.bfloat16(), sel, strength)

def article_statistics(parts, scale):
    x, proj, err, sel, level = parts

    def length(t):
        return (t.float().square().mean(-1) + 1e-10).log()
    local = proj.roll(1, 1)
    values = [length(x), length(proj), length(err), length(x - proj), length(proj - local), length(proj - proj.roll(-1, 1)), (x.float() * proj.float()).mean(-1), proj.float().abs().amax(-1), x.float().abs().amax(-1), level.mean(0, True).expand_as(level), sel.float().mean(0, True).expand_as(level), scale.expand_as(level)]
    feat = torch.stack(values, -1)
    std, mean = torch.std_mean(feat[:, 4:-4], 1, keepdim=True)
    a = ((feat - mean) / std.clamp_min(1e-06)).clamp(-2.5, 2.5)
    a = torch.cat((torch.ones_like(a[:, :, :1]), a * 0.5), 2)
    return a.bfloat16()

def article_candidate(parts, layers, params, prior):
    out = []
    n = layers[0][0].size(2)
    pos = torch.arange(n, device='cuda')
    for i, (x, proj, err, sel, level, feat) in enumerate(parts):
        m = feat.float() @ params[i].reshape(16, feat.size(-1), -1)
        a, b = m.chunk(2, -1)
        low, high = prior[i].unbind(1)
        c = torch.where(sel[:, :, None], high[:, None], low[:, None])
        base = c[:, :, :5] + level[:, :, None] * c[:, :, 5:] * 0.4
        adapted = 0.09 * torch.where(sel[:, :, None], b, a).tanh()
        coeff = (base + adapted).bfloat16()
        y = x + (x * coeff[:, :, 0, None] + proj * coeff[:, :, 1, None] + err * coeff[:, :, 2, None] + proj.roll(1, 1) * coeff[:, :, 3, None] + proj.roll(-1, 1) * coeff[:, :, 4, None])
        k, v, m = layers[i]
        pair = []
        for a, b in ((k, article_rotary(y[:8], pos).bfloat16()), (v, y[8:])):
            pair.append(torch.cat((a[:, :, :4], b[None, :, 4:-4], a[:, :, -4:]), 2))
        out.append((*pair, m))
    return out

def article_decode_features(parts, mask):
    scale = mask.float().mean((0, 1))[None]
    for item in parts:
        yield (*item, article_statistics(item, scale))

def article_channel_parts(layers, mask):
    n = mask.size(-1)
    pos = torch.arange(n, device='cuda')
    for i, (k, v, _) in enumerate(layers):
        x = torch.cat((article_rotary(k[0], pos, True), v[0].float()))
        std, mu = torch.std_mean(x[:, 4:-4], 1, keepdim=True)
        std = std.clamp_min(1e-07)
        z = ((x - mu) / std).clamp(-4, 4)
        yield (x.bfloat16(), z.bfloat16(), std, mask[i].repeat(2, 1))

def article_channels(parts, layers, coefficients):
    n = layers[0][0].size(2)
    pos = torch.arange(n, device='cuda')
    out = []
    for i, (x, z, std, sel) in enumerate(parts):
        w = coefficients[i]
        offset, scale = w.unbind(1)
        u = sel[:, :, None]
        b = torch.where(u, offset[:, 1, None], offset[:, 0, None])
        a = torch.where(u, scale[:, 1, None], scale[:, 0, None])
        y = x + ((a * z + b) * std).bfloat16()
        k, v, m = layers[i]
        key = torch.cat([k[:, :, :4], article_rotary(y[:8, 4:-4], pos[4:-4])[None].bfloat16(), k[:, :, -4:]], 2)
        value = torch.cat([v[:, :, :4], y[None, 8:, 4:-4], v[:, :, -4:]], 2)
        out.append((key, value, m))
    return out

def article_measure(obj, kv, ids, extend):
    ids = ids.reshape(1, -1).cuda()
    n = ids.numel()
    cache = DynamicCache.from_legacy_cache([(k[:, :, :-1], v[:, :, :-1]) for k, v in kv])
    token = ids[:, -1:]
    tokens = []
    samples = [[] for _ in kv]
    stops = obj.model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, (tuple, list)) else [stops])
    with ExitStack() as stack:

        def hook(mod, args, kw, out):
            h = kw['hidden_states']
            q = mod.q_norm(mod.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
            co, si = kw['position_embeddings']
            a, b = q.chunk(2, -1)
            q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
            samples[mod.layer_idx].append(q[0, :, 0])
        for layer in obj.model.model.layers:
            h = layer.self_attn.register_forward_hook(hook, with_kwargs=True)
            stack.callback(h.remove)
        for t in range(32 if extend else obj.steps):
            tokens.append(token)
            pos = token.new_tensor([n - 1 + t])
            out = obj.model(input_ids=token, past_key_values=cache, cache_position=pos, position_ids=pos[None], attention_mask={'full_attention': None}, use_cache=True, logits_to_keep=1)
            p = out.logits[0, -1].float().softmax(-1)
            token = p.argmax().view(1, 1)
            if token.item() in stops:
                break

    def capture(width):
        obs = []
        stats = []
        for i, group in enumerate(samples):
            q = torch.stack(group[:width], 0).view(width, 8, 4, 128).transpose(0, 1).flatten(1, 2)
            k, v = (cache.layers[i].keys[0], cache.layers[i].values[0])
            k, v = (k[:, :n - 1 + width], v[:, :n - 1 + width])
            logits = (q @ k.transpose(1, 2)).float() / 128 ** 0.5
            right = logits[:, :, n - 1:]
            pos = torch.arange(width, device=q.device)
            right.masked_fill_(pos.repeat_interleave(4)[:, None] < pos[None, :], -torch.inf)
            att = logits.softmax(-1)
            peak = att[:, :, :n].amax(1)
            strength = v[:, :n].float().norm(dim=-1)
            stats.append(peak * strength / strength.mean().clamp_min(1e-08))
            obs.append((q, right.contiguous(), v[:, n - 1:].clone(), att.bfloat16() @ v))
        return (torch.stack(stats), obs)
    width = len(samples[0])
    peaks, obs = capture(min(width, obj.steps))
    full = obs if width <= obj.steps else capture(width)[1]
    return (peaks, obs, full, torch.cat(tokens, dim=1))

def article_fit(layers, obs):
    records = []
    for (k, v, _), (q, right, end, target) in zip(layers, obs):
        logits = (q @ k[0, :, :-1].transpose(1, 2)).float() / 128 ** 0.5
        prob = torch.cat([logits, right], -1).softmax(-1)
        resid = target.float() - (prob.bfloat16() @ torch.cat([v[0, :, :-1], end], 1)).float()
        a = prob[:, :, :k.size(2) - 1]
        design = torch.cat([a[:, :, :4], a[:, :, 4:-3].sum(-1, True), a[:, :, -3:]], 2)
        records.append((design, resid))
    return records

def article_solve(records, ridge):
    a, err = (torch.stack(t) for t in zip(*records))
    step = torch.arange(a.size(2), device=a.device) // 4
    w = torch.where(step < 2, 1.0, 0.15 / (step.float() - 1).clamp_min(1.0))
    at = (a * w[:, None]).transpose(-1, -2)
    mat = at @ a + torch.eye(8, device=a.device) * ridge
    return torch.linalg.solve_ex(mat, at @ err)[0]

def article_future_queries(obj, kv, ids):
    tok = obj.tok

    def tokens(t):
        return tok.encode(t, add_special_tokens=False)
    tail = tok.apply_chat_template([{'role': 'user', 'content': 'BODY'}], tokenize=False, add_generation_prompt=True, enable_thinking=False).split('BODY')[1]
    n = ids.numel()
    seq = ids.flatten().tolist()

    def quote(f, length):
        start = int(f * n)
        return seq[start:start + length]
    prefixes = [tokens('\n\nProvide a concise description of the text above. What happens and why? Include the important names and events.' + tail + 'The'), tokens('\n\n請根據前文概括重點並指出文中的一項證據。' + tail + '這'), tokens('\n\nWho or what is related to the following passage? Give a short answer.\n') + quote(0.58, 25) + tokens(tail), tokens('\n\nWhich item best represents the main idea? Write one choice only.\n1. ') + quote(0.12, 14) + tokens('\n2. ') + quote(0.37, 20) + tokens('\n3. ') + quote(0.84, 19) + tokens(tail), tokens('\n\nExtract the material following this quote. Return the continuation without commentary:\n') + quote(0.22, 18) + tokens(tail) + quote(0.22, 33)[18:], tokens('\n\nConsider these notes:\n') + quote(0.64, 43) + tokens('\n') + quote(0.43, 55) + tokens('\n\nDoes the description fit the text? Give a brief justification.' + tail + 'Yes')]
    parts = [[] for _ in kv]
    for s in prefixes:
        cache = DynamicCache.from_legacy_cache(kv)
        seq_ids = ids.new_tensor([s])
        with ExitStack() as stack:

            def observe(mod, args, kw, out, *, cache=cache):
                i = mod.layer_idx
                h = kw['hidden_states']
                q = mod.q_norm(mod.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
                co, si = kw['position_embeddings']
                a, b = q.chunk(2, -1)
                q = (q * co[:, None] + torch.cat((-b, a), -1) * si[:, None])[0].reshape(8, 4, -1, 128)
                w = q.size(2)
                keep = torch.arange(0, w, 3, device=q.device)
                keep = torch.unique(torch.cat([keep, torch.arange(max(0, w - 12), w, device=q.device)]))
                q = q[:, :, keep].flatten(1, 2)
                k = cache.layers[i].keys[0, :, n:]
                logits = (q @ k.transpose(1, 2)).float() / 128 ** 0.5
                logits.masked_fill_(torch.arange(w, device=q.device)[None, :] > keep.repeat(4)[:, None], -torch.inf)
                parts[i].append((q, logits.logsumexp(-1)))
            for block in obj.model.model.layers:
                handle = block.self_attn.register_forward_hook(observe, with_kwargs=True)
                stack.callback(handle.remove)
            obj.model.model(input_ids=seq_ids, past_key_values=cache, use_cache=True)
        del observe, cache
    return [(torch.cat(u, 1), torch.cat(z, 1)) for u, z in (zip(*part) for part in parts)]

def article_sample_future(obj, kv, ids):
    scores = []
    for (k, v), (q, z) in zip(kv, article_future_queries(obj, kv, ids)):
        logits = (q @ k[0].transpose(1, 2)).float() / 128 ** 0.5
        total = logits.logsumexp(-1)
        prob = (logits - total[:, :, None]).exp()
        peak = (prob * (total - z).sigmoid()[:, :, None]).amax(1)
        strength = v[0].float().norm(dim=-1)
        scores.append(peak * strength / strength.mean().clamp_min(1e-06))
    return torch.stack(scores)

def article_stats(layers):
    return torch.stack([torch.stack([x[0, :, 4:-4].float().square().mean(1).sqrt() for x in pair[:2]]) for pair in layers])

def article_calibrate(layers, scales, coeff):
    out = []
    for i, pair in enumerate(layers):
        items = []
        for j, x in enumerate(pair[:2]):
            off, mul = coeff[i, j].unbind(0)
            y = x[0, :, 4:-4]
            update = (off * scales[i, j]).bfloat16()[:, None] + mul.bfloat16()[:, None] * y
            items.append(torch.cat([x[:, :, :4], (y + update)[None], x[:, :, -4:]], 2))
        out.append(tuple(items) + tuple(pair[2:]))
    return out

def article_signature(kv, queries):
    features = []
    for (k, _), q in zip(kv, queries):
        q = q[0, :, -1].reshape(8, 4, 128)
        a = ((q @ k[0].transpose(1, 2)).float() / 128 ** 0.5).softmax(-1)
        fields = [a[:, :, :4].sum(-1), a[:, :, -64:].sum(-1), a.square().sum(-1)]
        features.append(torch.stack(fields, 2).clamp_min(1e-06).log())
    return torch.stack(features).flatten()

def article_demand(kv, queries, params):
    return (article_signature(kv, queries) @ params[:-1] + params[-1]).item()

def article_normalized(obj, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    return ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)

def article_lloyd(z):
    z = z.reshape(len(z), -1, 1, 64)
    step = z.abs().amax(-1, True).clamp_min(1e-07) / 7
    step = step * z.new_tensor([0.7, 0.82, 0.91, 1.0, 1.07]).view(1, 1, -1, 1)
    for _ in range(4):
        c = (z / step).round().clamp(-7, 8)
        step = ((z * c).sum(-1, True) / c.square().sum(-1, True).clamp_min(1.0)).clamp_min(1e-07)
    step = step.half()
    c = (z / step).round().clamp(-7, 8)
    losses = (c * step - z).square().sum(-1)
    take = losses.argmin(-1, keepdim=True)
    scales = step.squeeze(-1).gather(-1, take)
    codes = ((z.squeeze(2) / scales).round().clamp(-7, 8) + 7).byte().flatten(1)
    return ((codes[:, ::2] + 16 * codes[:, 1::2]).cpu(), scales.squeeze(-1).cpu())

def article_deproject(x, pos):
    freq = pos.float()[:, None] * 1000000 ** (-torch.arange(0, 128, 2, device=x.device) / 128)
    co, si = (freq.cos(), freq.sin())
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * co + b * si, b * co - a * si), -1)

def article_replace(core, side):
    ((fields, _), extra), offsets = core
    return (((fields, side), extra), offsets)

def article_directions(obj, kv, restored, scores):
    n = kv[0][0].size(2)
    pos = torch.arange(n, device='cuda')
    num = torch.zeros(n, obj.dim, device='cuda')
    denom = torch.zeros_like(num)
    for i, ((k, v), (kh, vh, _)) in enumerate(zip(kv, restored)):
        raw = torch.cat([article_deproject(k[0].float() - kh[0].float(), pos), v[0].float() - vh[0].float()])
        err = raw @ obj.params['basis'][i].float() / obj.params['rms'][i, :, None]
        mag = err.square().mean(-1).sqrt().clamp_min(0.0001)
        err = err * (3.0 / mag).clamp_max(1.0)[:, :, None]
        m = obj.params['map'][i]
        diag = m.float().square().view(16, 128, -1).sum(1)
        w = (scores[i] / scores[i][:, 4:-4].mean(-1, True).clamp_min(1e-10)).clamp(0.25, 4.0).pow(obj.imp_w)
        w = torch.cat([w, 1.0 * w])
        a = (err * w[:, :, None]).transpose(0, 1).reshape(n, -1)
        num += (a.bfloat16() @ m).float()
        denom += w.T.contiguous() @ diag
    dz = num / denom.clamp_min(0.03) / obj.params['sigma']
    dz[:4] = 0
    dz[-4:] = 0
    return dz.clamp(-2, 2)

def article_archive_size(packet):
    stream = io.BytesIO()
    torch.save(packet, stream)
    return stream.tell()

def article_pack_bytes(x):
    plain = x.contiguous().numpy().tobytes()
    h = zlib.compressobj(1, zlib.DEFLATED, 15, 8, zlib.Z_HUFFMAN_ONLY)
    data = h.compress(plain) + h.flush()
    if len(data) >= len(plain):
        return (False, x)
    return (True, torch.frombuffer(bytearray(data), dtype=torch.uint8))

def article_unpack_bytes(pair, dtype, shape, bank=None):
    if len(pair) == 5:
        return article_latent_decode(pair, shape, bank)
    if len(pair) == 4:
        return article_nibble_decode(pair, shape, bank)
    coded, x = pair
    if not coded:
        return x
    return torch.frombuffer(bytearray(zlib.decompress(x.numpy())), dtype=dtype).view(shape)

def article_pack_wire(packet):
    (((counts, edge, s, mask, k, v, g), (code, step)), (idx, detail, scale)), offset = packet
    gaps = torch.cat([idx[:1], idx[1:] - idx[:-1]])
    index = torch.frombuffer(bytearray(zlib.compress(gaps.numpy(), 1)), dtype=torch.uint8)
    fields = (counts, article_pack_bytes(edge), s, mask, k, v, g)
    return (((fields, (article_pack_bytes(code), step)), (index, article_pack_bytes(detail), scale)), offset)

def article_unpack_wire(wire):
    (((counts, e, s, mask, k, v, g), (code, step)), (index, d, scale)), offset = wire
    edge = article_unpack_bytes(e, torch.int8, (36, 2, 8, 8, 128))
    code = article_unpack_bytes(code, torch.uint8, (-1, 128))
    idx = torch.frombuffer(bytearray(zlib.decompress(index.numpy())), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    detail = article_unpack_bytes(d, torch.uint8, (-1, 2, 4, 16))
    fields = (counts, edge, s, mask, k, v, g)
    return (((fields, (code, step)), (idx, detail, scale)), offset)

def article_capacity(wire, n):
    return max(0, min(48, (147456 * n * 10 // 1766 - article_archive_size(wire) - 4096) // (288 * 74)))

def article_encode_delta(idx, x):
    x = x.reshape(*idx.shape, 4, 32)
    scale = (x.abs().amax(-1, True).clamp_min(1e-05) / 7).half()
    val = ((x / scale).round().clamp(-7, 7) + 7).byte()
    return (idx.short().cpu(), (val[..., ::2] + 16 * val[..., 1::2]).cpu(), scale.cpu())

def article_add_delta(layers, block, alpha=1.0):
    if block is not None:
        idx, data, scale = block
        idx = idx.cuda().long()
        data = data.cuda()
        q = torch.stack([data % 16, data // 16], -1).flatten(-2)
        delta = ((q.float() - 7) * scale.cuda()).flatten(-2)
        h = torch.arange(8, device=delta.device)[:, None]
        for i, (_, v, _) in enumerate(layers):
            item = v[0, h, idx[i]].float() + alpha * delta[i]
            v[0, h, idx[i]] = item.bfloat16()
    return layers

def article_continuation_fit(layers, obs, count, ridge, emphasis):
    basis = []
    target = []
    ids = []
    for (k, v, _), (q, right, end, y) in zip(layers, obs):
        n = k.size(2) - 1
        logits = (q @ k[0, :, :n].transpose(1, 2)).float() / 128 ** 0.5
        a = torch.cat([logits, right], -1).softmax(-1)
        err = y.float() - (a.bfloat16() @ torch.cat([v[0, :, :n], end], 1)).float()
        a = a[:, :, :n]
        t = torch.arange(a.size(1), device=a.device) // 4
        w = (1 + t.float()).pow(-emphasis)
        priority = (a.square() * w[:, None]).sum(1)
        idx = priority.topk(count, dim=1).indices
        basis.append(a.gather(-1, idx[:, None].expand(-1, a.size(1), -1)))
        ids.append(idx)
        target.append(err)
    design = torch.stack(basis)
    residual = torch.stack(target)
    wt = design.transpose(-1, -2) * w
    reg = ridge * torch.eye(count, device=design.device)
    sol = torch.linalg.solve_ex(wt @ design + reg, wt @ residual)[0]
    return article_encode_delta(torch.stack(ids), sol)

def article_local_logits(model, kv, tokens):
    cache = DynamicCache.from_legacy_cache([(p[0][:, :, :-1], p[1][:, :, :-1]) for p in kv])
    out = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=tokens.size(1))
    return out.logits[0].float().log_softmax(-1)

def article_fit_cost(model, layers, tokens, goal):
    pred = article_local_logits(model, layers, tokens)
    kl = (goal.exp() * (goal - pred)).sum(1)
    missed = (goal.argmax(1) != pred.argmax(1)).float()
    err = kl + 0.15 * missed
    return (0.35 * err[:4].mean() + 0.65 * err.mean()).item()

def article_online_fit(obj, kv, layers, tokens, obs, full, count):
    goal = article_local_logits(obj.model, kv, tokens)
    best = article_fit_cost(obj.model, layers, tokens, goal)
    result = None
    choices = [(full, 5e-05, 0.5), (full, 1e-05, 1.5), (obs, 0.0003, 0.5), (obs, 4e-05, 2.0)]
    for probe, ridge, exponent in choices:
        block = article_continuation_fit(layers, probe, count, ridge, exponent)
        trial = article_add_delta([(k, v.clone(), m) for k, v, m in layers], block)
        loss = article_fit_cost(obj.model, trial, tokens, goal)
        del trial
        if loss < best:
            result, best = (block, loss)
    return result

def article_ans_tables(freq):
    freq = freq.cuda().int().reshape(-1, 256)
    start = freq.cumsum(1, dtype=torch.int32) - freq
    enc = (freq << 12) + start
    symbols = torch.arange(256, device=freq.device, dtype=torch.int32)
    lookup = enc << 8 | symbols[None]
    dec = torch.repeat_interleave(lookup.flatten(), freq.flatten(), output_size=freq.size(0) * 4096)
    return (enc.flatten(), dec)

def article_ans_rows(counts, lanes):
    widths = torch.tensor(counts, dtype=torch.int32).flatten()
    total = int(widths.sum())
    groups = torch.repeat_interleave(torch.arange(288, device='cuda', dtype=torch.int32), widths.cuda(), output_size=total)
    chan = torch.arange(15, device='cuda', dtype=torch.int32)
    rows = (groups[:, None] * 15 + chan).flatten()
    pad = -rows.numel() % lanes
    if pad:
        rows = torch.nn.functional.pad(rows, (0, pad))
    return (rows.view(-1, lanes), total, pad)

def article_ans_encode(counts, k, v, gains, enc, initial=None):
    lanes = 4096
    rows, _, pad = article_ans_rows(counts, lanes)
    gain = torch.frombuffer(bytearray(zlib.decompress(gains.numpy())), dtype=torch.uint8)
    data = torch.cat([k, v, gain[:, None]], 1).flatten().cuda()
    if pad:
        data = torch.nn.functional.pad(data, (0, pad))
    entry = enc[rows * 256 + data.view_as(rows).int()]
    if initial is None:
        state = torch.full((lanes,), 65536, device='cuda', dtype=torch.long)
    else:
        if pad:
            entry[-1, -pad:] = 4096 << 12
        state = initial.view(torch.int16).cuda().long() & 65535 | 65536
    freq = (entry >> 12).long()
    start = entry & 4095
    emitted = torch.empty_like(entry)
    for j in range(len(rows) - 1, -1, -1):
        f = freq[j]
        active = state >= f << 20
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode='floor')
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return (state.int().cpu(), words.cpu())

def article_ans_decode(counts, packed, dec, seeded=False):
    seed, words = packed
    rows, total, pad = article_ans_rows(counts, len(seed))
    base = rows * 4096
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device='cuda', dtype=torch.int32)
    decoded = torch.empty(rows.shape, device='cuda', dtype=torch.uint8)
    for j in range(len(rows)):
        m = state.int() & 4095
        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * (entry >> 20 & 4095) + m - (entry >> 8 & 4095)
        if seeded and pad and (j == len(rows) - 1):
            u[-pad:] = state[-pad:]
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    data = decoded.flatten()[:15 * total].view(total, 15).cpu()
    k, v, g = data.split([8, 6, 1], dim=1)
    gains = torch.frombuffer(bytearray(zlib.compress(g.contiguous().numpy(), 1)), dtype=torch.uint8)
    return (k.contiguous(), v.contiguous(), gains, state.short().view(torch.uint8).cpu())

def article_scale_encode(s, step, scale):
    flat = torch.cat([s.flatten(), step.flatten(), scale.flatten()])
    fields = flat.view(torch.uint8).view(-1, 2).T.contiguous().numpy()
    return torch.frombuffer(bytearray(zlib.compress(fields, 1)), dtype=torch.uint8)

def article_scale_decode(blob, n):
    planes = torch.frombuffer(bytearray(zlib.decompress(blob.numpy())), dtype=torch.uint8)
    flat = planes.view(2, -1).T.contiguous().view(torch.float16).flatten()
    s = 36 * 2 * 8 * 8
    return (flat[:s].view(36, 2, 8, 8, 1), flat[s:s + 4 * n].view(n, 4), flat[s + 4 * n:].view(-1, 2, 4, 1))

def article_wire185(obj, packet):
    (((counts, _edge, s, mask, k, v, g), (code, step)), (idx, detail, scale)), offset = packet
    gaps = torch.cat([idx[:1], idx[1:] - idx[:-1]])
    index = torch.frombuffer(bytearray(zlib.compress(gaps.numpy(), 1)), dtype=torch.uint8)
    ans = article_ans_encode(counts, k, v, g, obj.params['enc'])
    if sum((t.nbytes for t in ans)) >= k.nbytes + v.nbytes + g.nbytes:
        ans = (k, v, g)
    edge_blob = None
    steps = article_scale_encode(s, step, scale)
    return (counts, edge_blob, mask, ans, steps, len(step), article_pack_bytes(code), index, article_pack_bytes(detail), offset)

def article_standardize_bytes(x):
    return torch.frombuffer(bytearray(x), dtype=torch.uint8)

def article_best_compress(x):
    y = x.contiguous().numpy().tobytes()
    first = zlib.compress(y, 1)
    h = zlib.compressobj(1, zlib.DEFLATED, 15, 8, zlib.Z_HUFFMAN_ONLY)
    second = h.compress(y) + h.flush()
    best = first if len(first) < len(second) else second
    return (True, article_standardize_bytes(best)) if len(best) < len(y) else (False, article_standardize_bytes(y))

def article_plain_bytes(y, dtype, shape):
    flag, arr = y
    if flag:
        arr = article_standardize_bytes(zlib.decompress(arr.numpy()))
    return arr.view(dtype).reshape(shape)

def article_boundary_prediction(pred, n, s):
    pos = torch.tensor([0, 1, 2, 3, n - 4, n - 3, n - 2, n - 1])
    x = pred.float().clone()
    x[:, 0] = article_rotary(x[:, 0], pos)
    return (x / s.float()).nan_to_num().round().clamp(-127, 127).to(torch.int8)

def article_boundary_pack(edge, center, pred, n, s):
    est = article_boundary_prediction(pred, n, s)
    sub = edge - est
    chunks = []
    for j in range(2):
        for start, end in [(0, 3), (3, 4), (4, 8)]:
            raw = edge[:, j, :, start:end]
            diff = raw - center[:, j] if not start else sub[:, j, :, start:end]
            a = article_best_compress(raw)
            b = article_best_compress(diff)
            chunks.append((True, b) if b[1].nbytes < a[1].nbytes else (False, a))
    return chunks

def article_boundary_unpack(chunks, center, pred, n, s, bank=None):
    p = article_boundary_prediction(pred, n, s)
    if len(chunks) == 3:
        p[:, :, :, 3:] = article_edge_decode(chunks[2], p, article_edge_laws(), article_ans_tables, bank)
        for j, (use, blob) in enumerate(chunks[:2]):
            codes = article_plain_bytes(blob, torch.int8, (36, 8, 3, 128))
            p[:, j, :, :3] = codes + center[:, j] if use else codes
        return p
    p[:, :, :, :3] = center
    for j in range(2):
        for off, (start, end) in enumerate([(0, 3), (3, 4), (4, 8)]):
            use, blob = chunks[j * 3 + off]
            delta = article_plain_bytes(blob, torch.int8, (36, 8, end - start, 128))
            part = p[:, j, :, start:end]
            if use:
                part.add_(delta)
            else:
                part.copy_(delta)
    return p

def article_mask_tables(counts, n):
    p = np.asarray(counts, dtype=np.float64).reshape(288, 1) / n
    t = np.unpackbits(np.arange(256, dtype=np.uint8).reshape(256, 1), axis=1).sum(1).astype(np.float64)
    w = p ** t * (1 - p) ** (8 - t)
    weights = np.rint(w * 10000000000.0).astype(np.int64)
    total = weights.sum(1, keepdims=True)
    norm = weights * 3840
    freq = norm // total + 1
    miss = 4096 - freq.sum(1, keepdims=True)
    order = (-(norm % total)).argsort(axis=1, kind='stable').argsort(axis=1)
    freq += order < miss
    return torch.from_numpy(freq)

def article_mask_encode(counts, n, mask):
    x = np.frombuffer(zlib.decompress(mask.numpy()), np.uint8)
    cols = np.packbits(np.unpackbits(x).reshape(288, n), axis=1)
    width = cols.shape[1]
    values = torch.from_numpy(cols).cuda().long()
    freq = article_mask_tables(counts, n).cuda().int()
    start = freq.cumsum(1, dtype=torch.int32) - freq
    lanes = 4
    pad = -width % lanes
    if pad:
        values = torch.nn.functional.pad(values, (0, pad))
    f = freq.gather(1, values).view(288, -1, lanes).transpose(0, 1).reshape(-1, 288 * lanes).long()
    st = start.gather(1, values).view(288, -1, lanes).transpose(0, 1).reshape_as(f)
    state = torch.full((288 * lanes,), 65536, device='cuda', dtype=torch.long)
    emit = torch.empty_like(st)
    for i in range(len(st) - 1, -1, -1):
        active = state >= f[i] << 20
        emit[i] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        t = torch.div(u, f[i], rounding_mode='floor')
        state = (t << 12) + u - t * f[i] + st[i]
    ans = (state.int().cpu(), emit[emit >= 0].short().cpu())
    return ans if sum((z.nbytes for z in ans)) < mask.nbytes else mask

def article_mask_decode(counts, n, mask, bank=None):
    if isinstance(mask, tuple) and len(mask) == 4:
        return article_decode_bitmap(counts, n, mask, bank)
    if isinstance(mask, torch.Tensor):
        return mask
    initial, words = mask
    state = initial.cuda().long() & 4294967295
    lanes = len(state) // 288
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    dec = article_ans_tables(article_mask_tables(counts, n))[1]
    base = torch.arange(288, device='cuda', dtype=torch.int32).repeat_interleave(lanes) * 4096
    width = (n + 7) // 8
    out = torch.empty(((width + lanes - 1) // lanes, len(state)), device='cuda', dtype=torch.uint8)
    at = torch.zeros((), device='cuda', dtype=torch.int32)
    for i in range(len(out)):
        m = state.int() & 4095
        entry = dec[base + m]
        out[i] = entry.byte()
        u = (state >> 12) * (entry >> 20 & 4095) + m - (entry >> 8 & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    arr = out.view(-1, 288, lanes).transpose(0, 1).reshape(288, -1).cpu().numpy()
    raw = np.packbits(np.unpackbits(arr, axis=1)[:, :n])
    return article_standardize_bytes(zlib.compress(raw, 1))

def article_block_pack(block):
    if block is not None and len(block) == 2:
        return tuple((article_block_pack(x) for x in block))
    if block is None:
        return None
    idx, code, scale = block
    s = scale.flatten().view(torch.uint8).view(-1, 2).T
    return (idx, article_best_compress(code), article_best_compress(s))

def article_block_unpack(block):
    if block is not None and len(block) == 2:
        return tuple((article_block_unpack(x) for x in block))
    if block is None:
        return None
    idx, blob, side = block
    code = article_plain_bytes(blob, torch.uint8, (*idx.shape, 4, 16))
    s = article_plain_bytes(side, torch.uint8, (2, -1)).T.contiguous().flatten().view(torch.float16)
    return (idx, code, s.reshape(*idx.shape, 4, 1))

def article_pack_exact(obj, inner, block):
    (((_num, edge, s, _m, _k, _v, _g), (_code, _step)), _detail), _off = inner
    counts, _edge, mask, ans, steps, n, side, index, d, offset = article_wire185(obj, inner)
    pred = article_boundary_pack(edge, obj.params['center'], obj.params['predictor'], n, s)
    mask = article_mask_encode(counts, n, mask)
    return ((counts, pred, mask, ans, steps, n, side, index, d, offset), article_block_pack(block))

def article_unpack_exact(obj, packet):
    (counts, pred, mask, ans, steps, n, code, index, d, offset), block = packet
    bank = ans[0].clone() if len(ans) == 2 else None
    detail = article_unpack_bytes(d, torch.uint8, (-1, 2, 4, 16), bank)
    side = article_unpack_bytes(code, torch.uint8, (-1, 128), bank)
    sparse = article_mask_decode(counts, n, mask, bank)
    s, step, scale = article_scale_decode(steps, n)
    edge = article_boundary_unpack(pred, obj.params['center'], obj.params['predictor'], n, s, bank)
    if bank is not None:
        if len(offset) == 3 and isinstance(offset[2], torch.Tensor):
            k, v, g, prefix = article_copy_decode(obj.params, counts, (side, step), sparse, (bank, ans[1]), offset[2])
        else:
            k, v, g, prefix = article_ans_decode(counts, (bank, ans[1]), obj.params['dec'], len(offset) == 3)
    else:
        k, v, g = ans
    if len(offset) == 3:
        (flag, rest), shift_scale, _ = offset
        offset = ((flag, torch.cat((prefix, rest))), shift_scale)
    shift, shift_scale = offset[:2]
    offset = (shift if isinstance(shift, torch.Tensor) else article_plain_bytes(shift, torch.int8, (36, 8, 128)), shift_scale)
    idx = article_standardize_bytes(zlib.decompress(index.numpy())).view(torch.int32).cumsum(0, dtype=torch.int32)
    fields = (counts, edge, s, sparse, k, v, g)
    inner = (((fields, (side, step)), (idx, detail, scale)), offset)
    return (inner, article_block_unpack(block))

def article_nibble_model(hist):
    a, b = hist.cuda().long().square().unbind(1)
    w = ((a[:, :, None] + 1) * (b[:, None, :] + 1)).reshape(-1, 256)
    total = w.sum(1, keepdim=True)
    norm = w * 3840
    freq = norm // total + 1
    miss = 4096 - freq.sum(1, keepdim=True)
    order = (-(norm % total)).argsort(dim=1, stable=True).argsort(dim=1)
    return (freq + (order < miss)).int()

def article_nibble_encode(x, lanes=2048, bank=None):
    d = x.flatten().view(-1, 128).cuda().long()
    count = torch.zeros(128, 2, 16, dtype=torch.int32, device=d.device)
    digits = torch.stack([d >> 4, d & 15], 2).permute(1, 2, 0)
    count.scatter_add_(2, digits, torch.ones_like(digits, dtype=torch.int32))
    hist = count.float().sqrt().round().byte().cpu()
    prob = article_nibble_model(hist)
    base = prob.cumsum(1, dtype=torch.int32) - prob
    pad = -d.numel() % lanes
    if pad:
        d = torch.nn.functional.pad(d, (0, 0, 0, pad // 128))
    freq = prob.gather(1, d.T).T.contiguous().view(-1, lanes).long()
    start = base.gather(1, d.T).T.contiguous().view(-1, lanes)
    state = torch.full((lanes,), 65536, device='cuda', dtype=torch.long) if bank is None else bank[:lanes].cuda().long() & 4294967295
    emitted = torch.empty_like(start)
    for j in range(len(start) - 1, -1, -1):
        f = freq[j]
        active = state >= f << 20
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode='floor')
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return (len(x), hist, state.int().cpu(), words.cpu())

def article_nibble_decode(pair, shape, bank=None):
    count, hist, seed, words = pair
    if isinstance(seed, int):
        seed = bank[:seed]
    lanes = len(seed)
    freq = article_nibble_model(hist)
    lookup = (freq << 12) + freq.cumsum(1, dtype=torch.int32) - freq << 8
    lookup = lookup | torch.arange(256, device=freq.device, dtype=torch.int32)[None]
    dec = torch.repeat_interleave(lookup.flatten(), freq.flatten(), output_size=128 * 4096)
    base = torch.arange(lanes, device=freq.device, dtype=torch.int32) % 128 * 4096
    steps = (count * 128 + lanes - 1) // lanes
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device='cuda', dtype=torch.int32)
    decoded = torch.empty((steps, lanes), device='cuda', dtype=torch.uint8)
    for j in range(steps):
        m = state.int() & 4095
        entry = dec[base + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * (entry >> 20 & 4095) + m - (entry >> 8 & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    if bank is not None:
        bank[:lanes].copy_(state.int().cpu())
    return decoded.flatten()[:count * 128].view(shape).cpu()

def article_compact_wire(obj, wire, payload):
    fields = list(wire)
    bank = None
    shift, scale = fields[-1]
    flag, raw = article_best_compress(shift)
    fields[-1] = ((flag, raw), scale)
    if len(wire[3]) == 2:
        bank = wire[3][0].clone()
        fields[3] = (bank, wire[3][1])
        take = 16384 if len(raw) >= 16384 and fields[5] >= 7168 else 8192
        if len(raw) >= take:
            new, table = article_copy_encode(obj.params, payload[0][0][0], payload[0][0][1], raw[:take])
            if new[1].nbytes + 2048 + take >= wire[3][1].nbytes + bank.nbytes:
                take = 8192
                counts, _, _, _, k, v, gains = payload[0][0][0]
                new = article_ans_encode(counts, k, v, gains, obj.params['enc'], raw[:take])
                table = True
            if new[1].nbytes + 512 + take < wire[3][1].nbytes + bank.nbytes:
                fields[3] = new
                bank = new[0]
                fields[-1] = ((flag, raw[take:].clone()), scale, table)

    def handoff(packet):
        new_state = packet[-2]
        if bank is None:
            return packet
        return (*packet[:-2], len(new_state), packet[-1])

    def accept(packet):
        if bank is not None:
            bank[:len(packet[-2])].copy_(packet[-2])
    edge, step = payload[0][0][0][1:3]
    est = article_boundary_prediction(obj.params['predictor'], fields[5], step)
    encoded = article_edge_encode(edge, est, article_edge_laws(), bank)
    bundle = (fields[1][0], fields[1][3], handoff(encoded))
    if article_archive_size(bundle) < article_archive_size(fields[1]):
        accept(encoded)
        fields[1] = bundle
    candidate = article_encode_bitmap(fields[0], fields[5], payload[0][0][0][3], bank=bank)
    if article_archive_size(handoff(candidate)) < article_archive_size(fields[2]):
        accept(candidate)
        fields[2] = handoff(candidate)
    for j, x in [(6, payload[0][0][1][0]), (8, payload[0][1][1])]:
        if 2000 <= len(x) <= 32767:
            candidate = article_nibble_encode(x, bank=bank)
            if j == 6:
                other = article_latent_encode(x, bank=bank)
                if article_archive_size(handoff(other)) < article_archive_size(handoff(candidate)):
                    candidate = other
            if article_archive_size(handoff(candidate)) < article_archive_size(fields[j]):
                accept(candidate)
                fields[j] = handoff(candidate)
    return tuple(fields)

def article_mask_model(degrees, heights):
    mult = degrees.astype(np.int64)[:, None]
    k = np.arange(289, dtype=np.int64)[None, :]
    left = (65535 - mult) * np.maximum(heights[:, None] - k, 0)
    right = mult * k
    total = np.maximum(left + right, 1)
    p = (4096 * right + total // 2) // total
    return np.where(k == 0, 0, np.where(k >= heights[:, None], 4096, p.clip(1, 4095))).astype(np.int32)

def article_encode_bitmap(counts, n, mask, lanes=1024, order=1, bank=None):
    rows = np.array(counts).reshape(-1)
    perm = (order * rows).argsort(kind='stable')
    x = np.unpackbits(np.frombuffer(zlib.decompress(mask.numpy()), np.uint8)).reshape(-1, n)[perm]
    heights = np.arange(len(perm), 0, -1, dtype=np.int64)
    remain = x[::-1].cumsum(0, dtype=np.int32)[::-1]
    index = remain + 289 * np.arange(len(perm), dtype=np.int32)[:, None]
    hist = np.bincount(index.ravel(), minlength=len(perm) * 289).reshape(len(perm), 289)
    positive = np.arange(289, dtype=np.float64)[None, :]
    negative = (heights[:, None] - positive).clip(min=0)
    lo = np.full(len(perm), 1, dtype=np.int64)
    hi = np.full(len(perm), 65534, dtype=np.int64)
    for _ in range(16):
        mid = (lo + hi) // 2
        w = mid[:, None] * positive
        p = w / (w + (65535 - mid[:, None]) * negative)
        choose = (p * hist).sum(1) >= rows[perm]
        hi = np.where(choose, mid, hi)
        lo = np.where(choose, lo, mid + 1)
    prob = article_mask_model(hi, heights).ravel()[index]
    freq = np.where(x > 0, prob, 4096 - prob)
    start = np.where(x > 0, 4096 - prob, 0)
    pad = -n % lanes
    freq = np.pad(freq, ((0, 0), (0, pad)), constant_values=4096).reshape(-1, lanes)
    start = np.pad(start, ((0, 0), (0, pad))).reshape(-1, lanes)
    state = np.full(lanes, 65536, dtype=np.int64) if bank is None else bank[:lanes].numpy().astype(np.int64) & 4294967295
    stream = np.empty_like(freq, dtype=np.int32)
    for j in range(len(freq) - 1, -1, -1):
        f = freq[j].astype(np.int64)
        emit = state >= f << 20
        stream[j] = np.where(emit, state & 65535, -1)
        u = np.where(emit, state >> 16, state)
        q = u // f
        state = (q << 12) + u - q * f + start[j]
    info = np.concatenate([hi, remain[0]]).astype(np.uint16).view(np.uint8).reshape(-1, 2).T.copy()
    return (order, torch.frombuffer(bytearray(zlib.compress(info, 1)), dtype=torch.uint8), torch.from_numpy(state.astype(np.int32)), torch.from_numpy(stream[stream >= 0].astype(np.int16)))

def article_decode_bitmap(counts, n, packet, bank=None):
    order, meta, initial, words = packet
    rows = np.array(counts).reshape(-1)
    perm = (order * rows).argsort(kind='stable')
    height = np.arange(len(perm), 0, -1, dtype=np.int64)
    hints = np.frombuffer(zlib.decompress(meta.numpy()), dtype=np.uint8).reshape(2, -1).T.copy().view(np.uint16).flatten()
    tables = article_mask_model(hints[:len(perm)], height)
    if isinstance(initial, int):
        initial = bank[:initial]
    state = initial.numpy().astype(np.int64) & 4294967295
    lanes = len(state)
    remain = np.pad(hints[len(perm):].astype(np.int32), (0, -n % lanes)).reshape(-1, lanes)
    out = np.empty((len(perm), *remain.shape), dtype=np.uint8)
    at = 0
    stream = words.numpy().astype(np.int32) & 65535
    for k, i in enumerate(perm):
        q = 4096 - tables[k, remain]
        for j, t in enumerate(q):
            m = state & 4095
            bit = m >= t
            out[i, j] = bit
            remain[j] -= bit
            f = np.where(bit, 4096 - t, t)
            u = (state >> 12) * f + m - t * bit
            need = u < 65536
            size = np.count_nonzero(need)
            u[need] = (u[need] << 16) + stream[at:at + size]
            at += size
            state = u
    assert at == len(stream) and (not remain.any())
    if bank is None:
        assert (state == 65536).all()
    else:
        bank[:lanes].copy_(torch.from_numpy(state.astype(np.int32)))
    bits = np.packbits(out.reshape(len(perm), -1)[:, :n])
    return torch.frombuffer(bytearray(zlib.compress(bits, 1)), dtype=torch.uint8)

def article_edge_laws():
    d = np.arange(256, dtype=np.float64)
    d = np.minimum(d, 256 - d)[None, :]
    scales = (2.0 ** (np.arange(-8, 32) / 4))[:, None]
    w = np.concatenate([np.exp(-d / scales), np.exp(-0.5 * (d / scales) ** 2), (1 + (d / scales) ** 2) ** (-1.5), np.ones_like(d)], axis=0)
    probs = w / w.sum(1, keepdims=True)
    lo = np.zeros((len(w), 1))
    hi = np.full_like(lo, 4096.0)
    for _ in range(18):
        m = (lo + hi) / 2
        small = np.maximum(1, probs * m).sum(1, keepdims=True) <= 4096
        lo = np.where(small, m, lo)
        hi = np.where(small, hi, m)
    counts = np.maximum(1, probs * lo)
    freq = counts.astype(np.int64)
    left = 4096 - freq.sum(1, keepdims=True)
    rank = (freq - counts).argsort(axis=1, kind='stable').argsort(axis=1)
    return torch.from_numpy(freq + (rank < left))

def article_edge_encode(raw, pred, table, bank=None):
    original = raw[:, :, :, 3:].reshape(-1, 128).cuda()
    diff = original - pred[:, :, :, 3:].reshape(-1, 128).cuda()
    data = torch.stack([original, diff], 1).byte().long()
    freq_table = table.cuda().int()
    hist = torch.zeros((*data.shape[:2], 256), device=data.device, dtype=torch.int32)
    hist.scatter_add_(2, data, torch.ones_like(data, dtype=torch.int32))
    score = hist.float() @ freq_table.float().log().T
    pick = score.flatten(1).argmax(-1)
    model = pick % len(table)
    symbol = data[torch.arange(len(data), device=data.device), pick // len(table)]
    start_table = freq_table.cumsum(1, dtype=torch.int32) - freq_table
    lanes = 1024
    freq = freq_table[model[:, None], symbol].view(-1, lanes).long()
    start = start_table[model[:, None], symbol].view(-1, lanes)
    state = torch.full((lanes,), 65536, device='cuda', dtype=torch.long) if bank is None else bank[:lanes].cuda().long() & 4294967295
    emitted = torch.empty_like(start)
    for j in range(len(start) - 1, -1, -1):
        f = freq[j]
        active = state >= f << 20
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode='floor')
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return (pick.byte().cpu(), state.int().cpu(), words.cpu())

def article_edge_decode(packed, pred, table, make_tables, bank=None):
    pick, seed, words = packed
    if isinstance(seed, int):
        seed = bank[:seed]
    model = pick.cuda().int()
    lanes = len(seed)
    base = (model % len(table) * 4096)[:, None].expand(-1, 128).reshape(-1, lanes)
    dec = make_tables(table)[1]
    steps = base.size(0)
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device='cuda', dtype=torch.int32)
    decoded = torch.empty((steps, lanes), device='cuda', dtype=torch.uint8)
    for j in range(steps):
        m = state.int() & 4095
        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * (entry >> 20 & 4095) + m - (entry >> 8 & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    if bank is not None:
        bank[:lanes].copy_(state.int().cpu())
    v = decoded.flatten().view(-1, 128).to(torch.int8)
    which = model >= len(table)
    add = pred[:, :, :, 3:].reshape(-1, 128).cuda()
    return (v + which[:, None] * add).cpu().view(36, 2, 8, 5, 128)

def article_previous_rows(side, bits):
    code, step = side
    n = len(code)
    x = code.cuda()
    x = (torch.stack([x % 16, x // 16], -1).flatten(1).double() - 7) * step.cuda().repeat_interleave(64, 1).double()
    x = (x * (384 / x.norm(dim=1, keepdim=True).clamp_min(1e-05))).round().clamp(-120, 120).float()
    idx = torch.arange(n, device=x.device, dtype=torch.long)
    order = []
    for j in range(0, n, 512):
        y = x[j:j + 512] @ x.T
        y.masked_fill_(idx[None, :] >= idx[j:j + 512, None], -200000)
        order.append(((y.long() << 16) + idx).topk(64, dim=1).values)
    order = torch.cat(order, 0)
    scores = order >> 16
    positions = order & 65535
    mask = torch.from_numpy(np.unpackbits(np.frombuffer(zlib.decompress(bits.numpy()), np.uint8))).cuda().reshape(288, n)
    loc = mask.flatten().cumsum(0, dtype=torch.int32).view_as(mask) * mask
    row, col = mask.nonzero(as_tuple=True)
    ids = loc[row[:, None], positions[col]]
    score = scores[col].masked_fill(ids == 0, -200001)
    pick = torch.where(score >= 0, 64 - torch.arange(64, device=ids.device), 0)
    vals, hits = pick.topk(4, dim=1)
    near = ids.gather(1, hits).long() - 1
    sim = score.gather(1, hits)
    cls = torch.where(vals > 0, row[:, None] // 48 * 12 + sim.clamp(0, 147455) // 12288, 72)
    return (near.clamp_min(0), cls)

def article_intervals(table, cls, pad, lanes):
    left = torch.full((len(cls), 2), 16384, dtype=torch.int32, device=cls.device)
    marks = []
    for j, c in enumerate(cls.unbind(1)):
        rate = table[j, c].int()
        left = (left - (left * rate + 8192 >> 14)).clamp_min(4096)
        marks.append(left)
    k, v = torch.stack(marks, -1).unbind(1)
    limits = torch.cat([k[:, None].expand(-1, 8, -1), v[:, None].expand(-1, 6, -1), k.new_full((len(k), 1, 4), 16384)], 1)
    return torch.nn.functional.pad(limits.flatten(0, 1), (0, 0, 0, pad), value=16384).view(-1, lanes, 4)

def article_copy_encode(params, fields, side, initial):
    counts, _, _, mask, k, v, gains = fields
    parent, cls = article_previous_rows(side, mask)
    lanes = len(initial) // 2
    rows, _total, pad = article_ans_rows(counts, lanes)
    gain = torch.frombuffer(bytearray(zlib.decompress(gains.numpy())), dtype=torch.uint8)
    symbols = torch.cat([k, v, gain[:, None]], 1).cuda()
    available = torch.ones_like(symbols, dtype=torch.bool)
    tables = []
    for j, c in enumerate(cls.unbind(1)):
        hit = (symbols == symbols[parent[:, j]]) & available
        sample = torch.stack([available[:, :8].sum(1), available[:, 8:14].sum(1), hit[:, :8].sum(1), hit[:, 8:14].sum(1)], 1)
        hist = torch.zeros(73, 4, device=c.device, dtype=torch.int32)
        hist.index_add_(0, c, sample.int())
        count, yes = hist.long().chunk(2, dim=1)
        rate = (yes * 16384 + count // 2) // count.clamp_min(1)
        rate = torch.where((rate >= 320) & (count >= 64), rate, 0).clamp_max(12288)
        rate[72] = 0
        tables.append(rate.short())
        prob = rate[c]
        available[:, :8] &= ~(hit[:, :8] & (prob[:, :1] > 0))
        available[:, 8:14] &= ~(hit[:, 8:14] & (prob[:, 1:] > 0))
    table = torch.stack(tables)
    borders = article_intervals(table, cls, pad, lanes)
    table = table.cpu()
    width = borders[:, :, 3]
    data = torch.nn.functional.pad(symbols.flatten(), (0, pad)).view_as(rows)
    entry = params['enc'][rows * 256 + data.int()]
    lo = entry & 4095
    hi = lo + (entry >> 12)
    start = lo * width + 4095 >> 12
    end = hi * width + 4095 >> 12
    for j in range(3, -1, -1):
        same = torch.nn.functional.pad((symbols == symbols[parent[:, j]]).flatten(), (0, pad)).view_as(rows)
        high = borders[:, :, j - 1] if j else 16384
        low = borders[:, :, j]
        use = same & (low < high)
        start = torch.where(use, low, start)
        end = torch.where(use, high, end)
    freq = (end - start).long()
    if pad:
        start[-1, -pad:] = 0
        freq[-1, -pad:] = 16384
    state = initial.view(torch.int16).cuda().long() & 65535 | 65536
    emitted = torch.empty_like(entry)
    for j in range(len(rows) - 1, -1, -1):
        f = freq[j]
        active = state >= f << 18
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode='floor')
        state = (quotient << 14) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return ((state.int().cpu(), words.cpu()), table)

def article_copy_decode(params, counts, side, mask, packed, table):
    seed, words = packed
    parent, cls = article_previous_rows(side, mask)
    rows, total, pad = article_ans_rows(counts, len(seed))
    borders = article_intervals(table.cuda(), cls, pad, len(seed))
    width = borders[:, :, 3].contiguous()
    bounds = torch.nn.functional.pad(borders, (1, 0), value=16384)
    lanes = torch.arange(len(seed), device=cls.device)
    base = rows * 4096
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device='cuda', dtype=torch.int32)
    decoded = torch.empty(rows.shape, device='cuda', dtype=torch.int16)
    dec = params['dec']
    for j in range(len(rows)):
        m = state.int() & 16383
        w = width[j]
        pred = m >= w
        choice = (m[:, None] < borders[j]).sum(1).clamp_max(3)
        z = torch.div(m << 12, w, rounding_mode='floor').clamp_max(4095)
        entry = dec[base[j] + z]
        decoded[j] = torch.where(pred, 256 + choice, entry & 255)
        lo = entry >> 8 & 4095
        hi = lo + (entry >> 20 & 4095)
        start = torch.where(pred, bounds[j, lanes, choice + 1], lo * w + 4095 >> 12)
        freq = torch.where(pred, bounds[j, lanes, choice], hi * w + 4095 >> 12) - start
        u = (state >> 14) * freq + m - start
        if pad and j == len(rows) - 1:
            u[-pad:] = state[-pad:]
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    data = decoded.flatten()[:15 * total].view(total, 15)
    row, col = (data >= 256).nonzero(as_tuple=True)
    ptr = parent[row, data[row, col].long() - 256]
    slot = torch.empty((total, 15), device=data.device, dtype=torch.int32)
    slot[row, col] = torch.arange(len(ptr), device=data.device, dtype=torch.int32)
    for _ in range(len(side[0]).bit_length()):
        target = torch.where(data[ptr, col] >= 256, ptr, row)
        ptr = ptr[slot[target, col].long()]
    data[row, col] = data[ptr, col]
    k, v, g = data.byte().cpu().split([8, 6, 1], dim=1)
    gain = torch.frombuffer(bytearray(zlib.compress(g.contiguous().numpy(), 1)), dtype=torch.uint8)
    return (k.contiguous(), v.contiguous(), gain, state.short().view(torch.uint8).cpu())

def article_latent_parents(x):
    a = x.flatten(1).float()
    n = len(a)
    norm = a.square().sum(1)
    pos = torch.arange(n, device=x.device)
    refs = []
    for i in range(0, n, 512):
        cost = norm - 2 * (a[i:i + 512] @ a.T)
        cost.masked_fill_(pos[None, :] >= pos[i:i + 512, None], torch.inf)
        refs.append(cost.argmin(-1))
    return torch.cat(refs)

def article_latent_classes(c):
    col = torch.arange(128, device=c.device)
    return torch.where(c[:, None] > 0, 127 + c[:, None].long(), col[None, :])

def article_latent_plan(x):
    d = x.cuda()
    a = torch.stack([d >> 4, d & 15], 2)
    n = len(a)
    parent = article_latent_parents(a)
    residual = a - a[parent] & 15
    sd = ((residual.float() + 8) % 16 - 8).square().mean((1, 2)).sqrt()
    cutoff = sd.new_tensor([0.35, 0.7, 1.05, 1.4, 1.75, 2.1, 2.5])
    group = 1 + (sd[:, None] > cutoff).sum(1)
    dist = (residual[:, :, 0] * 16 + residual[:, :, 1]).long()
    cls = torch.zeros_like(parent)
    cols = torch.arange(128, device=d.device)

    def fit(data, ix):
        hist = torch.zeros((136 * 16, 2), device=d.device, dtype=torch.int32)
        cells = 16 * article_latent_classes(ix)[:, :, None] + data.long()
        hist.scatter_add_(0, cells.flatten(0, 1), torch.ones_like(cells.flatten(0, 1), dtype=torch.int32))
        return hist.view(136, 16, 2).transpose(1, 2)

    def to_hist(count):
        h = count.float().sqrt()
        return (h * (240 / h.amax((1, 2), keepdim=True).clamp_min(240))).round().byte().cpu()
    count = fit(a, cls)
    count[128:] = fit(residual, group)[128:]
    cost = -article_nibble_model(to_hist(count)).float().log2()
    saving = (cost[cols, d.long()] - cost[127 + group[:, None], dist]).sum(1)
    use = (saving > 20) & (torch.arange(n, device=d.device) > 0)
    cls = torch.where(use, group, 0)
    digits = torch.where(use[:, None, None], residual, a)
    hist = to_hist(fit(digits, cls))
    offset = (torch.arange(n, device=d.device) - parent) * use
    meta = torch.cat([cls.byte(), offset.short().view(torch.uint8)]).cpu()
    blob = article_standardize_bytes(zlib.compress(meta.numpy(), 1))
    return ((digits[:, :, 0] * 16 + digits[:, :, 1]).long(), cls, hist, blob)

def article_latent_encode(x, lanes=2048, bank=None):
    d, cls, hist, blob = article_latent_plan(x)
    prob = article_nibble_model(hist)
    base = prob.cumsum(1, dtype=torch.int32) - prob
    pad = -d.numel() % lanes
    if pad:
        d = torch.nn.functional.pad(d, (0, 0, 0, pad // 128))
        cls = torch.nn.functional.pad(cls, (0, pad // 128))
    tables = article_latent_classes(cls)
    freq = prob[tables, d].view(-1, lanes).long()
    start = base[tables, d].view(-1, lanes)
    state = torch.full((lanes,), 65536, device='cuda', dtype=torch.long) if bank is None else bank[:lanes].cuda().long() & 4294967295
    emitted = torch.empty_like(start)
    for j in range(len(start) - 1, -1, -1):
        f = freq[j]
        active = state >= f << 20
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode='floor')
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return (len(x), hist, blob, state.int().cpu(), words.cpu())

def article_latent_decode(pair, shape, bank=None):
    count, hist, blob, seed, words = pair
    if isinstance(seed, int):
        seed = bank[:seed]
    lanes = len(seed)
    steps = (count * 128 + lanes - 1) // lanes
    meta = article_standardize_bytes(zlib.decompress(blob.numpy())).cuda()
    cls = meta[:count].int()
    delta = meta[count:].clone().view(torch.int16).long()
    cls = torch.nn.functional.pad(cls, (0, steps * lanes // 128 - count))
    base = (article_latent_classes(cls) * 4096).int().view(-1, lanes)
    freq = article_nibble_model(hist)
    lookup = (freq << 12) + freq.cumsum(1, dtype=torch.int32) - freq << 8
    lookup = lookup | torch.arange(256, device=freq.device, dtype=torch.int32)[None]
    dec = torch.repeat_interleave(lookup.flatten(), freq.flatten(), output_size=136 * 4096)
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device='cuda', dtype=torch.int32)
    decoded = torch.empty((steps, lanes), device='cuda', dtype=torch.uint8)
    for j in range(steps):
        m = state.int() & 4095
        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * (entry >> 20 & 4095) + m - (entry >> 8 & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    if bank is not None:
        bank[:lanes].copy_(state.int().cpu())
    raw = decoded.flatten()[:count * 128].view(count, 128)
    x = torch.stack([raw >> 4, raw & 15], 2)
    idx = torch.arange(count, device=x.device)
    parent = idx - delta
    root = delta == 0
    value = torch.where(root[:, None, None], 0, x)
    for _ in range(count.bit_length()):
        value = value + value[parent] & 15
        parent = parent[parent]
    x = value + x[parent] & 15
    return (x[:, :, 0] * 16 + x[:, :, 1]).view(shape).cpu()


class KVCompressor(_CompleteCodec):
    """Keep v13 reconstruction on incomplete chats and articles."""
    def __init__(self, model, tokenizer):
        super().__init__(model,tokenizer)
        self._article = _ArticleCodec(self)

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        if n >= 2048 and self.tok is not None:
            ids = torch.as_tensor(info["input_ids"],device=kv[0][0].device).view(1,-1)
            if ids.numel() == n and complete_prompt(self.tok,ids):
                return super().compress(kv,queries,info)
        sdpa = torch.nn.attention
        backend = sdpa.SDPBackend
        with sdpa.sdpa_kernel([
            backend.FLASH_ATTENTION, backend.EFFICIENT_ATTENTION, backend.MATH
        ]):
            return "article", self._article.compress(kv,queries,info)

    @torch.inference_mode()
    def decompress(self, packet):
        if packet[0] == "article":
            return self._article.decompress(restore_device(packet[1]))
        return super().decompress(packet)
