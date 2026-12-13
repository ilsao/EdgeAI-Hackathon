"""Conditional V calibration for complete, non-thinking prompts.

Build from asp_extended by default, or use --parent asp_reef. The delayed
path is inherited unchanged, as are the sparse short answer codec, the
archive layout, and the decoder. The extra work occurs only in compress().

The long fit chooses sparse prefix columns by the reduction in regularized
attention-output error conditional on columns already used. Refit the INT4
group scales jointly against that same objective. Compare candidate paths on
transient teacher-forced trajectories. Only the selected INT4 V differences,
scales and coordinates accompany the existing quantized packet.
"""
import argparse
import json
from hashlib import sha256

from build import SUB, materialize, swap
from freeze import fixed


SOURCES = {
    "asp_extended": "9b2639eaf1f7ba82aee3c971e07a7ba386fb9ac9484274979205563eb967d2d4",
    "asp_reef": "f7eecbcfa812ec74de0ba05015cb8855fcb4176ece27c93d0a6008695368876a",
}

OPTIONS = '''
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
'''


ROUTE = '''                            obs, mass, tokens, labels, goal, ended = probe
                            if short and ended and tokens.size(1) <= self.direct_steps:
                                packet = direct_packet(self, kv, ids, obs, mass, tokens, labels)
                                if packet is not None:
                                    return packet
                            if goal is not None:
                                return self.bridge_compress(kv, queries, info, (obs, tokens, goal, ended))
'''


PROBE = '''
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
        k, v = cache.layers[i].keys[0], cache.layers[i].values[0]
        end = v[:, n - 1:].clone()
        if direct:
            # Preserve the short-prompt path including its mass estimate.
            logits = (q @ k.transpose(1, 2)).float() / 128**.5
            right = logits[:, :, n - 1:]
            right.masked_fill_(future, -torch.inf)
            target = logits.softmax(-1).bfloat16() @ v
            mass.append(logits[:, :, :n - 1].logsumexp(-1))
        else:
            # The unprojected attention output is already available from
            # o_proj. Do not repeat the full prefix attention computation.
            right = (q @ k[:, n - 1:].transpose(1, 2)).float() / 128**.5
            right.masked_fill_(future, -torch.inf)
            target = None if student else torch.cat(outputs[i], 0).view(
                width, 8, 4, 128).transpose(0, 1).flatten(1, 2)
        observations.append((q, right.contiguous(), end, target))
    return observations, torch.cat(mass) if mass else None


def direct_probe(obj, kv, ids, extend):
    ids = ids.reshape(1, -1).cuda()
    n = ids.numel()
    cache = DynamicCache.from_legacy_cache([(k[:, :, :-1], v[:, :, :-1]) for k, v in kv])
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
        for t in range(min(96, count)):
            tokens.append(token)
            pos = token.new_tensor([n - 1 + t])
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
    cache = DynamicCache.from_legacy_cache(
        [(k[:, :, :-1], v[:, :, :-1]) for k, v, _ in layers])
    with ExitStack() as stack:
        recording = stretch_hooks(model, stack, False)
        model.model(input_ids=tokens, past_key_values=cache, use_cache=True)
    return stretch_observations(recording, cache, n, student=True)[0]


'''

FIT = '''
def stretch_check(model, layers, tokens, goal, split):
    # The complete rollout may be longer than any training sequence below.
    # All scores are computed only by the encoder and discarded afterwards.
    pred = local_logits(model, layers, tokens)
    wrong = pred.argmax(-1) != goal.argmax(-1)
    kl = (goal.exp() * (goal - pred)).sum(1).clamp_min(0.)
    loss = kl + .15 * wrong.float()
    avg = .28 * loss[:4].mean() + .72 * loss.mean()
    unseen = loss[split:].mean() if split < len(loss) else avg
    prefix = (~wrong).int().cumprod(0).sum()
    # Avoid treating the many easy high-margin steps like the informative
    # choices. Weights and equation selection only see the training prefix.
    p = goal[:split].topk(2, dim=-1).values
    vulnerable = (p[:, 1] - p[:, 0]).clamp_max(0.).exp()
    risk = kl[:split].clamp(0., 3.).sqrt() + vulnerable + 1.5 * wrong[:split].float()
    return torch.stack([avg, unseen, prefix.float(), wrong.float().mean()]).tolist(), risk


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
        score, _ = stretch_check(model, add_delta(layers, block), tokens, goal, split)
        return score
    finally:
        for idx, original, (_, v, _) in zip(index, saved, layers):
            v[0, h, idx] = original


'''

PACKET = '''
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
                (q[:, :4*horizon], right[:, :4*horizon, :horizon],
                 suffix[:, :horizon], tgt[:, :4*horizon])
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
'''


def apply_stretch(raw):
    """Replace only the complete-prompt producer and its transient fit."""
    raw = swap(raw, "    extended_margin = 0.02", "    extended_margin = 0.02\n" + OPTIONS)
    route = raw.index("                            obs, mass, tokens, labels, goal = probe")
    finish = raw.index("        return self.bridge_compress(kv, queries, info)\n", route)
    raw = raw[:route] + ROUTE + raw[finish:]
    start = raw.index("def direct_probe(obj, kv, ids, extend):")
    end = raw.index("# Each 128-channel vector", start)
    raw = raw[:start] + PROBE + raw[end:]
    old_fit = raw.index("def extended_cost(model, layers, tokens, goal, split):")
    if not raw.rstrip().endswith("return result if bool(accept) else packet"):
        raise ValueError("Unexpected trailer following the extended-prompt fit")
    return raw[:old_fit] + FIT + PACKET


def program(parent="asp_extended", opts=None):
    if parent not in SOURCES:
        raise ValueError(f"Unsupported parent {parent}")
    raw = (SUB / parent / "compress.py").read_text()
    if sha256(raw.encode()).hexdigest() != SOURCES[parent]:
        raise ValueError(f"Expected the frozen {parent} source")
    settings = dict(direct_steps=32, direct_demand=0., extended_rows=32,
                    extended_budget=62., extended_drop=.19, extended_holdout=6)
    settings.update(opts or {})
    return fixed(apply_stretch(raw), settings)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parent", choices=tuple(SOURCES), default="asp_extended")
    p.add_argument("--name", default="asp_stretch")
    p.add_argument("--opts", default="{}", help="JSON object of static KVCompressor options")
    a = p.parse_args()
    if not a.name.startswith("asp_stretch"):
        p.error("use an independent name starting with asp_stretch")
    materialize(a.name, program(a.parent, json.loads(a.opts)), SUB / a.parent / "assets.pt")
