"""KV cache compression: KVzip-style eviction + transform coding + importance-aware entropy-coded scalar quantization.

K: undo RoPE -> subtract calibrated mean -> query-energy weighting -> PCA basis (assets.pt)
V: subtract calibrated mean -> PCA basis
Scalar quantizer (ECSQ); step depends on a retained KV pair importance tier (high / medium / low).
Symbols are entropy coded with rANS (one stream per layer/kv/head/channel, triton kernels);
per stream and tier a generalized-Gaussian model (lo, hi, mu, scale, shape) is stored and the
decoder rebuilds the identical integer frequency tables.
The first `sink` tokens are stored raw (bf16).
"""
import math
import os
from contextlib import ExitStack

import torch
from transformers import DynamicCache
import triton
import triton.language as tl

CFG = {
    "kd": -1,
    "kd_hi": 1.9,
    "vd": -1,
    "vd_hi": 2.35,
    "sink": 4,
    "rope_theta": 1000000.0,
    "hi_frac": 0.0,
    "win": 16,
    "acc": 0.0,
    "acc_stride": 8,
    "fwd": 0,
    "pool": 1,
    "lay_batch": 9,
    "rnd": 0.5,
    "lmul": None,
    "padmask": True,
    "pyr": 0.0,
    "tiers": [[1.0, 1.9, 2.35]],
    "keep": 0.30,
    "importance_quant": [[1.5, 1.9], [1.9, 2.35], [2.2, 2.7]],
    "minh": 0.02,
    "replay": True,
    "rp_chunk": 1024,
    "head_red": "max"
}

QMAX = 2047
SB = 16
M = 1 << SB
BETAS = [0.5, 0.7, 1.0, 1.4, 2.0]
MULS = [0.8, 0.9, 1.0, 1.12, 1.25]


@triton.jit
def _rans_enc(sym_ptr, cum_ptr, tier_ptr, out_ptr, flag_ptr, xfin_ptr, S, T, A1, SPL, NT,
              BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    s = pid * BLOCK + tl.arange(0, BLOCK)
    m = s < S
    lay = s // SPL
    s64 = s.to(tl.int64)
    x = tl.full([BLOCK], 65536, tl.int64)
    for i in range(T):
        t = T - 1 - i
        sy = tl.load(sym_ptr + t.to(tl.int64) * S + s64, mask=m, other=0).to(tl.int64)
        tr = tl.load(tier_ptr + lay * T + t, mask=m, other=0).to(tl.int64)
        base = (s64 * NT + tr) * A1 + sy
        c = tl.load(cum_ptr + base, mask=m, other=0).to(tl.int64)
        f = tl.load(cum_ptr + base + 1, mask=m, other=1).to(tl.int64) - c
        e = (x >= (f << 16)) & m
        o = i.to(tl.int64) * S + s64
        tl.store(out_ptr + o, (x & 65535).to(tl.int32), mask=e)
        tl.store(flag_ptr + o, e.to(tl.int8), mask=m)
        x = tl.where(e, x >> 16, x)
        x = (x // f) * 65536 + (x % f) + c
    tl.store(xfin_ptr + s64, x, mask=m)


@triton.jit
def _rans_dec(words_ptr, end_ptr, xfin_ptr, cum_ptr, tier_ptr, sym_ptr, S, T, A1, SPL, NT,
              LOGA: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    s = pid * BLOCK + tl.arange(0, BLOCK)
    m = s < S
    lay = s // SPL
    s64 = s.to(tl.int64)
    x = tl.load(xfin_ptr + s64, mask=m, other=65536)
    ptr = tl.load(end_ptr + s64, mask=m, other=0) - 1
    for t in range(T):
        tr = tl.load(tier_ptr + lay * T + t, mask=m, other=0).to(tl.int64)
        slot = x & 65535
        tb = (s64 * NT + tr) * A1
        lo = tl.zeros([BLOCK], tl.int64)
        hi = tl.full([BLOCK], 1 << LOGA, tl.int64)
        for _ in tl.static_range(LOGA):
            mid = (lo + hi) // 2
            cm = tl.load(cum_ptr + tb + mid, mask=m, other=0).to(tl.int64)
            go = cm <= slot
            lo = tl.where(go, mid, lo)
            hi = tl.where(go, hi, mid)
        c = tl.load(cum_ptr + tb + lo, mask=m, other=0).to(tl.int64)
        f = tl.load(cum_ptr + tb + lo + 1, mask=m, other=1).to(tl.int64) - c
        x = f * (x >> 16) + slot - c
        need = (x < 65536) & m
        w = tl.load(words_ptr + ptr, mask=need, other=0).to(tl.int64)
        x = tl.where(need, (x << 16) | w, x)
        ptr = ptr - need.to(tl.int64)
        tl.store(sym_ptr + t.to(tl.int64) * S + s64, lo.to(tl.int32), mask=m)


def _pack_bits(codes, bits):
    n = codes.numel()
    pad = (-n) % 8
    c = torch.nn.functional.pad(codes.flatten().to(torch.int32), (0, pad))
    w = (1 << torch.arange(8, device=c.device, dtype=torch.int32))
    planes = []
    for j in range(bits):
        p = ((c >> j) & 1).view(-1, 8)
        planes.append((p * w).sum(1).to(torch.uint8))
    return torch.cat(planes)


def _unpack_bits(packed, bits, n):
    m = (n + 7) // 8
    w = (1 << torch.arange(8, device=packed.device, dtype=torch.int32))
    out = torch.zeros(m * 8, dtype=torch.int32, device=packed.device)
    for j in range(bits):
        p = packed[j * m:(j + 1) * m].to(torch.int32)
        out |= (((p[:, None] & w) > 0).to(torch.int32) << j).flatten()
    return out[:n]


def _build_cum(lo, hi, mu, sc, bi, A1):
    """integer cumulative frequency tables [N, A1] (A1 = 2**LOGA + 1). Deterministic."""
    N = lo.shape[0]
    dev = lo.device
    A = A1 - 1
    j = torch.arange(A, device=dev, dtype=torch.float64)
    nsym = (hi - lo + 1).to(torch.int64)
    valid = j[None, :] < nsym[:, None].double()
    xs = lo.double()[:, None] + j[None, :]
    beta = torch.tensor(BETAS, device=dev, dtype=torch.float64)[bi.long()]
    z = ((xs - mu.double()[:, None]) / sc.double()[:, None]).abs().pow(beta[:, None])
    z = torch.where(valid, -z, torch.full_like(z, -1e300))
    p = torch.softmax(z, 1)
    f = torch.where(valid, torch.floor(p * (M - nsym)[:, None].double()).to(torch.int64) + 1,
                    torch.zeros(1, dtype=torch.int64, device=dev))
    rem = M - f.sum(1)
    f[torch.arange(N, device=dev), p.argmax(1)] += rem
    cum = torch.zeros(N, A1, dtype=torch.int64, device=dev)
    cum[:, 1:] = f.cumsum(1)
    return cum.to(torch.int32)


def _fit(sym, tier, S, NT):
    """sym [T,S] int (signed), tier [T,S] (0/1) -> per (stream,tier) params, flat index s*2+tier."""
    dev = sym.device
    N = S * NT
    key = (torch.arange(S, device=dev)[None, :] * NT + tier).flatten()
    v = sym.flatten().long()
    big = torch.full((N,), 1 << 30, dtype=torch.int64, device=dev)
    lo = big.scatter_reduce(0, key, v, "amin", include_self=True)
    hi = (-big).scatter_reduce(0, key, v, "amax", include_self=True)
    used = lo <= hi
    lo = torch.where(used, lo, torch.zeros_like(lo)); hi = torch.where(used, hi, torch.zeros_like(hi))
    cnt = torch.zeros(N, device=dev).index_add_(0, key, torch.ones_like(v, dtype=torch.float))
    mu = torch.zeros(N, device=dev).index_add_(0, key, v.float()) / cnt.clamp_min(1)
    mu = mu.half()
    rng = int((hi - lo).max()) + 1
    hist = torch.zeros(N, rng, device=dev)
    hist.view(-1).index_add_(0, key * rng + (v - lo[key]), torch.ones_like(v, dtype=torch.float))
    xs = lo[:, None].float() + torch.arange(rng, device=dev).float()[None]
    valid = torch.arange(rng, device=dev)[None] <= (hi - lo)[:, None]
    d = (xs - mu.float()[:, None]).abs()
    best = torch.full((N,), float("inf"), device=dev)
    bsc = torch.ones(N, device=dev); bbi = torch.zeros(N, dtype=torch.int64, device=dev)
    for bi, b in enumerate(BETAS):
        mom = ((hist * d.pow(b)).sum(1) / cnt.clamp_min(1)).clamp_min(1e-4)
        base = (b * mom).pow(1.0 / b)
        for mul in MULS:
            sc = (base * mul).clamp(1e-3, 6e4).half().float()
            lg = -(d / sc[:, None]).pow(b)
            lg = torch.where(valid, lg, torch.full_like(lg, -1e30))
            lp = lg - lg.logsumexp(1, keepdim=True)
            cost = -(hist * lp).sum(1)
            better = cost < best
            best = torch.where(better, cost, best)
            bsc = torch.where(better, sc, bsc)
            bbi = torch.where(better, torch.full_like(bbi, bi), bbi)
    return lo.to(torch.int16), hi.to(torch.int16), mu, bsc.half(), bbi.to(torch.uint8)


def _loga(lo, hi):
    return max(1, int(math.ceil(math.log2(int((hi.long() - lo.long()).max()) + 1 + 1e-9))))


USE_TRITON = [True]


def _enc_torch(rel, cum, tier_lay, out, flag, S, T, A1, SPL, NT):
    """pure-torch rANS encoder, bit-identical to _rans_enc (fallback if triton is unavailable)."""
    dev = rel.device
    s = torch.arange(S, device=dev, dtype=torch.int64)
    lay = s // SPL
    cumf = cum.view(-1).long()
    x = torch.full((S,), 65536, dtype=torch.int64, device=dev)
    tl64 = tier_lay.long()
    for i in range(T):
        t = T - 1 - i
        base = (s * NT + tl64[lay, t]) * A1 + rel[t].long()
        c = cumf[base]
        f = cumf[base + 1] - c
        e = x >= (f << 16)
        out[i] = (x & 65535).to(torch.int32)
        flag[i] = e.to(torch.int8)
        x = torch.where(e, x >> 16, x)
        x = (x // f) * 65536 + (x % f) + c
    return x


def _dec_torch(words, end, xfin, cum, tier_lay, sym, S, T, A1, SPL, NT, LOGA):
    dev = words.device
    s = torch.arange(S, device=dev, dtype=torch.int64)
    lay = s // SPL
    cumf = cum.view(-1).long()
    w64 = words.long()
    x = xfin.clone()
    ptr = end - 1
    tl64 = tier_lay.long()
    for t in range(T):
        tb = (s * NT + tl64[lay, t]) * A1
        slot = x & 65535
        lo = torch.zeros(S, dtype=torch.int64, device=dev)
        hi = torch.full((S,), 1 << LOGA, dtype=torch.int64, device=dev)
        for _ in range(LOGA):
            mid = (lo + hi) // 2
            go = cumf[tb + mid] <= slot
            lo = torch.where(go, mid, lo)
            hi = torch.where(go, hi, mid)
        c = cumf[tb + lo]
        f = cumf[tb + lo + 1] - c
        x = f * (x >> 16) + slot - c
        need = x < 65536
        w = w64[ptr.clamp(0, max(w64.numel() - 1, 0))] if w64.numel() else torch.zeros_like(x)
        x = torch.where(need, (x << 16) | w, x)
        ptr = ptr - need.long()
        sym[t] = lo.to(torch.int32)


def ec_encode(sym, tier_lay, SPL, NT):
    """sym [T,S] int32 signed symbols, tier_lay [nl,T] int32 (0 lo / 1 hi). Returns dict."""
    T, S = sym.shape
    dev = sym.device
    nl = S // SPL
    ps = [_fit(sym[:, j * SPL:(j + 1) * SPL], tier_lay[j][:, None].expand(T, SPL), SPL, NT) for j in range(nl)]
    lo, hi, mu, sc, bi = [torch.cat([p_[i] for p_ in ps]) for i in range(5)]
    muc = (mu.float() * 16).round().clamp(-127, 127).to(torch.int8)
    scc = (sc.float().clamp_min(1e-6).log2() * 16).round().clamp(-127, 127).to(torch.int8)
    mu, sc = _deq_mu(muc), _deq_sc(scc)
    LOGA = _loga(lo, hi)
    A1 = (1 << LOGA) + 1
    cum = _build_cum(lo.long(), hi.long(), mu.float(), sc.float(), bi, A1).contiguous()
    lov = lo.to(torch.int32).view(S, NT)
    for j in range(nl):  # in place: sym -> symbol index relative to (stream, tier) lower bound
        sym[:, j * SPL:(j + 1) * SPL] -= lov[j * SPL:(j + 1) * SPL][:, tier_lay[j].long()].t()
    rel = sym
    out = torch.empty(T, S, dtype=torch.int32, device=dev)
    flag = torch.empty(T, S, dtype=torch.int8, device=dev)
    xfin = torch.empty(S, dtype=torch.int64, device=dev)
    BLOCK = 64
    grid = (triton.cdiv(S, BLOCK),)
    done = False
    if USE_TRITON[0]:
        try:
            _rans_enc[grid](rel, cum, tier_lay.contiguous(), out, flag, xfin, S, T, A1, SPL, NT, BLOCK=BLOCK)
            done = True
        except Exception:
            USE_TRITON[0] = False
    if not done:
        xfin = _enc_torch(rel, cum, tier_lay, out, flag, S, T, A1, SPL, NT)
    fl = flag.t().bool()
    words = out.t()[fl]
    cnt = fl.sum(1)
    rec = {"w": (words - 32768).to(torch.int16), "T": T, "S": S, "NT": NT}
    rec.update(_pack_params(lo.long(), hi.long(), muc, scc, bi, cnt, xfin, S, NT))
    return rec


def _deq_mu(c):
    return c.float() / 16


def _deq_sc(c):
    return torch.pow(2.0, c.float() / 16)


def _small(x):
    """store an int tensor in the narrowest signed dtype."""
    if x.numel() == 0 or (x.min() >= -128 and x.max() <= 127):
        return x.to(torch.int8)
    if x.min() >= -32768 and x.max() <= 32767:
        return x.to(torch.int16)
    return x.to(torch.int32)


def _pack_params(lo, hi, mu, sc, bi, cnt, xfin, S, NT):
    r = hi - lo
    act = r > 0                                 # [S*NT] streams/tiers with more than one symbol
    sact = act.view(S, NT).any(1)               # [S] streams that emit anything
    return {"lo": _small(lo), "r": _small(r[act]), "am": _pack_bits(act.to(torch.int32), 1),
            "mu": mu[act], "sc": sc[act], "bi": _pack_bits(bi[act].to(torch.int32), 3),
            "cnt": _small(cnt[sact]), "x": (xfin[sact] - (1 << 31)).to(torch.int32)}


def _unpack_params(rec, S, NT):
    N = S * NT
    dev = rec["lo"].device
    act = _unpack_bits(rec["am"], 1, N).bool()
    sact = act.view(S, NT).any(1)
    lo = rec["lo"].long()
    hi = lo.clone(); hi[act] += rec["r"].long()
    muc = torch.zeros(N, dtype=torch.int8, device=dev); muc[act] = rec["mu"]
    scc = torch.zeros(N, dtype=torch.int8, device=dev); scc[act] = rec["sc"]
    mu, sc = _deq_mu(muc), _deq_sc(scc)
    bi = torch.zeros(N, dtype=torch.long, device=dev); bi[act] = _unpack_bits(rec["bi"], 3, int(act.sum())).long()
    cnt = torch.zeros(S, dtype=torch.long, device=dev); cnt[sact] = rec["cnt"].long()
    x = torch.full((S,), 65536, dtype=torch.long, device=dev); x[sact] = rec["x"].long() + (1 << 31)
    return lo, hi, mu, sc, bi, cnt, x


def ec_decode(rec, tier_lay, SPL):
    T, S, NT = rec["T"], rec["S"], rec["NT"]
    lo, hi, mu, sc, bi, cnt, xf = _unpack_params(rec, S, NT)
    LOGA = _loga(lo, hi)
    A1 = (1 << LOGA) + 1
    cum = _build_cum(lo, hi, mu, sc, bi, A1).contiguous()
    words = (rec["w"].to(torch.int32) + 32768).contiguous()
    end = cnt.cumsum(0).contiguous()
    xfin = xf.contiguous()
    sym = torch.empty(T, S, dtype=torch.int32, device=words.device)
    BLOCK = 64
    grid = (triton.cdiv(S, BLOCK),)
    done = False
    if USE_TRITON[0]:
        try:
            _rans_dec[grid](words, end, xfin, cum, tier_lay.contiguous(), sym, S, T, A1, SPL, NT, LOGA=LOGA, BLOCK=BLOCK)
            done = True
        except Exception:
            USE_TRITON[0] = False
    if not done:
        _dec_torch(words, end, xfin, cum, tier_lay, sym, S, T, A1, SPL, NT, LOGA)
    lov = lo.to(torch.int32).view(S, NT)
    for j in range(S // SPL):
        sym[:, j * SPL:(j + 1) * SPL] += lov[j * SPL:(j + 1) * SPL][:, tier_lay[j].long()].t()
    return sym


class KVCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        self.cfg = dict(CFG)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        a = torch.load(path, map_location="cuda")
        self.tok = tokenizer
        self.sets = []
        for pre in ("en_", "zh_"):  # 0: English-calibrated, 1: bilingual (en+zh) calibrated
            p = {k[len(pre):]: v.float() for k, v in a.items() if k.startswith(pre)}
            w = p["q_w"]
            self.sets.append(dict(p=p, ksw=w.clamp_min(w.amax(-1, keepdim=True) * 1e-4).sqrt(),
                                  kbasis=p["kw_basis"], vbasis=p["v_basis"], vrms=p["v_eig"].mean(-1).sqrt()))
        self._use(0)
        c = self.cfg
        theta = c["rope_theta"]
        if model is not None and getattr(model.config, "rope_theta", None):
            theta = float(model.config.rope_theta)
        D = self.p["k_basis"].shape[-1]
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device="cuda").float() / D))
        self.model = model
        self._rep = None
        self._qwin, self._qstr = {}, {}

    def _use(self, i):
        st = self.sets[i]
        self.p, self.ksw, self.kbasis, self.vbasis, self.vrms = st["p"], st["ksw"], st["kbasis"], st["vbasis"], st["vrms"]

    def _lang(self, info):
        """1 if the prompt is mostly CJK text (use bilingual calibration), else 0."""
        try:
            ids = info["input_ids"]
            ids = ids.flatten().tolist() if hasattr(ids, "flatten") else list(ids)
            txt = self.tok.decode(ids[:4096] + ids[-4096:]) if self.tok is not None else ""
        except Exception:
            return 0
        letters = sum(1 for ch in txt if ch.isalpha())
        cjk = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff" or "\uac00" <= ch <= "\ud7af")
        return int(letters > 0 and cjk / letters > 0.2)

    @torch.no_grad()
    def _replay(self, kv, info):
        """Query-agnostic importance (KVzip-style context replay, as in the team's ilsao submission):
        teacher-force 'repeat the passage' over 1024-token chunks against the full prefilled cache and
        record, per (layer, kv head, position), the peak attention weighted by the value's output-projection
        energy / residual norm. Compress-time only; hooks are removed before returning."""
        m = self.model
        n = kv[0][0].size(2)
        L = len(kv)
        ids = torch.as_tensor(info["input_ids"], device="cuda").reshape(1, -1)
        if ids.size(1) != n:
            return None
        scores = torch.zeros(L, 8, n, device="cuda")
        inst = self.tok.encode("\n\nRepeat the preceding passage exactly, starting here:\n", add_special_tokens=False)
        suffix = self.tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        grams = []
        for layer in m.model.layers:
            w = layer.self_attn.o_proj.weight.reshape(-1, 32, 128).transpose(0, 1).float()
            grams.append((w.transpose(1, 2) @ w).reshape(8, 4, 128, 128))
            del w
        C = self.cfg["rp_chunk"]
        for start in range(0, n, C):
            stop = min(n, start + C)
            replay = torch.cat((ids.new_tensor([inst]), ids[:, max(0, start - 8):start], ids.new_tensor([suffix]), ids[:, start:stop]), 1)
            cache = DynamicCache()
            for li, (k, v) in enumerate(kv):
                cache.update(k.contiguous(), v.contiguous(), li)

            def hook(module, args, kw, output, start=start, stop=stop, cache=cache, R=replay.size(1)):
                l = module.layer_idx
                h = kw["hidden_states"]
                q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
                co, si = kw["position_embeddings"]
                a, b = q.chunk(2, -1)
                q = q * co[:, None] + torch.cat((-b, a), -1) * si[:, None]
                q = q[0].reshape(8, 4, -1, 128)
                keys = cache.layers[l].keys[0]
                skip = min(4, start)
                local = torch.cat((keys[:, :skip], keys[:, start:stop], keys[:, n:]), 1)
                end = skip + stop - start
                value = kv[l][1][0, :, start:stop].float()[:, None]
                infl = ((value @ grams[l]) * value).sum(-1).clamp_min(0).sqrt()
                rn = h[0].float().norm(dim=-1).clamp_min(1e-6)
                peak = scores.new_zeros(8, stop - start)
                pos = torch.arange(R, device="cuda")
                QC = self.cfg.get("rp_q", 128)
                for i in range(0, R, QC):
                    qq = q[:, :, i:i + QC]
                    lg = (qq.flatten(1, 2) @ local.transpose(1, 2)).reshape(8, 4, qq.size(2), -1).float() / 128 ** .5
                    lg[..., end:].masked_fill_(pos[None, :] > pos[i:i + QC, None], -torch.inf)
                    pr = lg.softmax(-1)[..., skip:end]
                    wgt = pr * infl[:, :, None] / rn[i:i + qq.size(2)][None, None, :, None]
                    peak = torch.maximum(peak, wgt.amax((1, 2)))
                scores[l, :, start:stop] = peak

            with ExitStack() as stack:
                for layer in m.model.layers:
                    hd = layer.self_attn.register_forward_hook(hook, with_kwargs=True)
                    stack.callback(hd.remove)
                m.model(input_ids=replay, past_key_values=cache, use_cache=True)
            del cache
        del grams
        return scores

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        """store only (RoPE-applied) queries; all scores are computed in compress() against kv keys."""
        c = self.cfg
        S = c["acc_stride"]
        W = max(1, int(self.query_window))
        self._qwin[layer_idx] = queries[:, :, -W:].clone()
        if c["acc"] > 0:
            self._qstr[layer_idx] = queries[0, :, S - 1::S].clone()

    def _acc_scores(self, li, keys):
        c = self.cfg
        S = c["acc_stride"]
        n = keys.shape[2]
        H = keys.shape[1]
        qa = self._qstr[li]
        g = qa.shape[0] // H
        pos_q = torch.arange(S - 1, n, S, device=keys.device)[:qa.shape[1]]
        pos_k = torch.arange(n, device=keys.device)
        causal = pos_k[None, :] > pos_q[:, None]
        out = torch.zeros(H, n, device=keys.device)
        for h in range(H):
            qq = qa[h * g:(h + 1) * g].float()
            lg = torch.einsum("gmd,nd->gmn", qq, keys[0, h].float()) / math.sqrt(keys.shape[-1])
            lg.masked_fill_(causal, float("-inf"))
            out[h] = lg.softmax(-1).sum(1).amax(0)
            del lg
        viewers = (pos_q[None, :] >= pos_k[:, None]).sum(1).clamp_min(1).float()
        return out / viewers

    def _importance(self, li, k, q, n):
        c = self.cfg
        if self._rep is not None:
            s = self._rep[li]
            s = s.amax(0) if c["head_red"] == "max" else s.mean(0)
            if c["pool"] > 1:
                s = torch.nn.functional.avg_pool1d(s[None, None], c["pool"], 1, c["pool"] // 2)[0, 0]
            out = s.clone()
            out[n - min(c["win"], n):] = 1e9
            return out
        if li in self._qwin and self._qwin[li].shape[2] <= n:
            q = self._qwin[li]  # documented RoPE-applied queries from observe_prefill
        H = k.shape[1]; W = q.shape[2]; g = q.shape[1] // H
        lg = torch.einsum("hgwd,hnd->hgwn", q[0].float().view(H, g, W, -1), k[0].float()) / math.sqrt(k.shape[-1])
        pq = torch.arange(n - W, n, device=k.device); pk = torch.arange(n, device=k.device)
        lg = lg.masked_fill(pk[None, :] > pq[:, None], float("-inf"))
        s = lg.softmax(-1).mean(2).amax(1)  # [H,n]
        body = max(n - c["win"], 1)
        s = s / s[:, :body].sum(-1, keepdim=True).clamp_min(1e-9)
        if c["acc"] > 0 and li in self._qstr and self._qstr[li].shape[1] == n // c["acc_stride"]:
            a = self._acc_scores(li, k); a[:, :c["sink"]] = 0
            a = a / a[:, :body].sum(-1, keepdim=True).clamp_min(1e-9)
            s = (1 - c["acc"]) * s + c["acc"] * a
        s = s.amax(0)
        if c["pool"] > 1:
            s = torch.nn.functional.avg_pool1d(s[None, None], c["pool"], 1, c["pool"] // 2)[0, 0]
        out = s.clone()
        for j in range(1, c["fwd"] + 1):
            out[j:] = torch.maximum(out[j:], s[:-j] * (0.97 ** j))
        out[n - min(c["win"], n):] = 1e9
        return out

    def _cs(self, n, device):
        t = torch.arange(n, device=device).float()
        f = torch.outer(t, self.inv_freq)
        emb = torch.cat([f, f], -1)
        return emb.cos(), emb.sin()

    @staticmethod
    def _rot_half(x):
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], -1)

    def _tdef(self):
        """tier table: index 0 = rest (kd, vd); 1.. = importance-ranked tiers [frac, kd, vd]."""
        c = self.cfg
        tiers = c.get("tiers") or ([[c["hi_frac"], c["kd_hi"], c["vd_hi"]]] if c["hi_frac"] > 0 else [])
        return [[1.0, c["kd"], c["vd"]]] + [list(t) for t in tiers]

    def _steps(self, li, tier):
        """per (kv, head, token) step [2,H,T] for layer li given tier [T]."""
        td = self._tdef()
        kdt = torch.tensor([t[1] for t in td], device=tier.device, dtype=torch.float)
        vdt = torch.tensor([t[2] for t in td], device=tier.device, dtype=torch.float)
        H = self.vrms.shape[1]
        lm = 1.0 if not self.cfg.get("lmul") else float(self.cfg["lmul"][li])
        ks = kdt[tier.long()][None, :].expand(H, -1) * lm
        vs = vdt[tier.long()][None, :] * self.vrms[li][:, None] * lm
        return torch.stack([ks, vs], 0)  # [2,H,T]

    @torch.no_grad()
    def _select(self, kv, queries, n, S):
        """global budget over (layer, head, position): bitmap [L, H, T] of kept body positions."""
        c = self.cfg
        L, H = len(kv), kv[0][0].shape[1]
        T = n - S
        if T == 0:
            return torch.zeros(L, H, 0, dtype=torch.int32, device=kv[0][0].device)
        if self._rep is not None:
            s = self._rep[:, :, S:].clone()
        else:
            s = torch.stack([self._importance(li, kv[li][0], queries[li], n)[S:] for li in range(L)])[:, None].expand(L, H, T).clone()
        s[:, :, max(0, T - c["win"]):] = float("inf")
        if c["minh"] > 0:  # guarantee a minimum share per head
            m = max(1, min(T, int(round(c["minh"] * T))))
            top = s.topk(m, dim=-1).indices
            s.scatter_(-1, top, float("inf"))
        k = max(1, min(s.numel(), int(round(c["keep"] * s.numel()))))
        bm = torch.zeros(s.numel(), dtype=torch.int32, device=s.device)
        bm[s.flatten().topk(k, sorted=False).indices] = 1
        return bm.view(L, H, T)

    @staticmethod
    def _quant_tiers(scores, bm):
        """Rank retained pairs globally; 0=high, 1=medium, 2=low."""
        tiers = torch.zeros_like(bm, dtype=torch.int32)
        kept = bm.flatten().nonzero(as_tuple=True)[0]
        if kept.numel() == 0:
            return tiers
        ranked = kept[scores.reshape(-1)[kept].argsort(descending=True)]
        n = ranked.numel()
        high, medium = round(n / 6), round(n / 2)
        flat = tiers.view(-1)
        flat[ranked[high:medium]] = 1
        flat[ranked[medium:]] = 2
        return tiers

    @torch.no_grad()
    def compress(self, kv, queries, info):
        c = self.cfg
        lang = self._lang(info)
        self._use(lang)
        self._rep = self._replay(kv, info) if (c.get("replay") and self.model is not None) else None
        n = kv[0][0].shape[2]
        S = min(c["sink"], n)
        T = n - S
        dev = kv[0][0].device
        cos, sin = self._cs(n, dev)
        L = len(kv)
        H, D = kv[0][0].shape[1], kv[0][0].shape[3]
        SPL = 2 * D
        bm = self._select(kv, queries, n, S)
        if T == 0:
            scores = bm.float()
        elif self._rep is not None:
            scores = self._rep[:, :, S:]
        else:
            scores = torch.stack([
                self._importance(li, kv[li][0], queries[li], n)[S:]
                for li in range(L)
            ])[:, None].expand_as(bm)
        tiers = self._quant_tiers(scores, bm)
        del scores
        self._rep = None
        step_table = torch.as_tensor(c["importance_quant"], device=dev, dtype=torch.float32)
        if step_table.shape != (3, 2) or not torch.isfinite(step_table).all() or (step_table <= 0).any():
            raise ValueError("importance_quant must contain three positive finite K/V step pairs")
        out = {"lang": lang, "n": n, "S": S, "sk": [], "sv": [], "mask": [], "ec": []}
        out["qtier"] = []
        out["qsteps"] = step_table.cpu().tolist()
        out["lay_batch"] = c["lay_batch"]
        LB = c["lay_batch"]
        for l0 in range(0, L, LB):
            ls = list(range(l0, min(L, l0 + LB)))
            parts = []
            for li in ls:
                k, v = kv[li]
                out["sk"].append(k[0, :, :S].clone()); out["sv"].append(v[0, :, :S].clone())
                out["mask"].append(_pack_bits(bm[li].flatten(), 1))
                hh, pp = bm[li].nonzero(as_tuple=True)  # rows ordered by head, then position
                kp = pp + S
                kf = k[0].float()
                kf = (kf * cos - self._rot_half(kf) * sin)[hh, kp]
                vf = v[0].float()[hh, kp]
                y = torch.einsum("rd,rde->re", (kf - self.p["k_mean"][li][hh]) * self.ksw[li][hh], self.kbasis[li][hh])
                z = torch.einsum("rd,rde->re", vf - self.p["v_mean"][li][hh], self.vbasis[li][hh])
                tier = tiers[li, hh, pp]
                out["qtier"].append(_pack_bits(tier, 2))
                ks = step_table[tier.long(), 0]
                vs = step_table[tier.long(), 1] * self.vrms[li][hh]
                u = torch.cat([y / ks[:, None], z / vs[:, None]], 1)
                parts.append(((u.sign() * (u.abs() + c["rnd"]).floor()).clamp(-QMAX, QMAX).to(torch.int32), hh))
                del y, z, u, kf, vf
            R = max(1, max(p_[0].shape[0] for p_ in parts))
            sym = torch.zeros(R, len(ls) * SPL, dtype=torch.int32, device=dev)
            tl_ = torch.zeros(len(ls), R, dtype=torch.int32, device=dev)  # tier 0 = padding (all-zero stream)
            for j, (q_, hh) in enumerate(parts):
                sym[:q_.shape[0], j * SPL:(j + 1) * SPL] = q_
                tl_[j, :q_.shape[0]] = hh.to(torch.int32) + 1
            out["ec"].append(ec_encode(sym, tl_, SPL, H + 1))
            del sym, parts
        self._qwin, self._qstr = {}, {}
        return out

    @torch.no_grad()
    def decompress(self, compressed):
        o = compressed
        self._use(int(o.get("lang", 0)))
        n, S = o["n"], o["S"]
        T = n - S
        L = len(o["sk"])
        H, D = o["sk"][0].shape[0], o["sk"][0].shape[2]
        SPL = 2 * D
        cos, sin = self._cs(n, "cuda")
        c = self.cfg
        res = []
        step_table = torch.as_tensor(o["qsteps"], device=o["sk"][0].device, dtype=torch.float32) if "qsteps" in o else None
        LB = o.get("lay_batch", c["lay_batch"])
        for bi, l0 in enumerate(range(0, L, LB)):
            ls = list(range(l0, min(L, l0 + LB)))
            info_ = []
            for li in ls:
                bm = _unpack_bits(o["mask"][li], 1, H * T).view(H, T)
                info_.append(bm.nonzero(as_tuple=True))
            R = max(1, max(h_.numel() for h_, _ in info_))
            tl_ = torch.zeros(len(ls), R, dtype=torch.int32, device="cuda")
            for j, (hh, _) in enumerate(info_):
                tl_[j, :hh.numel()] = hh.to(torch.int32) + 1
            symall = ec_decode(o["ec"][bi], tl_, SPL)
            for j, li in enumerate(ls):
                hh, pp = info_[j]
                k = torch.zeros(H, n, D, dtype=torch.bfloat16, device="cuda")
                v = torch.zeros(H, n, D, dtype=torch.bfloat16, device="cuda")
                msk = torch.zeros(1, H, n, dtype=torch.bool, device="cuda")
                k[:, :S] = o["sk"][li].to(torch.bfloat16); v[:, :S] = o["sv"][li].to(torch.bfloat16)
                msk[:, :, :S] = True
                if hh.numel():
                    sym = symall[:hh.numel(), j * SPL:(j + 1) * SPL].float()
                    kp = pp + S
                    if step_table is None:  # legacy uniform payload
                        y = sym[:, :D] * c["kd_hi"]
                        z = sym[:, D:] * (c["vd_hi"] * self.vrms[li][hh])[:, None]
                    else:
                        tier = _unpack_bits(o["qtier"][li], 2, hh.numel()).long()
                        ks = step_table[tier, 0]
                        vs = step_table[tier, 1] * self.vrms[li][hh]
                        y = sym[:, :D] * ks[:, None]
                        z = sym[:, D:] * vs[:, None]
                    kk = torch.einsum("re,rde->rd", y, self.kbasis[li][hh]) / self.ksw[li][hh] + self.p["k_mean"][li][hh]
                    kk = kk * cos[kp] + self._rot_half(kk) * sin[kp]
                    vv = torch.einsum("re,rde->rd", z, self.vbasis[li][hh]) + self.p["v_mean"][li][hh]
                    k[hh, kp] = kk.to(torch.bfloat16); v[hh, kp] = vv.to(torch.bfloat16)
                    msk[0, hh, kp] = True
                res.append((k[None].contiguous(), v[None].contiguous(), msk))
        return res
