"""KV cache compression: transform coding + entropy-coded scalar quantization (no token eviction).

K: undo RoPE -> subtract calibrated mean -> query-energy weighting -> PCA basis (assets.pt)
V: subtract calibrated mean -> PCA basis
Uniform step quantizer (ECSQ); step depends on a per-token importance tier (hi / lo).
Symbols are entropy coded with rANS (one stream per layer/kv/head/channel, triton kernels);
per stream and tier a generalized-Gaussian model (lo, hi, mu, scale, shape) is stored and the
decoder rebuilds the identical integer frequency tables.
The first `sink` tokens are stored raw (bf16).
"""
import math
import os

import torch
import triton
import triton.language as tl

CFG = {
    "kd": 1.9,
    "kd_hi": 0.65,
    "vd": 2.35,
    "vd_hi": 0.76,
    "sink": 4,
    "rope_theta": 1000000.0,
    "hi_frac": 0.0,
    "win": 64,
    "acc": 0.3,
    "acc_stride": 8,
    "fwd": 48,
    "pool": 7,
    "lay_batch": 9,
    "rnd": 0.5,
    "lmul": None,
    "pyr": 0.0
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
        self._acc = {}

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
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        c = self.cfg
        if c["acc"] <= 0 or c["hi_frac"] <= 0:
            return
        S = c["acc_stride"]
        n = keys.shape[2]
        H = keys.shape[1]
        g = queries.shape[1] // H
        pos_q = torch.arange(S - 1, n, S, device=keys.device)
        pos_k = torch.arange(n, device=keys.device)
        causal = pos_k[None, :] > pos_q[:, None]
        out = torch.zeros(H, n, device=keys.device)
        for h in range(H):
            qq = queries[0, h * g:(h + 1) * g, pos_q].float()
            lg = torch.einsum("gmd,nd->gmn", qq, keys[0, h].float()) / math.sqrt(keys.shape[-1])
            lg.masked_fill_(causal, float("-inf"))
            out[h] = lg.softmax(-1).sum(1).amax(0)
        viewers = (pos_q[None, :] >= pos_k[:, None]).sum(1).clamp_min(1).float()
        self._acc[layer_idx] = out / viewers

    def _importance(self, li, k, q, n):
        c = self.cfg
        H = k.shape[1]; W = q.shape[2]; g = q.shape[1] // H
        lg = torch.einsum("hgwd,hnd->hgwn", q[0].float().view(H, g, W, -1), k[0].float()) / math.sqrt(k.shape[-1])
        pq = torch.arange(n - W, n, device=k.device); pk = torch.arange(n, device=k.device)
        lg = lg.masked_fill(pk[None, :] > pq[:, None], float("-inf"))
        s = lg.softmax(-1).mean(2).amax(1)  # [H,n]
        body = max(n - c["win"], 1)
        s = s / s[:, :body].sum(-1, keepdim=True).clamp_min(1e-9)
        if c["acc"] > 0 and li in self._acc and self._acc[li].shape[1] == n:
            a = self._acc[li].clone(); a[:, :c["sink"]] = 0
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
    def compress(self, kv, queries, info):
        c = self.cfg
        lang = self._lang(info)
        self._use(lang)
        n = kv[0][0].shape[2]
        S = min(c["sink"], n)
        T = n - S
        dev = kv[0][0].device
        cos, sin = self._cs(n, dev)
        L = len(kv)
        H, D = kv[0][0].shape[1], kv[0][0].shape[3]
        SPL = 2 * H * D
        out = {"lang": lang, "n": n, "S": S, "sk": [], "sv": [], "mask": [], "ec": []}
        td = self._tdef()
        NT = len(td)
        MB = max(1, (NT - 1).bit_length())
        out["NT"] = NT
        tiers = []
        for li, (k, v) in enumerate(kv):
            out["sk"].append(k[0, :, :S].clone()); out["sv"].append(v[0, :, :S].clone())
            tier = torch.zeros(T, dtype=torch.int32, device=dev)
            if NT > 1:
                order = self._importance(li, k, queries[li], n)[S:].argsort(descending=True)
                pos = 0
                ml = 1.0 + c["pyr"] * (1 - 2 * li / max(L - 1, 1))
                for ti in range(1, NT):
                    cnt = min(int(round(td[ti][0] * T * ml)), T - pos)
                    tier[order[pos:pos + cnt]] = ti
                    pos += cnt
            out["mask"].append(_pack_bits(tier, MB))
            tiers.append(tier)
        drop = torch.tensor([t[1] < 0 for t in td], device=dev)
        keeps = [(~drop[t.long()]).nonzero().flatten() for t in tiers]  # kept body positions per layer
        LB = c["lay_batch"] if c["pyr"] == 0 else 1
        for l0 in range(0, L, LB):
            ls = list(range(l0, min(L, l0 + LB)))
            Tk = keeps[l0].numel()
            sym = torch.empty(Tk, len(ls) * SPL, dtype=torch.int32, device=dev)
            for j, li in enumerate(ls):
                k, v = kv[li]
                kf = k[0].float()
                kp = keeps[li] + S
                kf = (kf * cos - self._rot_half(kf) * sin)[:, kp]
                y = torch.einsum("hnd,hde->hne", (kf - self.p["k_mean"][li][:, None]) * self.ksw[li][:, None], self.kbasis[li])
                z = torch.einsum("hnd,hde->hne", v[0, :, kp].float() - self.p["v_mean"][li][:, None], self.vbasis[li])
                st = self._steps(li, tiers[li][keeps[li]])  # [2,H,Tk]
                u = torch.stack([y, z], 0) / st[..., None]
                q = (u.sign() * (u.abs() + c["rnd"]).floor()).clamp(-QMAX, QMAX)  # [2,H,T,D]
                sym[:, j * SPL:(j + 1) * SPL] = q.permute(2, 0, 1, 3).reshape(Tk, SPL).to(torch.int32)
                del q, u, y, z, kf
            tl_ = torch.stack([tiers[li][keeps[li]] for li in ls], 0)
            out["ec"].append(ec_encode(sym, tl_, SPL, NT))
            del sym
        self._acc = {}
        return out

    @torch.no_grad()
    def decompress(self, compressed):
        o = compressed
        self._use(int(o.get("lang", 0)))
        n, S = o["n"], o["S"]
        T = n - S
        L = len(o["sk"])
        H, D = o["sk"][0].shape[0], o["sk"][0].shape[2]
        SPL = 2 * H * D
        cos, sin = self._cs(n, "cuda")
        NT = o["NT"]
        MB = max(1, (NT - 1).bit_length())
        tiers = [_unpack_bits(m, MB, T) for m in o["mask"]]
        drop = torch.tensor([t[1] < 0 for t in self._tdef()], device="cuda")
        keeps = [(~drop[t.long()]).nonzero().flatten() for t in tiers]
        res = []
        LB = self.cfg["lay_batch"] if self.cfg["pyr"] == 0 else 1
        for bi, l0 in enumerate(range(0, L, LB)):
            ls = list(range(l0, min(L, l0 + LB)))
            Tk = keeps[l0].numel()
            tl_ = torch.stack([tiers[li][keeps[li]] for li in ls], 0)
            sym = ec_decode(o["ec"][bi], tl_, SPL)  # [Tk, nl*SPL]
            for j, li in enumerate(ls):
                q = sym[:, j * SPL:(j + 1) * SPL].view(Tk, 2, H, D).permute(1, 2, 0, 3).float()
                q = q * self._steps(li, tiers[li][keeps[li]])[..., None]
                kk = torch.einsum("hne,hde->hnd", q[0], self.kbasis[li]) / self.ksw[li][:, None] + self.p["k_mean"][li][:, None]
                kp = keeps[li] + S
                kk = kk * cos[kp] + self._rot_half(kk) * sin[kp]
                vv = torch.einsum("hne,hde->hnd", q[1], self.vbasis[li]) + self.p["v_mean"][li][:, None]
                k = torch.cat([o["sk"][li].float(), kk], 1)
                v = torch.cat([o["sv"][li].float(), vv], 1)
                res.append((k[None].to(torch.bfloat16).contiguous(), v[None].to(torch.bfloat16).contiguous()))
        return res
