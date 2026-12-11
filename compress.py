"""KV cache compressor for Qwen3-8B (v1).

Pipeline
  1. SnapKV scoring: softmax attention of the last W prompt queries over all
     keys, summed over the 4 query heads of each KV head, max-pooled.
  2. Ada-KV selection: per layer, one top-k over all 8 heads x S positions
     (each head first gets a small guaranteed share). Attention sinks and the
     prompt tail are always kept. Per-head masks pad the ragged lengths.
  3. Quantization: K is un-RoPE'd and quantized per channel (scale shared by
     all kept tokens of that head); V is quantized per token. RoPE is
     re-applied in decompress at the original positions.
  4. Everything is packed into one uint8 tensor (selection bitmaps, codes,
     fp16 scales) to avoid per-tensor serialization overhead.

decompress is pure tensor math on the packed buffer plus constants computed in
__init__ (rope inv_freq and CONFIG).
"""
import math
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

CONFIG = {
    "query_window": 64,
    "budget": 0.10,        # avg fraction of positions kept per (layer, head)
    "min_keep": 256,       # lower bound on avg kept positions per head
    "sink": 8,             # always keep the first `sink` tokens
    "tail": 64,            # always keep the last `tail` tokens
    "keep_after": 3,       # a token inherits the max score of the `keep_after` tokens before it
    "keep_before": 3,      # ... and of the `keep_before` tokens after it (v1: 3/3 = maxpool 7)
    "chunk": 1,            # select contiguous chunks of this many tokens (1 = per token)
    "gqa_agg": "sum",      # how the 4 query heads of a KV head are combined: sum | max
    # --- CompressKV (Lin et al., SuRE 2026; github.com/TUDa-HWAI/CompressKV-Official) ---
    "scorer": "snapkv",    # snapkv | compresskv | global (question-agnostic, see observe_prefill)
    "global_q": 256,       # global: number of query positions sampled over the prompt
    # --- KVzip (Kim et al., NeurIPS'25; github.com/snu-mllab/KVzip): question-agnostic ---
    "kvzip_chunk": 2000,   # context chunk length for the reconstruction pass
    "kvzip_sink": 3,       # leading prompt tokens (chat-template user header) treated as sink
    "global_budget": False,  # one threshold over all (layer, head, token) scores (KVzip pair level)
    "kvzip_plus": False,   # KVzip+ (KVzap, arXiv 2601.07891): weight each query head's max attention by
                           # ||W_O^g v|| (normalized by its per-layer mean instead of ||h||; compress only)
    "k_codec": "minmax",   # "qw": uniform step per (head, channel) from the query energy E[q_c^2] of the
                           # KVzip repeat queries (attention-logit-weighted error), rANS with 16 classes
    "k_step": 0.35,        # qw step = k_step * rms(sqrt(w)(k - mu)) / sqrt(w_c)
    "k_A": 128,            # qw code alphabet (clamped)
    "v_codec": "minmax",   # "ecsq": per-token RMS, then uniform step v_step * sigma per (head, channel)
    "v_step": 2.0,
    "v_A": 32,
    "ecsq_noclip": True,   # widen per-(head, channel) steps so no code is clamped
    "edge_raw": [0, 0],    # [first, last]: selected positions < first or >= S - last are stored as raw bf16
                           # (excluded from the quantizer statistics)
    "tm_chunk": 1024,      # scorer "tm": KVzip+ replay as in the teammate's plus3 submission (OJ 95.46 at
                           # 15%): chunks of tm_chunk tokens, 8-token cue, attention x ||W_O v|| / ||h_query||,
                           # first 4 / last 8 forced, one global top-k of `budget` over (layer, head, token)
    "pca": False,          # rotate K (query-energy weighted space) and V (RMS-normalized) per (layer, KV
                           # head) by offline PCA bases (assets.pt: pca_k_U, pca_v_U) before ECSQ + rANS
    "pca_k_step": 0.5,     # uniform step in the rotated weighted K space, x rms per head
    "pca_v_step": 0.5,     # uniform step in the rotated V space, x rms per head
    "raw_below": 5,        # S < raw_below: store raw bf16 (fixed per-layer overhead would exceed 2x)
    "soft": False,         # soft eviction: besides the `budget` share kept at full precision (hi tier),
                           # the next `soft_lo` share of (layer, head, token) scores is kept coarsely
    "soft_lo": 0.20,
    "lo_k_mult": 3.0,      # lo-tier K / V quantizer steps = hi steps x these
    "lo_v_mult": 3.0,
    "lo_rms_u8": True,     # lo-tier per-token V RMS as 8-bit log2 code (1/8 octave) instead of fp16
    "rep_protect": False,  # keep, in every head, tokens inside n-grams that repeat in the context
                           # (few-shot format markers such as "类别：" score low in KVzip: easy to copy)
    "rep_n": 6,            # tokens kept from the start of each matching line
    "rep_min": 3,          # a line-start pattern (first 2 tokens of a line) must occur this often
    "rep_cap": 0.05,       # at most this share of the context; patterns added by count, most frequent
                           # first, skipping any that would exceed the cap
    "kvzip_lang": "en",    # "auto": Chinese repeat prompt when the context is mostly CJK
    "budget_zh": None,     # budget for mostly-CJK contexts (None: same as budget)
    "zh_frac": 0.3,        # share of CJK tokens above which a context counts as Chinese
    "vfit": False,         # refit kept V by ridge least squares so that the KVzip repeat queries see the
                           # same context attention output as with the full cache (Attention Matching)
    "vfit_q": 512,         # repeat queries sampled per chunk (x4 query heads per KV head)
    "vfit_lam": 1.0,       # ridge strength relative to mean diag(P^T P), pulls toward the original V
    "ckv_first_k": 4,      # number of semantic retrieval query heads per layer
    "ckv_window": 8,       # last prompt queries used by the compresskv scorer (<= query_window)
    "ckv_pool": 5,         # avg-pool kernel of the compresskv scorer
    "share_heads": False,  # one selection per layer shared by all 8 KV heads (index cost / 8)
    "layer_budget": "uniform",  # uniform | ckv (error-aware allocation from assets)
    "ckv_min_layer": 32,   # error-aware allocation: min tokens per layer; max = 3x average
    "ada_floor": 0.2,      # share of the layer budget split uniformly over heads
    "k_bits": 4,           # 1, 2, 4 or 8 (16 = keep bf16)     [codec minmax]
    "v_bits": 4,
    # --- codec ---
    "codec": "minmax",     # minmax (per-channel K / per-token V) | kvtc (PCA transform coding)
    "kvtc_k_bits": 3.0,    # kvtc: average bits per K value (allocated over PCA components)
    "kvtc_v_bits": 2.0,    # kvtc: average bits per V value
    "kvtc_v_norm": True,   # kvtc: store one fp16 RMS per (token, head) for V
    "kvtc_raw": 4,         # kvtc: first positions stored as bf16 (attention sinks)
    "kvtc_step": 1.0,      # kvtc: multiplier on the Gaussian-optimal quantizer step
    # --- decompress output layout ---
    "pad_full": False,     # return L = S per layer (evicted slots hidden by the mask)
    "pad_garbage": False,  # pad_full: fill evicted slots with large random values (OJ mask probe)
    # --- question-aware switch ---
    "entropy": False,      # rANS-code the minmax K/V codes (lossless; bits <= 4 only)
    "ans_ctx": "head",     # rANS frequency table per: head | channel (per head-channel)
    "noq_cfg": None,       # dict of overrides used when the prompt does NOT end with the
                           # assistant generation prompt (question arrives later), e.g. KVzip;
                           # a 1-byte flag in the object tells decompress which branch ran
    "keep_all": False,     # keep every position (quantization only)
    "evict_needs_question": False,  # evict only when the prompt ends with the assistant
                                    # generation prompt (question already seen); else keep all
}

# ---- v4a: teammate plus3 selection (KVzip+ replay, 15% global, first 4 / last 8 raw bf16)
#      + query-weighted K / ECSQ V + rANS at distortion <= the teammate's 3-bit codec
CONFIG.update({
    "scorer": "tm",
    "kvzip_plus": True,
    "global_budget": False,
    "share_heads": False,
    "ada_floor": 0,
    "layer_budget": "uniform",
    "keep_after": 0,
    "keep_before": 0,
    "chunk": 1,
    "tail": 8,
    "sink": 8,
    "min_keep": 32,
    "budget": 0.15,
    "k_bits": 4,
    "v_bits": 2,
    "entropy": True,
    "ans_ctx": "head",
    "noq_cfg": None,
    "k_codec": "qw",
    "k_step": 0.5,
    "k_A": 128,
    "v_codec": "ecsq",
    "v_step": 0.7,
    "v_A": 32,
    "ecsq_noclip": True,
    "vfit": False,
    "keep_all": False,
    "codec": "minmax",
    "rep_protect": False,
    "kvzip_lang": "auto",
    "budget_zh": None,
    "zh_frac": 0.3,
    "pad_full": True,
    "pad_garbage": True,
    "soft": False,
    "edge_raw": [4, 8],
})

N_LAYERS, N_KV, N_Q, HD = 36, 8, 32, 128
GRP = N_Q // N_KV


# ------------------------------------------------------------------ bit packing
def pack_bits(codes, bits):
    """codes: uint8 tensor (any shape) with values < 2**bits, numel*bits % 8 == 0.
    Returns flat uint8."""
    flat = codes.reshape(-1)
    if bits == 8:
        return flat.to(torch.uint8)
    per = 8 // bits
    assert flat.numel() % per == 0
    x = flat.to(torch.int32).view(-1, per)
    shifts = torch.arange(0, 8, bits, device=flat.device, dtype=torch.int32)
    return (x << shifts).sum(-1).to(torch.uint8)


def unpack_bits(packed, bits, n):
    if bits == 8:
        return packed[:n]
    per = 8 // bits
    shifts = torch.arange(0, 8, bits, device=packed.device, dtype=torch.int32)
    x = (packed.to(torch.int32).unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
    return x.reshape(-1)[:n].to(torch.uint8)


def pack_planes(codes, widths):
    """codes [n, D] int (< 2**8) with per-element bit widths `widths` [n, D] in 0..8.
    Bit-plane packing: plane j holds bit j of every element whose width > j.
    Returns flat uint8; total bits = widths.sum(), padded per plane to bytes."""
    out = []
    for j in range(int(widths.max()) if widths.numel() else 0):
        m = widths > j
        bits = ((codes[m] >> j) & 1).to(torch.uint8)
        pad = (-bits.numel()) % 8
        if pad:
            bits = torch.cat([bits, bits.new_zeros(pad)])
        out.append(pack_bits(bits, 1))
    return torch.cat(out) if out else codes.new_zeros(0, dtype=torch.uint8)


def planes_nbytes(widths):
    return sum((int((widths > j).sum()) + 7) // 8 for j in range(int(widths.max()) if widths.numel() else 0))


def unpack_planes(buf, widths):
    codes = torch.zeros(widths.shape, dtype=torch.int32, device=widths.device)
    off = 0
    for j in range(int(widths.max()) if widths.numel() else 0):
        m = widths > j
        cnt = int(m.sum())
        nb = (cnt + 7) // 8
        bits = unpack_bits(buf[off:off + nb], 1, cnt).to(torch.int32)
        codes[m] |= bits << j
        off += nb
    return codes


# ------------------------------------------------------------------ rANS
# 32-bit state, byte renormalization, 12-bit probabilities (M = 4096).
# Symbols are split into lanes of ANS_B consecutive symbols; every lane is an
# independent rANS stream, encoded/decoded by one GPU thread (Triton).
ANS_PB = 12
ANS_M = 1 << ANS_PB
ANS_L = 1 << 23
ANS_B = 2048
ANS_LANES = 64


@triton.jit
def _ans_enc_kernel(sym_ptr, ctx_ptr, freq_ptr, cum_ptr, out_ptr, len_ptr, state_ptr,
                    N, NL, B: tl.constexpr, CAP: tl.constexpr, A: tl.constexpr,
                    LANES: tl.constexpr):
    lane = tl.program_id(0) * LANES + tl.arange(0, LANES)
    active = lane < NL
    start = lane.to(tl.int64) * B
    cnt = tl.minimum(N - start, B)
    x = tl.full([LANES], 1 << 23, tl.int64)
    ptr = tl.full([LANES], CAP, tl.int64)
    base = lane.to(tl.int64) * CAP
    for t in range(B):
        j = B - 1 - t
        valid = active & (j < cnt)
        idx = start + j
        s = tl.load(sym_ptr + idx, mask=valid, other=0).to(tl.int64)
        c = tl.load(ctx_ptr + idx, mask=valid, other=0).to(tl.int64)
        f = tl.load(freq_ptr + c * A + s, mask=valid, other=1).to(tl.int64)
        cf = tl.load(cum_ptr + c * (A + 1) + s, mask=valid, other=0).to(tl.int64)
        xmax = f << 19                     # ((L >> PB) << 8) * f
        for _r in tl.static_range(2):
            e = valid & (x >= xmax)
            ptr = tl.where(e, ptr - 1, ptr)
            tl.store(out_ptr + base + ptr, (x & 255).to(tl.uint8), mask=e)
            x = tl.where(e, x >> 8, x)
        x = tl.where(valid, ((x // f) << 12) + (x % f) + cf, x)
    tl.store(state_ptr + lane, x, mask=active)
    tl.store(len_ptr + lane, CAP - ptr, mask=active)


@triton.jit
def _ans_dec_kernel(in_ptr, off_ptr, state_ptr, ctx_ptr, freq_ptr, cum_ptr, sym_ptr,
                    N, NL, B: tl.constexpr, A: tl.constexpr, LOGA: tl.constexpr,
                    LANES: tl.constexpr):
    lane = tl.program_id(0) * LANES + tl.arange(0, LANES)
    active = lane < NL
    start = lane.to(tl.int64) * B
    cnt = tl.minimum(N - start, B)
    x = tl.load(state_ptr + lane, mask=active, other=1 << 23)
    p = tl.load(off_ptr + lane, mask=active, other=0)
    for j in range(B):
        valid = active & (j < cnt)
        idx = start + j
        c = tl.load(ctx_ptr + idx, mask=valid, other=0).to(tl.int64)
        slot = x & 4095
        lo = tl.zeros([LANES], tl.int64)
        for k in tl.static_range(LOGA):    # largest s with cum[s] <= slot
            step = A >> (k + 1)
            v = tl.load(cum_ptr + c * (A + 1) + lo + step, mask=valid, other=1 << 30).to(tl.int64)
            lo = tl.where(v <= slot, lo + step, lo)
        f = tl.load(freq_ptr + c * A + lo, mask=valid, other=1).to(tl.int64)
        cf = tl.load(cum_ptr + c * (A + 1) + lo, mask=valid, other=0).to(tl.int64)
        x = tl.where(valid, f * (x >> 12) + slot - cf, x)
        for _r in tl.static_range(2):
            r = valid & (x < (1 << 23))
            b = tl.load(in_ptr + p, mask=r, other=0).to(tl.int64)
            x = tl.where(r, (x << 8) | b, x)
            p = tl.where(r, p + 1, p)
        tl.store(sym_ptr + idx, lo.to(tl.uint8), mask=valid)


def ans_freqs(sym, ctx, nctx, A):
    """Per-context frequencies summing to ANS_M (every seen symbol >= 1). [nctx, A] int32."""
    cnt = torch.bincount(ctx.long() * A + sym.long(), minlength=nctx * A).view(nctx, A)
    tot = cnt.sum(1, keepdim=True)
    f = torch.where(cnt > 0, (cnt * ANS_M // tot.clamp_min(1)).clamp_min(1), torch.zeros_like(cnt))
    diff = torch.where(tot[:, 0] > 0, ANS_M - f.sum(1), torch.zeros_like(tot[:, 0]))
    am = f.argmax(1)
    f[torch.arange(nctx, device=f.device), am] += diff
    assert bool((f >= 0).all())
    return f.to(torch.int32)


def _ans_cum(freq):
    return F.pad(torch.cumsum(freq, 1), (1, 0)).to(torch.int32).contiguous()   # [nctx, A+1]


def ans_encode(sym, ctx, nctx, A, parts):
    """sym uint8 [N] < A (A = 2, 4, 8 or 16), ctx int32 [N] < nctx. Appends the
    frequency table (uint16), lane lengths (uint16), lane states (int32) and
    the byte streams to parts."""
    N = sym.numel()
    freq = ans_freqs(sym, ctx, nctx, A)
    parts.append(as_bytes(freq.to(torch.int16)))
    NL = (N + ANS_B - 1) // ANS_B
    if NL == 0:
        return
    CAP = 2 * ANS_B
    out = torch.empty(NL, CAP, dtype=torch.uint8, device=sym.device)
    lens = torch.empty(NL, dtype=torch.int64, device=sym.device)
    states = torch.empty(NL, dtype=torch.int64, device=sym.device)
    _ans_enc_kernel[(triton.cdiv(NL, ANS_LANES),)](
        sym.contiguous(), ctx.contiguous(), freq.contiguous(), _ans_cum(freq), out, lens, states,
        N, NL, B=ANS_B, CAP=CAP, A=A, LANES=ANS_LANES)
    keep = torch.arange(CAP, device=sym.device)[None, :] >= (CAP - lens)[:, None]
    parts += [as_bytes(lens.to(torch.int16)), as_bytes(states.to(torch.int32)), out[keep]]


def ans_decode(rd, ctx, nctx, A, N):
    freq = rd.take_as(nctx * A, torch.int16).to(torch.int32).view(nctx, A)
    freq = torch.where(freq < 0, freq + 65536, freq)      # 4096 fits; guard anyway
    NL = (N + ANS_B - 1) // ANS_B
    sym = torch.zeros(N, dtype=torch.uint8, device=ctx.device)
    if NL == 0:
        return sym
    lens = rd.take_as(NL, torch.int16).to(torch.int64)
    lens = torch.where(lens < 0, lens + 65536, lens)
    states = rd.take_as(NL, torch.int32).to(torch.int64)
    states = torch.where(states < 0, states + (1 << 32), states)
    data = rd.take(int(lens.sum()))
    off = torch.cumsum(lens, 0) - lens
    _ans_dec_kernel[(triton.cdiv(NL, ANS_LANES),)](
        data, off, states, ctx.contiguous(), freq.contiguous(), _ans_cum(freq), sym,
        N, NL, B=ANS_B, A=A, LOGA=A.bit_length() - 1, LANES=ANS_LANES)
    return sym


# optimal uniform (mid-rise) quantizer step for a unit Gaussian, by bit width (Max, 1960)
GAUSS_STEP = [0.0, 1.5958, 0.9957, 0.5860, 0.3352, 0.1881, 0.1041, 0.0569, 0.0308]


def as_bytes(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


class _Reader:
    def __init__(self, buf):
        self.buf, self.off = buf, 0

    def take(self, n):
        out = self.buf[self.off:self.off + n]
        self.off += n
        return out

    def take_as(self, numel, dtype):
        esz = torch.empty(0, dtype=dtype).element_size()
        # clone: the slice may start at an odd byte offset (e.g. after a 1-row bitmap)
        return self.take(numel * esz).clone().view(dtype)


def _hmean(x, hidx):
    """Per-head mean of rows of x [n, d] grouped by hidx [n] -> [N_KV, d]."""
    cnt = torch.bincount(hidx, minlength=N_KV).clamp_min(1).to(x.dtype)
    return torch.zeros(N_KV, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, hidx, x) / cnt[:, None]


def _rot_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class KVCompressor:
    query_window = CONFIG["query_window"]

    def __init__(self, model, tokenizer):
        self.cfg = dict(CONFIG)
        self.query_window = self.cfg["query_window"]
        theta = float(model.config.rope_theta)
        hd = int(getattr(model.config, "head_dim", HD))
        assert hd == HD
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        self.inv_freq = self.inv_freq.to(torch.float32).cuda()
        # token ids that end a prompt whose question is already present (chat template,
        # enable_thinking=False): "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.gen_suffix = None
        self.model = model        # module reference (allowed); used only inside compress
        self.kvz = None
        self.kvz_zh = None
        self.cjk = None
        self.ends_nl = None
        if tokenizer is not None:
            enc = lambda t: tokenizer.encode(t, add_special_tokens=False)
            self.kvz = {"first": enc("\n\nRepeat the previous context exactly."),
                        "next": enc("\n\nRepeat the part of the previous context exactly, starting with "),
                        "post": enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")}
            self.kvz_zh = {"first": enc("\n\n请原样重复上面的全部内容。"),
                           "next": enc("\n\n请原样重复上面内容中的一段，从这里开始："),
                           "post": self.kvz["post"]}
            # token id -> contains a CJK ideograph (deterministic, from the tokenizer vocabulary)
            vocab = tokenizer.get_vocab()
            cjk = torch.zeros(max(vocab.values()) + 1, dtype=torch.bool)
            nl = torch.zeros_like(cjk)
            for i in range(cjk.numel()):
                t = tokenizer.decode([i])
                cjk[i] = any("\u4e00" <= ch <= "\u9fff" for ch in t)
                nl[i] = t.endswith("\n")
            self.cjk = cjk.cuda()
            self.ends_nl = nl.cuda()
        self.kvz_tm = None
        if tokenizer is not None:
            self.kvz_tm = {"inst": tokenizer.encode("\n\nRepeat the preceding passage exactly, starting here:\n",
                                                    add_special_tokens=False),
                           "suffix": tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)}
        if tokenizer is not None:
            self.gen_suffix = tokenizer.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                               add_special_tokens=False)
        # calibrated constants (built offline by tools/calib_compresskv.py on our own data)
        self.head_idx = None      # [36, 32] query heads per layer, best retrieval head first
        self.layer_score = None   # [36] normalized per-layer eviction error
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        if os.path.exists(path):
            assets = torch.load(path, map_location="cuda")
            if "ckv_head_idx" in assets:
                self.head_idx = assets["ckv_head_idx"].long().cuda()
                self.layer_score = assets["ckv_layer_score"].double().cpu()
        alph = set()
        if self.cfg["entropy"]:
            alph |= {1 << b for b in (self.cfg["k_bits"], self.cfg["v_bits"]) if b <= 4}
        if self.cfg["k_codec"] == "qw":
            alph.add(self.cfg["k_A"])
        if self.cfg["v_codec"] == "ecsq":
            alph.add(self.cfg["v_A"])
        for A in sorted(alph):
            # compile the rANS kernels now (deterministic dummy data), not on the first item
            sym = (torch.arange(5000, device="cuda") % A).to(torch.uint8)
            ctx = torch.zeros(5000, dtype=torch.int32, device="cuda")
            parts = []
            ans_encode(sym, ctx, 1, A, parts)
            assert torch.equal(ans_decode(_Reader(torch.cat(parts)), ctx, 1, A, 5000), sym)
        self.pca = None
        if self.cfg["pca"]:
            assert os.path.exists(path) and "pca_k_U" in assets, "pca needs assets.pt (tools/calib_pca.py)"
            self.pca = (assets["pca_k_U"].float().cuda().contiguous(),
                        assets["pca_v_U"].float().cuda().contiguous())   # [36, 8, 128, 128]
        self.kvtc = None
        if self.cfg["codec"] == "kvtc":
            assert "kvtc_k_P" in assets, "codec kvtc needs assets.pt (tools/calib_kvtc.py)"
            self._setup_kvtc(assets)
        if self.cfg["scorer"] == "compresskv" or self.cfg["layer_budget"] == "ckv":
            assert self.head_idx is not None, "compresskv needs assets.pt (tools/calib_compresskv.py)"

    def _setup_kvtc(self, assets):
        self.kvtc = {}
        for kind in ("k", "v"):
            P = assets[f"kvtc_{kind}_P"].float().cuda()           # [36, 8, 128, 128]
            mu = assets[f"kvtc_{kind}_mu"].float().cuda()         # [36, 8, 128]
            lam = assets[f"kvtc_{kind}_lam"].double().cuda()      # [36, 8, 128]
            bits = self._allocate(lam, self.cfg[f"kvtc_{kind}_bits"])   # [36, 8, 128] int
            step = torch.tensor(GAUSS_STEP, dtype=torch.float64, device="cuda")[bits]
            step = (step * lam.clamp_min(0).sqrt() * self.cfg["kvtc_step"]).float()
            self.kvtc[kind] = (P, mu, bits, step)

    @staticmethod
    def _allocate(lam, avg_bits):
        """Integer bits per PCA component (0..8) per group, total = avg_bits * 128.
        Greedy on D(b) = lam * 4^-b: the k-th bit of component i gains
        lam_i * 4^-(k-1) * 3/4; take the largest gains (optimal since gains decrease in k)."""
        D = lam.shape[-1]
        total = int(round(avg_bits * D))
        k = torch.arange(1, 9, dtype=torch.float64, device=lam.device)
        gain = lam.clamp_min(1e-30)[..., None] * 4.0 ** (-(k - 1)) * 0.75   # [..., D, 8]
        flat = gain.reshape(*lam.shape[:-1], D * 8)
        top = flat.topk(min(total, D * 8), dim=-1).indices
        chosen = torch.zeros_like(flat, dtype=torch.bool).scatter_(-1, top, True)
        return chosen.view(*lam.shape, 8).sum(-1).to(torch.int32)

    # -------------------------------------------------------------- kvtc
    def _kvtc_encode(self, x, kind, li, hidx, parts):
        """x [n,128] fp32 rows of layer li, head hidx (pre-RoPE K or V)."""
        P, mu, bits, step = self.kvtc[kind]
        if kind == "v" and self.cfg["kvtc_v_norm"]:
            nrm = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6).to(torch.float16)
            parts.append(as_bytes(nrm))
            x = x / nrm.float()
        c = torch.empty_like(x)                                           # PCA coefficients
        for h in hidx.unique().tolist():
            m = hidx == h
            c[m] = (x[m] - mu[li, h]) @ P[li, h]
        w = bits[li, hidx]                                                # [n,128]
        half = (1 << w) >> 1
        st = step[li, hidx]
        q = torch.floor(c / st.clamp_min(1e-12)).to(torch.int32)
        q = torch.minimum(torch.maximum(q, -half), half - 1) + half
        q = torch.where(w > 0, q, torch.zeros_like(q))
        parts.append(pack_planes(q, w))

    def _kvtc_decode(self, rd, kind, li, hidx):
        P, mu, bits, step = self.kvtc[kind]
        n = hidx.numel()
        nrm = None
        if kind == "v" and self.cfg["kvtc_v_norm"]:
            nrm = rd.take_as(n, torch.float16).view(n, 1).float()
        w = bits[li, hidx]
        q = unpack_planes(rd.take(planes_nbytes(w)), w)
        half = (1 << w) >> 1
        c = torch.where(w > 0, (q - half).float() + 0.5, torch.zeros_like(q, dtype=torch.float32))
        c = c * step[li, hidx]
        x = torch.empty_like(c)
        for h in hidx.unique().tolist():
            m = hidx == h
            x[m] = c[m] @ P[li, h].T + mu[li, h]
        return x * nrm if nrm is not None else x

    # -------------------------------------------------------------- rope
    def _cos_sin(self, pos):
        f = pos.to(torch.float32)[:, None] * self.inv_freq[None, :]
        emb = torch.cat([f, f], dim=-1)
        return emb.cos(), emb.sin()

    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        """scorer=global: keep queries from `global_q` positions spread over the whole
        prompt (compress-process only; used by _scores_global, cleared in compress)."""
        if self.cfg["scorer"] != "global":
            return None
        S = queries.shape[2]
        n = min(self.cfg["global_q"], S)
        pos = torch.linspace(S // 8, S - 1, n, device=queries.device).round().long().unique()
        if layer_idx == 0:
            self._gq = {}
        self._gq[layer_idx] = (queries[0][:, pos].clone(), pos)
        return None

    # -------------------------------------------------------------- scoring
    @torch.no_grad()
    def _scores(self, q, k, li=0):
        if self.cfg["scorer"] == "compresskv":
            sc = self._scores_ckv(q, k, li)
        elif self.cfg["scorer"] == "kvzip" and getattr(self, "_kvz_sc", None) is not None:
            sc = self._kvz_sc[li]
        elif self.cfg["scorer"] == "global" and li in getattr(self, "_gq", {}):
            sc = self._scores_global(k, li)
        else:
            sc = self._scores_snapkv(q, k)
        a, b = self.cfg["keep_after"], self.cfg["keep_before"]
        if a + b > 0:
            # token i gets the max score over positions [i - a, i + b], so the
            # `a` tokens following a high-scoring token are kept with it
            x = F.pad(sc[:, None], (a, b), value=0.0)
            sc = F.max_pool1d(x, a + b + 1, stride=1)[:, 0]
        return sc

    @torch.no_grad()
    def _scores_ckv(self, q, k, li):
        """CompressKV: attention of the last `ckv_window` queries of the layer's top
        semantic retrieval heads, avg-pooled, averaged over those heads. The same
        score is returned for all 8 KV heads: [8, S]."""
        c = self.cfg
        S = k.shape[2]
        w = min(c["ckv_window"], q.shape[2])
        heads = self.head_idx[li, : c["ckv_first_k"]]                  # query heads
        qf = q[0, heads, -w:].float()                                    # [h, w, 128]
        kf = k[0, heads // GRP].float()                                  # [h, S, 128]
        logits = torch.bmm(qf, kf.transpose(1, 2)) / math.sqrt(HD)      # [h, w, S]
        qpos = S - w + torch.arange(w, device=k.device)
        kpos = torch.arange(S, device=k.device)
        logits.masked_fill_(kpos[None, None, :] > qpos[None, :, None], float("-inf"))
        sc = torch.softmax(logits, dim=-1).sum(1)                        # [h, S]
        ks = c["ckv_pool"]
        if ks > 1:
            sc = F.avg_pool1d(sc[:, None], ks, stride=1, padding=ks // 2)[:, 0]
        return sc.mean(0, keepdim=True).expand(N_KV, S)

    @torch.no_grad()
    def _scores_snapkv(self, q, k):
        """q [1,32,W,128] post-RoPE, k [1,8,S,128] -> [8,S] fp32 scores."""
        S, W = k.shape[2], q.shape[2]
        qf = q[0].float().reshape(N_KV, GRP * W, HD)
        kf = k[0].float()
        logits = torch.bmm(qf, kf.transpose(1, 2)) / math.sqrt(HD)  # [8, 4W, S]
        qpos = (S - W + torch.arange(W, device=k.device)).repeat(GRP)
        kpos = torch.arange(S, device=k.device)
        logits.masked_fill_(kpos[None, None, :] > qpos[None, :, None], float("-inf"))
        attn = torch.softmax(logits, dim=-1)                 # [8, 4W, S]
        if self.cfg["gqa_agg"] == "max":
            sc = attn.view(N_KV, GRP, W, S).sum(2).amax(1)
        else:
            sc = attn.sum(1)                                  # [8, S]
        return sc

    @torch.no_grad()
    def _kvzip_scores(self, kv, info):
        """KVzip context-reconstruction scores [36][8, S] (official repo, model/wrapper.py
        self_task + attention/score.py _get_score): for every chunk of the prompt,
        teacher-force "Repeat ... exactly." + assistant header + the chunk itself against
        the full cache; a key's score is the max attention it gets from any repeat query
        of its GQA group, softmax over [sink keys | the chunk's keys | repeat keys]."""
        from transformers import DynamicCache
        c = self.cfg
        S = int(kv[0][0].shape[2])
        dev = kv[0][0].device
        ids = info["input_ids"].reshape(-1).to(dev)
        s0 = min(c["kvzip_sink"], S)
        scores = [torch.zeros(N_KV, S, device=dev) for _ in range(N_LAYERS)]
        if S <= s0:
            return scores
        layers = self.model.model.layers
        cur = {}
        vw = None
        if c["kvzip_plus"]:
            # ||W_O^g v_t|| for every query head g of each KV head, via G_g = W_g^T W_g [128,128]
            vw = []
            for li in range(N_LAYERS):
                W = layers[li].self_attn.o_proj.weight                  # [hidden, 32*128]
                Wg = W.float().view(W.shape[0], N_Q, HD).transpose(0, 1)  # [32, hidden, 128]
                G = torch.bmm(Wg.transpose(1, 2), Wg).view(N_KV, GRP, HD, HD)
                V = kv[li][1][0].float()                                # [8, S, 128]
                n2 = torch.einsum("hsd,hgde,hse->hgs", V, G, V).clamp_min(0).sqrt()  # [8, 4, S]
                vw.append(n2 / n2.mean().clamp_min(1e-6))
                del Wg, G

        qw = qn = None
        if c["k_codec"] == "qw":
            qw = [0.0] * N_LAYERS
            qn = [0] * N_LAYERS
            self._qw = (qw, qn)
        vq = None
        if c["vfit"]:
            vq = [[] for _ in range(N_LAYERS)]
            self._vq = vq

        def make_hook(li):
            def hook(mod, args, kwargs, output):
                hs = kwargs.get("hidden_states", args[0] if args else None)
                cos, sin = kwargs["position_embeddings"]
                T = hs.shape[1]
                q = mod.q_norm(mod.q_proj(hs).view(1, T, N_Q, HD)).transpose(1, 2)
                if qw is not None:
                    qw[li] = qw[li] + q[0].float().pow(2).sum(1)                 # [32, 128] pre-RoPE
                    qn[li] += T
                kn = mod.k_norm(mod.k_proj(hs).view(1, T, N_KV, HD)).transpose(1, 2)
                cc, ss = cos.unsqueeze(1), sin.unsqueeze(1)
                q = (q * cc + _rot_half(q) * ss)[0].reshape(N_KV, GRP * T, HD)
                kn = (kn * cc + _rot_half(kn) * ss)[0]                     # [8, T, 128]
                a, b = cur["a"], cur["b"]
                K = kv[li][0][0]
                keys = torch.cat([K[:, :s0], K[:, a:b], kn], 1)             # [8, s0+m+T, 128]
                lg = torch.bmm(q.float(), keys.float().transpose(1, 2)) / math.sqrt(HD)   # [8, 4T, n]
                lg = lg.view(N_KV, GRP, T, -1)
                causal = torch.ones(T, T, dtype=torch.bool, device=dev).triu(1)
                lg[..., -T:].masked_fill_(causal, float("-inf"))
                p = torch.softmax(lg, -1)[..., s0:s0 + (b - a)]
                if vq is not None:
                    m = min(c["vfit_q"], T)
                    qi = torch.linspace(0, T - 1, m, device=dev).round().long()
                    vq[li].append(q.view(N_KV, GRP, T, HD)[:, :, qi].to(torch.bfloat16))
                if vw is not None:
                    scores[li][:, a:b] = (p.amax(dim=2) * vw[li][:, :, a:b]).amax(1)
                else:
                    scores[li][:, a:b] = p.amax(dim=(1, 2))
            return hook

        handles = []
        cache = DynamicCache(ddp_cache_data=[(k, v) for k, v in kv])
        try:
            for li, layer in enumerate(layers):
                handles.append(layer.self_attn.register_forward_hook(make_hook(li), with_kwargs=True))
            prev = None
            for a in range(s0, S, c["kvzip_chunk"]):
                b = min(a + c["kvzip_chunk"], S)
                chunk = ids[a:b]
                kp = self.kvz_zh if (c["kvzip_lang"] == "auto" and self._zh) else self.kvz
                if prev is None:
                    q_ids = kp["first"]
                    head = torch.tensor(q_ids, device=dev)
                else:
                    head = torch.cat([torch.tensor(kp["next"], device=dev), prev[-8:]])
                inp = torch.cat([head, torch.tensor(kp["post"], device=dev), chunk])[None]
                cur["a"], cur["b"] = a, b
                self.model.model(input_ids=inp, past_key_values=cache, use_cache=True)
                cache.crop(S)
                prev = chunk
        finally:
            for h in handles:
                h.remove()
            del cache
        return scores

    @torch.no_grad()
    def _tm_scores(self, kv, info):
        """[36, 8, S] replay scores, same computation as the teammate's plus3 importance():
        per chunk of tm_chunk tokens, teacher-force inst + 8-token cue + assistant header + chunk
        against a fresh cache of the full context; score = max over the GQA group and the replay
        queries of softmax-attention (over [first 4 keys | chunk keys | replay keys], causal) x
        ||W_O^g v|| / ||h_query||.  Also accumulates the pre-RoPE query energy for the qw codec."""
        from transformers import DynamicCache
        S = int(kv[0][0].shape[2])
        dev = kv[0][0].device
        ids = info["input_ids"].reshape(1, -1).to(dev)
        scores = torch.zeros(N_LAYERS, N_KV, S, device=dev)
        layers = self.model.model.layers
        grams = []
        for layer in layers:
            w = layer.self_attn.o_proj.weight.reshape(-1, N_Q, HD).transpose(0, 1).float()
            grams.append((w.transpose(1, 2) @ w).reshape(N_KV, GRP, HD, HD))
            del w
        qw = [0.0] * N_LAYERS
        qn = [0] * N_LAYERS
        self._qw = (qw, qn)
        inst = torch.tensor(self.kvz_tm["inst"], device=dev)[None]
        suffix = torch.tensor(self.kvz_tm["suffix"], device=dev)[None]
        cur = {}

        def make_hook(li):
            def hook(mod, args, kw, output):
                h = kw["hidden_states"]
                T = h.shape[1]
                q = mod.q_norm(mod.q_proj(h).view(1, T, N_Q, HD)).transpose(1, 2)
                qw[li] = qw[li] + q[0].float().pow(2).sum(1)
                qn[li] += T
                co, si = kw["position_embeddings"]
                q = (q * co[:, None] + _rot_half(q) * si[:, None])[0].reshape(N_KV, GRP, T, HD)
                start, stop, cache = cur["start"], cur["stop"], cur["cache"]
                keys = cache.layers[li].keys[0]
                skip = min(4, start)
                local = torch.cat((keys[:, :skip], keys[:, start:stop], keys[:, S:]), 1)
                end = skip + stop - start
                value = kv[li][1][0, :, start:stop].float()[:, None]                  # [8, 1, m, 128]
                infl = ((value @ grams[li]) * value).sum(-1).clamp_min(0).sqrt()       # [8, 4, m]
                rn = h[0].float().norm(dim=-1).clamp_min(1e-6)                        # [T]
                peak = torch.zeros(N_KV, stop - start, device=dev)
                posn = torch.arange(T, device=dev)
                for i in range(0, T, 128):
                    qq = q[:, :, i:i + 128]
                    lg = (qq.flatten(1, 2) @ local.transpose(1, 2)).reshape(N_KV, GRP, qq.shape[2], -1).float() / HD ** .5
                    lg[..., end:].masked_fill_(posn[None, :] > posn[i:i + 128, None], -float("inf"))
                    prob = lg.softmax(-1)[..., skip:end]
                    wt = prob * infl[:, :, None] / rn[i:i + qq.shape[2]][None, None, :, None]
                    peak = torch.maximum(peak, wt.amax((1, 2)))
                scores[li, :, start:stop] = peak
            return hook

        C = self.cfg["tm_chunk"]
        for start in range(0, S, C):
            stop = min(S, start + C)
            replay = torch.cat((inst, ids[:, max(0, start - 8):start], suffix, ids[:, start:stop]), 1)
            cache = DynamicCache(ddp_cache_data=[(k, v) for k, v in kv])
            cur.update(start=start, stop=stop, cache=cache)
            handles = []
            try:
                for li, layer in enumerate(layers):
                    handles.append(layer.self_attn.register_forward_hook(make_hook(li), with_kwargs=True))
                self.model.model(input_ids=replay, past_key_values=cache, use_cache=True)
            finally:
                for hd in handles:
                    hd.remove()
                cur.clear()
                del cache
        del grams
        return scores

    def _tm_choose(self, s, budget):
        """teammate choose(): first 4 / last 8 forced, one global top-k over [36, 8, S]."""
        n = s.shape[-1]
        s = s.clone()
        s[:, :, :4] = float("inf")
        s[:, :, -8:] = float("inf")
        k = min(s.numel(), max(s.shape[0] * 8 * min(n, 12), round(s.numel() * budget)))
        mask = torch.zeros(s.numel(), dtype=torch.bool, device=s.device)
        mask[s.flatten().topk(k, sorted=False).indices] = True
        return mask.view_as(s)

    @torch.no_grad()
    def _scores_global(self, k, li):
        """Question-agnostic: attention that the sampled prompt queries pay to each
        key, averaged over the sampled queries that can see it. -> [8, S]."""
        gq, qp = self._gq[li]                                # [32, n, 128], [n]
        S, n = k.shape[2], qp.numel()
        qf = gq.float().reshape(N_KV, GRP * n, HD)
        logits = torch.bmm(qf, k[0].float().transpose(1, 2)) / math.sqrt(HD)   # [8, 4n, S]
        kpos = torch.arange(S, device=k.device)
        qpos = qp.repeat(GRP)
        logits.masked_fill_(kpos[None, None, :] > qpos[None, :, None], float("-inf"))
        attn = torch.softmax(logits, dim=-1).sum(1)          # [8, S]
        seen = (qp[None, :] >= kpos[:, None]).sum(1).clamp_min(1) * GRP   # [S]
        return attn / seen

    def _is_zh(self, info):
        ids = info.get("input_ids") if isinstance(info, dict) else None
        if ids is None or self.cjk is None:
            return False
        ids = ids.reshape(-1).to(self.cjk.device).clamp(0, self.cjk.numel() - 1)
        return bool(self.cjk[ids].float().mean() > self.cfg["zh_frac"])

    def _rep_mask(self, ids, S):
        """bool [S]: the first rep_n tokens of every line whose first two tokens form a
        pattern that starts >= rep_min lines (few-shot format markers: "类别：", "Type:",
        "Passage 3:" ...). Patterns are added most frequent first while coverage <= rep_cap."""
        c = self.cfg
        x = ids.reshape(-1)[:S].long()
        out = torch.zeros(S, dtype=torch.bool, device=x.device)
        if self.ends_nl is None or S < 4:
            return out
        starts = (self.ends_nl[x.clamp(0, self.ends_nl.numel() - 1)][:-2].nonzero()[:, 0] + 1)
        if starts.numel() == 0:
            return out
        key = x[starts] * 1000003 + x[starts + 1]
        uk, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        n = c["rep_n"]
        # next line start after each start (to stop at the end of short lines)
        nxt = torch.cat([starts[1:], torch.tensor([S], device=x.device)])
        span = torch.minimum(nxt - starts, torch.full_like(starts, n))
        budget = int(c["rep_cap"] * S)
        used = 0
        for u in torch.argsort(cnt, descending=True).tolist():
            if int(cnt[u]) < c["rep_min"]:
                break
            sel = (inv == u).nonzero()[:, 0]
            cost = int(span[sel].sum())
            if used + cost > budget:
                continue
            for st, sp in zip(starts[sel].tolist(), span[sel].tolist()):
                out[st:st + sp] = True
            used += cost
        return out

    def _n_chunks(self, S):
        return (S + self.cfg["chunk"] - 1) // self.cfg["chunk"]

    def _expand(self, sel_c, S):
        """chunk selection [H, nC] -> token selection [8, S]."""
        return sel_c.repeat_interleave(self.cfg["chunk"], dim=1)[:, :S].expand(N_KV, S)

    def _layer_budgets(self, S):
        """Average kept tokens per head for each layer -> list of 36 ints."""
        c = self.cfg
        avg = min(max(c["min_keep"], int(round(c["budget"] * S))), S)
        if c["layer_budget"] != "ckv":
            return [avg] * N_LAYERS
        # CompressKV error_aware_layer_budget_allocation, on per-head token counts
        imp = self.layer_score
        lo, hi = min(c["ckv_min_layer"], avg), min(3 * avg, S)
        total = avg * N_LAYERS
        b = torch.clamp(lo + torch.round(imp * (total - lo * N_LAYERS)), lo, hi)
        diff = int(total - b.sum())
        order_up, order_dn = torch.argsort(-imp).tolist(), torch.argsort(imp).tolist()
        while diff != 0:
            moved = False
            for i in (order_up if diff > 0 else order_dn):
                if diff > 0 and b[i] < hi:
                    b[i] += 1; diff -= 1; moved = True
                elif diff < 0 and b[i] > lo:
                    b[i] -= 1; diff += 1; moved = True
                if diff == 0:
                    break
            if not moved:
                break
        return [int(x) for x in b]

    @torch.no_grad()
    def _chunk_scores(self, sc, S):
        """[8, S] token scores -> [H, nC] chunk scores (mean over heads if shared)."""
        C = self.cfg["chunk"]
        nC = self._n_chunks(S)
        if self.cfg["share_heads"]:
            sc = sc.mean(0, keepdim=True)
        if nC * C != S:
            sc = F.pad(sc, (0, nC * C - S), value=float("-inf"))
        return sc.reshape(sc.shape[0], nC, C).amax(-1)

    def _select(self, sc, S, per_head_tok=None):
        """sc [8,S] -> bool [H, nC] chunk selection (nC = S when chunk == 1);
        H = 1 when share_heads (the row applies to all 8 KV heads)."""
        c = self.cfg
        C = c["chunk"]
        nC = self._n_chunks(S)
        H = 1 if c["share_heads"] else N_KV
        sc = self._chunk_scores(sc, S)                        # [H, nC]
        if per_head_tok is None:
            per_head_tok = min(max(c["min_keep"], int(round(c["budget"] * S))), S)
        per_head = min(nC, -(-per_head_tok // C))
        total = per_head * H
        forced = torch.zeros(nC * C, dtype=torch.bool, device=sc.device)
        forced[: min(c["sink"], S)] = True
        forced[max(0, S - c["tail"]):S] = True
        forced = forced.view(nC, C).any(-1)
        # every head must get all forced chunks, or a head can end up empty
        per_head = max(per_head, int(forced.sum()))
        total = per_head * H
        sc[:, forced] = float("inf")
        floor = int(c["ada_floor"] * per_head) if H > 1 else 0
        if floor > 0:
            top = sc.topk(min(floor, nC), dim=-1).indices
            sc.scatter_(1, top, float("inf"))
        sel = torch.zeros(H * nC, dtype=torch.bool, device=sc.device)
        sel[sc.reshape(-1).topk(min(total, H * nC)).indices] = True
        return sel.view(H, nC)

    # -------------------------------------------------------------- quant
    @staticmethod
    def _quant(x, bits, seg, nseg):
        """Asymmetric quantization. seg: None -> per row of x (per token);
        else LongTensor [n] of segment ids -> per (segment, channel).
        Returns (codes uint8, mn fp16, scale fp16)."""
        qmax = (1 << bits) - 1
        if seg is None:
            mn = x.amin(-1, keepdim=True)
            mx = x.amax(-1, keepdim=True)
        else:
            idx = seg[:, None].expand_as(x)
            mn = torch.full((nseg, x.shape[1]), float("inf"), device=x.device).scatter_reduce(0, idx, x, "amin")
            mx = torch.full((nseg, x.shape[1]), float("-inf"), device=x.device).scatter_reduce(0, idx, x, "amax")
            mn = torch.where(torch.isfinite(mn), mn, torch.zeros_like(mn))
            mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        mn16 = mn.to(torch.float16)
        sc16 = ((mx - mn16.float()) / qmax).clamp_min(1e-6).to(torch.float16)
        mn_e, sc_e = (mn16.float(), sc16.float()) if seg is None else (mn16.float()[seg], sc16.float()[seg])
        codes = torch.round((x - mn_e) / sc_e).clamp_(0, qmax).to(torch.uint8)
        return codes, mn16, sc16

    @staticmethod
    def _dequant(codes, mn, sc, seg):
        if seg is None:
            return codes.float() * sc.float() + mn.float()
        return codes.float() * sc.float()[seg] + mn.float()[seg]

    # -------------------------------------------------------------- API
    @torch.no_grad()
    def compress(self, kv, queries, info):
        base = self.cfg
        mode = 1 if (base["noq_cfg"] is not None and not self._has_question(info)) else 0
        if int(kv[0][0].shape[2]) < base["raw_below"]:
            mode = 2
        self.cfg = self._branch_cfg(mode)
        try:
            return self._compress(kv, queries, info, mode)
        finally:
            self.cfg = base
            self._gq = {}
            self._kvz_sc = None
            self._vq = None
            self._qw = None

    def _branch_cfg(self, mode):
        if mode == 2:       # tiny prompt: everything kept, raw bf16
            return {**self.cfg, "keep_all": True, "codec": "minmax", "k_codec": "minmax",
                    "v_codec": "minmax", "k_bits": 16, "v_bits": 16, "vfit": False}
        return {**self.cfg, **self.cfg["noq_cfg"]} if mode == 1 else self.cfg

    def _compress(self, kv, queries, info, mode):
        c = self.cfg
        S = int(kv[0][0].shape[2])
        dev = kv[0][0].device
        parts = [as_bytes(torch.tensor([S, mode], dtype=torch.int32, device=dev))]
        nC = self._n_chunks(S)
        nCp = (nC + 7) // 8 * 8
        H = 1 if c["share_heads"] else N_KV
        budgets = self._layer_budgets(S)
        keep_all = c["keep_all"] or (c["evict_needs_question"] and not self._has_question(info))
        self._kvz_sc = None
        self._vq = None
        self._qw = None
        self._zh = self._is_zh(info)
        if self._zh and c["budget_zh"] is not None:
            c = self.cfg = {**c, "budget": c["budget_zh"]}
            budgets = self._layer_budgets(S)
        if c["scorer"] == "kvzip" and not keep_all:
            self._kvz_sc = self._kvzip_scores(kv, info)
            if c["rep_protect"]:
                rm = self._rep_mask(info["input_ids"].to(dev), S)
                for sc_l in self._kvz_sc:
                    sc_l[:, rm] = float("inf")
        tm_mask = None
        if c["scorer"] == "tm" and not keep_all:
            assert c["chunk"] == 1 and not c["share_heads"]
            tm_mask = self._tm_choose(self._tm_scores(kv, info), c["budget"])
        soft = c["soft"] and not keep_all and c["chunk"] == 1 and not c["share_heads"] \
            and c["k_codec"] == "qw" and c["v_codec"] == "ecsq" and tm_mask is None
        if c["global_budget"] and not keep_all and tm_mask is None:
            budgets = self._global_budgets(kv, queries, S, H)
            if soft:
                budgets_all = self._global_budgets(kv, queries, S, H, c["budget"] + c["soft_lo"])
        elif soft:
            avg = min(max(c["min_keep"], int(round((c["budget"] + c["soft_lo"]) * S))), S)
            budgets_all = [avg] * N_LAYERS
        for li in range(N_LAYERS):
            k, v = kv[li]
            if keep_all:
                sel_c = torch.ones(H, nC, dtype=torch.bool, device=dev)
            elif tm_mask is not None:
                sel_c = tm_mask[li]
            elif soft:
                sel_c = self._select(self._scores(queries[li], k, li), S, budgets_all[li])
                hi_c = self._select(self._scores(queries[li], k, li), S, budgets[li]) & sel_c
            else:
                sel_c = self._select(self._scores(queries[li], k, li), S, budgets[li])  # [H, nC]
            bm = torch.zeros(H, nCp, dtype=torch.uint8, device=dev)
            bm[:, :nC] = sel_c
            parts.append(pack_bits(bm, 1))
            sel = self._expand(sel_c, S)                            # [8, S]
            hidx, pos = sel.nonzero(as_tuple=True)  # head-major, ascending pos
            kk = k[0][hidx, pos].float()            # [n,128] post-RoPE
            vv = v[0][hidx, pos].float()
            if (c["edge_raw"][0] or c["edge_raw"][1]) and not c["keep_all"]:
                rawm = (pos < c["edge_raw"][0]) | (pos >= S - c["edge_raw"][1])
                parts.append(as_bytes(k[0][hidx[rawm], pos[rawm]].to(torch.bfloat16)))
                parts.append(as_bytes(v[0][hidx[rawm], pos[rawm]].to(torch.bfloat16)))
                hidx, pos, kk, vv = hidx[~rawm], pos[~rawm], kk[~rawm], vv[~rawm]
                if hidx.numel() == 0:
                    continue
            if c["vfit"] and self._vq is not None and self._vq[li]:
                vv = self._vfit(k[0], v[0], sel, hidx, vv, li)
            cos, sin = self._cos_sin(pos)
            kk = kk * cos - _rot_half(kk) * sin     # undo RoPE
            if soft:
                tier = hi_c[hidx, pos]                                   # True = hi tier
                n = tier.numel()
                tb = torch.zeros((n + 7) // 8 * 8, dtype=torch.uint8, device=dev)
                tb[:n] = tier
                parts.append(pack_bits(tb, 1))
                w = self._kweights(li, queries, S)
                for t, km, vm, u8 in ((tier, 1.0, 1.0, False),
                                      (~tier, c["lo_k_mult"], c["lo_v_mult"], c["lo_rms_u8"])):
                    if int(t.sum()) > 0:
                        self._put_kv(kk[t], vv[t], hidx[t], w, km, vm, u8, parts)
                continue
            if c["codec"] == "kvtc":
                raw = pos < c["kvtc_raw"]
                parts.append(as_bytes(kk[raw].to(torch.bfloat16)))
                parts.append(as_bytes(vv[raw].to(torch.bfloat16)))
                self._kvtc_encode(kk[~raw], "k", li, hidx[~raw], parts)
                self._kvtc_encode(vv[~raw], "v", li, hidx[~raw], parts)
                continue
            if self.pca is not None and c["pca"] and c["k_codec"] == "qw" and c["v_codec"] == "ecsq":
                self._pca_put(kk, vv, hidx, li, self._kweights(li, queries, S), parts)
                continue
            if c["k_codec"] == "qw":
                w = self._kweights(li, queries, S)                          # [8, 128]
                mu = _hmean(kk, hidx)
                ry = _hmean(((kk - mu[hidx]) * w.sqrt()[hidx]).pow(2), hidx).mean(1).sqrt()
                self._ecsq_put(kk, hidx, mu, c["k_step"] * ry[:, None] / w.sqrt(), c["k_A"], parts)
            elif c["k_bits"] >= 16:
                parts.append(as_bytes(kk.to(torch.bfloat16)))
            else:
                codes, mn, scl = self._quant(kk, c["k_bits"], hidx, N_KV)
                self._put_codes(codes, c["k_bits"], hidx, parts)
                parts += [as_bytes(mn), as_bytes(scl)]
            if c["v_codec"] == "ecsq":
                r = vv.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6).to(torch.float16)
                y = vv / r.float()
                mu = _hmean(y, hidx)
                sd = _hmean((y - mu[hidx]).pow(2), hidx).sqrt()
                parts.append(as_bytes(r))
                self._ecsq_put(y, hidx, mu, c["v_step"] * sd, c["v_A"], parts)
            elif c["v_bits"] >= 16:
                parts.append(as_bytes(vv.to(torch.bfloat16)))
            else:
                codes, mn, scl = self._quant(vv, c["v_bits"], None, 0)
                self._put_codes(codes, c["v_bits"], hidx, parts)
                parts += [as_bytes(mn), as_bytes(scl)]
        self._gq = {}
        self._kvz_sc = None
        return torch.cat(parts).cpu()

    @staticmethod
    def _rot(x, hidx, U, inverse=False):
        """Per-head x @ U[h] (or x @ U[h]^T); rows of x are head-major (hidx sorted)."""
        cnt = torch.bincount(hidx, minlength=N_KV).tolist()
        out = []
        for h, part in enumerate(torch.split(x, cnt)):
            if part.shape[0]:
                out.append(part @ (U[h].T if inverse else U[h]))
        return torch.cat(out) if out else x.clone()

    def _pca_put(self, kk, vv, hidx, li, w, parts):
        """K: x = k * sqrt(w) (query-energy weighted, pre-RoPE), y = x @ UK; V: y = (v / rms) @ UV.
        Uniform step per head (x rms of the centered rotated rows), ECSQ + rANS."""
        c = self.cfg
        UK, UV = self.pca
        sw = w.sqrt().to(torch.float16)
        parts.append(as_bytes(sw))
        x = kk * sw.float()[hidx]
        y = self._rot(x, hidx, UK[li])
        mu = _hmean(y, hidx)
        ry = _hmean((y - mu[hidx]).pow(2), hidx).mean(1).sqrt()
        self._ecsq_put(y, hidx, mu, (c["pca_k_step"] * ry)[:, None].expand(N_KV, HD), c["k_A"], parts)
        r = vv.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6).to(torch.float16)
        parts.append(as_bytes(r))
        z = self._rot(vv / r.float(), hidx, UV[li])
        mu = _hmean(z, hidx)
        rz = _hmean((z - mu[hidx]).pow(2), hidx).mean(1).sqrt()
        self._ecsq_put(z, hidx, mu, (c["pca_v_step"] * rz)[:, None].expand(N_KV, HD), c["v_A"], parts)

    def _pca_get(self, rd, hidx, li):
        c = self.cfg
        UK, UV = self.pca
        n = hidx.numel()
        sw = rd.take_as(N_KV * HD, torch.float16).view(N_KV, HD).float()
        y = self._ecsq_get(rd, hidx, c["k_A"])
        kk = self._rot(y, hidx, UK[li], inverse=True) / sw.clamp_min(1e-12)[hidx]
        r = rd.take_as(n, torch.float16).view(n, 1).float()
        z = self._ecsq_get(rd, hidx, c["v_A"])
        vv = self._rot(z, hidx, UV[li], inverse=True) * r
        return kk, vv

    def _put_kv(self, kk, vv, hidx, w, kmul, vmul, rms_u8, parts):
        """qw K + ECSQ V for one tier (steps scaled by kmul / vmul)."""
        c = self.cfg
        mu = _hmean(kk, hidx)
        ry = _hmean(((kk - mu[hidx]) * w.sqrt()[hidx]).pow(2), hidx).mean(1).sqrt()
        self._ecsq_put(kk, hidx, mu, kmul * c["k_step"] * ry[:, None] / w.sqrt(), c["k_A"], parts)
        r = vv.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        if rms_u8:
            code = torch.round((torch.log2(r) + 16) * 8).clamp(0, 255).to(torch.uint8)
            parts.append(code.reshape(-1))
            r = torch.exp2(code.float() / 8 - 16)
        else:
            r = r.to(torch.float16)
            parts.append(as_bytes(r))
            r = r.float()
        y = vv / r
        mu = _hmean(y, hidx)
        sd = _hmean((y - mu[hidx]).pow(2), hidx).sqrt()
        self._ecsq_put(y, hidx, mu, vmul * c["v_step"] * sd, c["v_A"], parts)

    def _get_kv(self, rd, hidx, rms_u8):
        c = self.cfg
        n = hidx.numel()
        kk = self._ecsq_get(rd, hidx, c["k_A"])
        if rms_u8:
            r = torch.exp2(rd.take(n).float() / 8 - 16).view(n, 1)
        else:
            r = rd.take_as(n, torch.float16).view(n, 1).float()
        vv = self._ecsq_get(rd, hidx, c["v_A"]) * r
        return kk, vv

    def _vfit(self, K, V, sel, hidx, vv, li):
        """Ridge least squares per KV head: V_hat = argmin ||P_kept V_hat - O||^2
        + lam ||V_hat - V_kept||^2, with O = softmax(Q K^T) V over all S context keys and
        P_kept the softmax over the kept keys, Q = sampled KVzip repeat queries (they sit
        after the whole context, like the question tokens at decode)."""
        Q = torch.cat(self._vq[li], 2)                                  # [8, 4, M, 128]
        self._vq[li] = []
        out = vv.clone()
        for h in range(N_KV):
            keep = sel[h].nonzero()[:, 0]
            n = keep.numel()
            if n == 0 or n == K.shape[1]:
                continue
            q = Q[h].reshape(-1, HD).float()
            lg = (q @ K[h].float().T) / math.sqrt(HD)                   # [4M, S]
            O = torch.softmax(lg, -1) @ V[h].float()                    # [4M, 128]
            P = torch.softmax(lg[:, keep], -1)                          # [4M, n]
            del lg
            A = P.T @ P
            lam = self.cfg["vfit_lam"] * A.diagonal().mean().clamp_min(1e-12)
            rows = hidx == h
            v0 = vv[rows]
            A.diagonal().add_(lam)
            B = P.T @ O + lam * v0
            L, info = torch.linalg.cholesky_ex(A)
            if int(info) == 0:
                out[rows] = torch.cholesky_solve(B, L)
        return out

    def _kweights(self, li, queries, S):
        """Per (KV head, pre-RoPE channel) query energy E[q_c^2], RoPE pairs averaged,
        from the KVzip repeat queries (or, without them, the last prompt queries)."""
        if self._qw is not None and self._qw[1][li] > 0:
            e = self._qw[0][li] / self._qw[1][li]                       # [32, 128]
        else:
            q = queries[li][0].float()                                  # [32, W, 128] post-RoPE
            W = q.shape[1]
            cos, sin = self._cos_sin(torch.arange(S - W, S, device=q.device))
            q = q * cos - _rot_half(q) * sin
            e = q.pow(2).mean(1)
        w = e.view(N_KV, GRP, HD).mean(1)
        w = (w + w.roll(HD // 2, -1)) / 2
        return w.clamp_min(float(w.mean()) * 1e-6)

    def _ecsq_put(self, y, hidx, mu, step, A, parts):
        """Uniform scalar quantizer per (head, channel) + rANS; context = one of 16
        half-octave classes of the code RMS of that (head, channel)."""
        mu16 = mu.to(torch.float16)
        if self is None or self.cfg.get("ecsq_noclip", True):
            # widen the step of any (head, channel) whose range would not fit the alphabet
            dev = (y - mu16.float()[hidx]).abs()
            amax = torch.zeros(N_KV, HD, device=y.device, dtype=y.dtype).scatter_reduce_(
                0, hidx[:, None].expand_as(dev), dev, "amax")
            step = torch.maximum(step, amax / (A // 2 - 1) * 1.01)
        st16 = step.clamp_min(1e-6).clamp_max(60000.0).to(torch.float16)
        q = torch.round((y - mu16.float()[hidx]) / st16.float()[hidx]).clamp_(-(A // 2), A // 2 - 1)
        rms = _hmean(q.pow(2), hidx).sqrt()
        cls = (2 * torch.log2(rms.clamp_min(2 ** -4)) + 8).round().clamp(0, 15).to(torch.uint8)
        parts += [as_bytes(mu16), as_bytes(st16), pack_bits(cls, 4)]
        ctx = cls.to(torch.int32)[hidx].reshape(-1)
        ans_encode((q + A // 2).to(torch.uint8).reshape(-1), ctx, 16, A, parts)

    def _ecsq_get(self, rd, hidx, A):
        n = hidx.numel()
        mu = rd.take_as(N_KV * HD, torch.float16).view(N_KV, HD).float()
        st = rd.take_as(N_KV * HD, torch.float16).view(N_KV, HD).float()
        cls = unpack_bits(rd.take(N_KV * HD // 2), 4, N_KV * HD).view(N_KV, HD)
        ctx = cls.to(torch.int32)[hidx].reshape(-1)
        codes = ans_decode(rd, ctx, 16, A, n * HD).view(n, HD)
        return (codes.float() - A // 2) * st[hidx] + mu[hidx]

    # -------------------------------------------------------------- code streams
    def _ans_ctx(self, hidx):
        """Context id per code: per head, or per (head, channel)."""
        if self.cfg["ans_ctx"] == "channel":
            ch = torch.arange(HD, device=hidx.device, dtype=torch.int32)
            return (hidx.to(torch.int32)[:, None] * HD + ch).reshape(-1), N_KV * HD
        return hidx.to(torch.int32)[:, None].expand(-1, HD).reshape(-1), N_KV

    def _use_ans(self, b):
        return self.cfg["entropy"] and b <= 4

    def _put_codes(self, codes, b, hidx, parts):
        if self._use_ans(b):
            ctx, nctx = self._ans_ctx(hidx)
            ans_encode(codes.reshape(-1), ctx, nctx, 1 << b, parts)
        else:
            parts.append(pack_bits(codes, b))

    def _get_codes(self, rd, b, hidx):
        n = hidx.numel()
        if self._use_ans(b):
            ctx, nctx = self._ans_ctx(hidx)
            return ans_decode(rd, ctx, nctx, 1 << b, n * HD).view(n, HD)
        return unpack_bits(rd.take(n * HD * b // 8), b, n * HD).view(n, HD)

    def _global_budgets(self, kv, queries, S, H, budget=None):
        """KVzip pair-level allocation: one threshold over the scores of all layers
        and heads keeps budget * 36 * H * S chunks; returns per-layer tokens per head
        (the Ada-KV top-k inside each layer then reproduces the threshold)."""
        sc = [self._chunk_scores(self._scores(queries[li], kv[li][0], li), S) for li in range(N_LAYERS)]
        allsc = torch.stack(sc)                                   # [36, H, nC]
        nC = allsc.shape[-1]
        b = self.cfg["budget"] if budget is None else budget
        keep = max(1, min(allsc.numel(), int(round(b * allsc.numel()))))
        thr = allsc.reshape(-1).float().topk(keep).values[-1]
        per_layer = (allsc >= thr).sum((1, 2)).float() / H       # chunks per head
        return [max(int(x) * self.cfg["chunk"], self.cfg["chunk"]) for x in per_layer.tolist()]

    def _has_question(self, info):
        """True if the prompt ends with the assistant generation prompt, i.e. the
        question is part of what was prefilled (query-aware eviction is safe)."""
        suf = self.gen_suffix
        ids = info.get("input_ids") if isinstance(info, dict) else None
        if not suf or ids is None or ids.shape[-1] < len(suf):
            return True
        tail = ids.reshape(-1)[-len(suf):].tolist()
        return tail == list(suf)

    @torch.no_grad()
    def decompress(self, compressed):
        buf = compressed.cuda()
        rd = _Reader(buf)
        S, mode = (int(x) for x in rd.take_as(2, torch.int32))
        base = self.cfg
        self.cfg = self._branch_cfg(mode)
        try:
            return self._decompress(rd, buf, S)
        finally:
            self.cfg = base

    @torch.no_grad()
    def _decompress(self, rd, buf, S):
        c = self.cfg
        nC = self._n_chunks(S)
        nCp = (nC + 7) // 8 * 8
        H = 1 if c["share_heads"] else N_KV
        out = []
        for li in range(N_LAYERS):
            sel_c = unpack_bits(rd.take(H * nCp // 8), 1, H * nCp).view(H, nCp)[:, :nC].bool()
            sel = self._expand(sel_c, S)
            hidx, pos = sel.nonzero(as_tuple=True)
            n = hidx.numel()
            eraw = None
            if (c["edge_raw"][0] or c["edge_raw"][1]) and not c["keep_all"]:
                rawm = (pos < c["edge_raw"][0]) | (pos >= S - c["edge_raw"][1])
                nr = int(rawm.sum())
                kraw = rd.take_as(nr * HD, torch.bfloat16).view(nr, HD)
                vraw = rd.take_as(nr * HD, torch.bfloat16).view(nr, HD)
                eraw = (rawm, kraw, vraw, hidx, pos)
                hidx, pos = hidx[~rawm], pos[~rawm]
                n = hidx.numel()
            skip = eraw is not None and n == 0
            soft = c["soft"] and c["chunk"] == 1 and not c["share_heads"] and not c["keep_all"] \
                and c["k_codec"] == "qw" and c["v_codec"] == "ecsq"
            pca = self.pca is not None and c["pca"] and not soft and c["codec"] != "kvtc" \
                and c["k_codec"] == "qw" and c["v_codec"] == "ecsq"
            if skip:
                kk = torch.zeros(0, HD, device=buf.device)
                vv = torch.zeros(0, HD, device=buf.device)
            elif pca:
                kk, vv = self._pca_get(rd, hidx, li)
            elif soft:
                n8 = (n + 7) // 8 * 8
                tier = unpack_bits(rd.take(n8 // 8), 1, n8)[:n].bool()
                kk = torch.empty(n, HD, device=buf.device)
                vv = torch.empty(n, HD, device=buf.device)
                for t, u8 in ((tier, False), (~tier, c["lo_rms_u8"])):
                    if int(t.sum()) > 0:
                        kk[t], vv[t] = self._get_kv(rd, hidx[t], u8)
            elif c["codec"] == "kvtc":
                raw = pos < c["kvtc_raw"]
                nr = int(raw.sum())
                kk = torch.empty(n, HD, device=buf.device)
                vv = torch.empty(n, HD, device=buf.device)
                kk[raw] = rd.take_as(nr * HD, torch.bfloat16).view(nr, HD).float()
                vv[raw] = rd.take_as(nr * HD, torch.bfloat16).view(nr, HD).float()
                kk[~raw] = self._kvtc_decode(rd, "k", li, hidx[~raw])
                vv[~raw] = self._kvtc_decode(rd, "v", li, hidx[~raw])
            elif c["k_codec"] == "qw":
                kk = self._ecsq_get(rd, hidx, c["k_A"])
            elif c["k_bits"] >= 16:
                kk = rd.take_as(n * HD, torch.bfloat16).view(n, HD).float()
            else:
                codes = self._get_codes(rd, c["k_bits"], hidx)
                mn = rd.take_as(N_KV * HD, torch.float16).view(N_KV, HD)
                scl = rd.take_as(N_KV * HD, torch.float16).view(N_KV, HD)
                kk = self._dequant(codes, mn, scl, hidx)
            if c["codec"] == "kvtc" or soft or pca or skip:
                pass
            elif c["v_codec"] == "ecsq":
                r = rd.take_as(n, torch.float16).view(n, 1).float()
                vv = self._ecsq_get(rd, hidx, c["v_A"]) * r
            elif c["v_bits"] >= 16:
                vv = rd.take_as(n * HD, torch.bfloat16).view(n, HD).float()
            else:
                codes = self._get_codes(rd, c["v_bits"], hidx)
                mn = rd.take_as(n, torch.float16).view(n, 1)
                scl = rd.take_as(n, torch.float16).view(n, 1)
                vv = self._dequant(codes, mn, scl, None)
            cos, sin = self._cos_sin(pos)
            kk = kk * cos + _rot_half(kk) * sin     # re-apply RoPE
            if eraw is not None:
                rawm, kraw, vraw, hidx, pos = eraw
                n = rawm.numel()
                K2 = torch.empty(n, HD, device=buf.device)
                V2 = torch.empty(n, HD, device=buf.device)
                K2[rawm], V2[rawm] = kraw.float(), vraw.float()
                K2[~rawm], V2[~rawm] = kk, vv
                kk, vv = K2, V2
            if c["pad_full"]:
                # full length: kept rows at their original positions, the rest masked
                L, slot = S, pos
                if c["pad_garbage"]:
                    g = torch.Generator(device=buf.device).manual_seed(li)
                    K = (torch.randn(N_KV, L, HD, generator=g, device=buf.device) * 8).to(torch.bfloat16)
                    V = (torch.randn(N_KV, L, HD, generator=g, device=buf.device) * 8).to(torch.bfloat16)
                else:
                    K = torch.zeros(N_KV, L, HD, dtype=torch.bfloat16, device=buf.device)
                    V = torch.zeros_like(K)
            else:
                counts = sel.sum(-1)
                L = max(int(counts.max()), 1)
                start = torch.cumsum(counts, 0) - counts
                slot = torch.arange(n, device=buf.device) - start[hidx]
                K = torch.zeros(N_KV, L, HD, dtype=torch.bfloat16, device=buf.device)
                V = torch.zeros_like(K)
            M = torch.zeros(N_KV, L, dtype=torch.bool, device=buf.device)
            K[hidx, slot] = kk.to(torch.bfloat16)
            V[hidx, slot] = vv.to(torch.bfloat16)
            M[hidx, slot] = True
            out.append((K[None], V[None], M[None]))
        return out
