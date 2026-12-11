"""Local emulation of the KV-cache compression hackathon grader.

Usage: python harness.py --method compress.py --data data/dev.jsonl [--strict]
Each data line: {"id", "prompt" (user message), "answers": [..], "task"}
"""
import argparse, importlib.util, io, json, os, sys, time, gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3 import modeling_qwen3 as mq

MODEL = os.environ.get("QWEN_PATH", "models/Qwen3-8B")


def load_method(path):
    spec = importlib.util.spec_from_file_location("compress_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compress_mod"] = mod
    spec.loader.exec_module(mod)
    return mod.KVCompressor


# ---------------- per-head mask attention for decode ----------------
_HEAD_MASKS = {}  # layer_idx -> bool [1, 8, L] or None


def masked_decode_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    # query [1,32,q,128]; key/value [1,8,T,128]; decode step: q==1, no causal needed
    groups = query.shape[1] // key.shape[1]
    k = key.repeat_interleave(groups, dim=1)
    v = value.repeat_interleave(groups, dim=1)
    hm = _HEAD_MASKS.get(module.layer_idx)
    T = k.shape[2]
    bias = None
    if hm is not None:
        L = hm.shape[-1]
        full = torch.ones(1, hm.shape[1], T, dtype=torch.bool, device=k.device)
        full[:, :, :L] = hm
        full = full.repeat_interleave(groups, dim=1)  # [1,32,T]
        bias = full[:, :, None, :]  # [1,32,1,T]
    if query.shape[2] > 1:
        raise RuntimeError("decode attention expects q_len 1")
    out = torch.nn.functional.scaled_dot_product_attention(query, k, v, attn_mask=bias, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


mq.ALL_ATTENTION_FUNCTIONS["kvmask"] = masked_decode_attention


class Runner:
    def __init__(self, method_path, device="cuda", max_new_tokens=64, strict=True):
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device,
                                                          attn_implementation="sdpa")
        self.model.eval()
        torch.manual_seed(0)
        Comp = load_method(method_path)
        self.comp_c = Comp(self.model, self.tok)   # "compress process"
        torch.manual_seed(0)
        self.comp_d = Comp(self.model, self.tok)   # "decompress process" (separate instance)
        self.qw = getattr(Comp, "query_window", 64)
        self.max_new = max_new_tokens
        self.strict = strict

    def build_ids(self, prompt):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        return self.tok(text, return_tensors="pt").input_ids.cuda()

    QMARK = {
        "hotpotqa": "\n\nAnswer the question based on the given passages.",
        "2wikimqa": "\n\nAnswer the question based on the given passages.",
        "musique": "\n\nAnswer the question based on the given passages.",
        "qasper": "\n\n Answer the question based on the above article",
        "multifieldqa_en": "\n\nNow, answer the following question",
        "narrativeqa": "\n\nNow, answer the question based on the story",
        "passage_retrieval_en": "\n\nThe following is an abstract.",
        "passage_count": "\n\nPlease enter the final count",
        "triviaqa": "\nQuestion:",
        "trec": "\nQuestion:",
        "multifieldqa_zh": "\n\n现在请基于上面的文章回答下面的问题",
        "dureader": "\n\n请基于上述文章回答下面的问题",
        "passage_retrieval_zh": "\n\n下面是一个摘要",
        "lsht": "新闻内容：",
    }

    def split_ctx(self, prompt, ctx_end):
        """ilsao 'original_delayed' split: prefill = everything up to the end of the LongBench context;
        a token straddling the boundary stays in the suffix."""
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        boundary = text.index(prompt) + ctx_end
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return next(i for i, (_, b) in enumerate(enc["offset_mapping"]) if b > boundary)

    def split_index(self, prompt, task):
        """QSPLIT: token index where the question part starts (prefill = context only)."""
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        j = prompt.rfind(self.QMARK[task])
        assert j > 0, task
        ci = text.index(prompt) + j
        enc = self.tok(text, return_offsets_mapping=True)
        return next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if a >= ci)

    @torch.no_grad()
    def prefill(self, ids):
        m = self.model
        n = ids.shape[1]
        W = n if self.qw <= 0 else min(self.qw, n)
        qs = [None] * len(m.model.layers)
        handles = []
        obs = getattr(self.comp_c, "observe_prefill", None)
        cache = DynamicCache()

        def mk(li):
            def hook(mod, args, kwargs, out):
                h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                cos, sin = kwargs["position_embeddings"]
                shp = (*h.shape[:-1], -1, mod.head_dim)
                q0 = mod.q_norm(mod.q_proj(h).view(shp)).transpose(1, 2)
                q = q0 * cos.unsqueeze(1) + mq.rotate_half(q0) * sin.unsqueeze(1)
                QM = os.environ.get("QMODE", "")
                qs[li] = (q0 if "preq" in QM else q)[:, :, -W:].clone()
                if obs is not None:
                    lay = cache.layers[li]
                    kk = lay.keys
                    if "prek" in QM:
                        kk = mod.k_norm(mod.k_proj(h).view(shp)).transpose(1, 2)
                    obs(li, h.clone(), q.clone(), kk.clone(), lay.values.clone())
            return hook

        for li, layer in enumerate(m.model.layers):
            handles.append(layer.self_attn.register_forward_hook(mk(li), with_kwargs=True))
        try:
            out = m(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
        kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(len(cache.layers))]
        return kv, qs, out.logits[:, -1]

    @torch.no_grad()
    def decode(self, layers_out, n_ctx, first_input, forced=None):
        """layers_out: list of (k,v[,mask]); n_ctx: number of original positions already consumed."""
        cache = DynamicCache()
        _HEAD_MASKS.clear()
        for li, item in enumerate(layers_out):
            k, v = item[0].to(torch.bfloat16), item[1].to(torch.bfloat16)
            cache.update(k.contiguous(), v.contiguous(), li)
            _HEAD_MASKS[li] = item[2].bool() if len(item) > 2 and item[2] is not None and not os.environ.get("IGNOREMASK") else None
        m = self.model
        old = m.config._attn_implementation
        m.config._attn_implementation = "kvmask"
        for l in m.model.layers:
            l.self_attn.config._attn_implementation = "kvmask"
        try:
            pos = n_ctx
            cur = first_input
            gen = []
            eos = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
            forced = list(forced) if forced is not None else []
            while len(gen) < self.max_new:
                out = m(input_ids=cur.view(1, 1), past_key_values=cache, use_cache=True,
                        position_ids=torch.tensor([[pos]], device="cuda"), attention_mask=None)
                pos += 1
                if forced:  # QSPLIT: question tokens fed after decompress, not generated
                    cur = forced.pop(0)
                    continue
                nxt = out.logits[0, -1].argmax()
                if nxt.item() in eos:
                    break
                gen.append(nxt.item())
                cur = nxt
        finally:
            m.config._attn_implementation = old
            for l in m.model.layers:
                l.self_attn.config._attn_implementation = old
        return self.tok.decode(gen, skip_special_tokens=True)

    @torch.no_grad()
    def decode_refeed(self, layers_out, ids):
        """emulate HF generate(input_ids=full prompt, past_key_values=short cache): re-feeds ids[L:] at positions L.."""
        cache = DynamicCache()
        for li, item in enumerate(layers_out):
            cache.update(item[0].to(torch.bfloat16).contiguous(), item[1].to(torch.bfloat16).contiguous(), li)
        L = layers_out[0][0].shape[2]
        tail = ids[:, L:]
        pos = torch.arange(L, L + tail.shape[1], device="cuda")
        out = self.model(input_ids=tail, past_key_values=cache, position_ids=pos[None], cache_position=pos, logits_to_keep=1)
        nxt = out.logits[0, -1].argmax()
        eos = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        gen = []
        p = L + tail.shape[1]
        for _ in range(self.max_new):
            if nxt.item() in eos:
                break
            gen.append(nxt.item())
            out = self.model(input_ids=nxt.view(1, 1), past_key_values=cache, position_ids=torch.tensor([[p]], device="cuda"),
                             cache_position=torch.tensor([p], device="cuda"))
            nxt = out.logits[0, -1].argmax(); p += 1
        return self.tok.decode(gen, skip_special_tokens=True)

    def run_one(self, ex, baseline=False):
        ids = self.build_ids(ex["prompt"])
        t0 = time.time()
        forced = None
        if os.environ.get("QSPLIT"):
            sp = self.split_ctx(ex["prompt"], ex["ctx_end"]) if "ctx_end" in ex else self.split_index(ex["prompt"], ex["task"])
            pre_ids, last, forced = ids[:, :sp], ids[0, sp], ids[0, sp + 1:]
        elif self.strict:
            pre_ids, last = ids[:, :-1], ids[0, -1]
        else:
            pre_ids, last = ids, None
        self.t_comp = 0.0
        kv, qs, logits = self.prefill(pre_ids)
        n = pre_ids.shape[1]
        orig_bytes = sum(k.numel() * 2 + v.numel() * 2 for k, v in kv)
        if baseline:
            payload, size = kv, orig_bytes
            dec_in = [(k, v) for k, v in kv]
        else:
            info = {"input_ids": pre_ids, "context_length": n, "query_window": self.qw}
            obj = self.comp_c.compress(kv, qs, info)
            buf = io.BytesIO()
            torch.save(obj, buf)
            size = buf.tell()
            del obj, kv, qs
            torch.cuda.synchronize()
            buf.seek(0)
            obj2 = torch.load(buf, map_location="cuda", weights_only=False)
            dec_in = self.comp_d.decompress(obj2)
            assert len(dec_in) == 36
            for item in dec_in:
                assert item[0].shape[:2] == (1, 8) and item[0].shape[-1] == 128
                assert 1 <= item[0].shape[2] <= n
        torch.cuda.synchronize()
        self.t_comp = time.time() - t0  # prefill + compress + save/load + decompress
        first = last if self.strict else logits.argmax(-1)[0]
        prefix = "" if self.strict else self.tok.decode([first.item()])
        n_ctx = dec_in[0][0].shape[2] if os.environ.get("DECPOS") == "cachelen" else n
        if os.environ.get("DECPOS") == "refeed" and dec_in[0][0].shape[2] < n:
            pred = self.decode_refeed(dec_in, ids)
        else:
            pred = self.decode(dec_in, n_ctx, first, forced)
        if not self.strict:
            pred = prefix + pred
        dt = time.time() - t0
        del dec_in
        gc.collect(); torch.cuda.empty_cache()
        return pred, orig_bytes, size, dt, n


def _f1zh(pred, ans):
    import collections, string
    pun = set(string.punctuation) | set("，。！？；：、“”‘’（）《》【】…—·　 \n\t")
    p = [c for c in pred.lower() if c not in pun]; a = [c for c in ans.lower() if c not in pun]
    com = sum((collections.Counter(p) & collections.Counter(a)).values())
    if com == 0: return 0.0
    pr, rc = com / len(p), com / len(a)
    return 2 * pr * rc / (pr + rc)


def score(pred, answers, metric="all"):
    if metric == "f1zh":  # LongBench qa_f1_zh style (char level)
        return max(_f1zh(pred, a) for a in answers)
    p = pred.lower()
    hits = [a.lower() in p for a in answers]
    return float(any(hits)) if metric == "part" else sum(hits) / len(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="compress.py")
    ap.add_argument("--data", default="data/dev.jsonl")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--loose", action="store_true", help="first token from uncompressed prefill")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--max_new", type=int, default=64)
    a = ap.parse_args()
    r = Runner(a.method, max_new_tokens=a.max_new, strict=not a.loose)
    exs = [json.loads(l) for l in open(a.data)]
    if a.limit:
        exs = exs[:a.limit]
    rows, tot_o, tot_c = [], 0, 0
    for ex in exs:
        r.max_new = ex.get("max_new", a.max_new)
        pred, ob, cb, dt, n = r.run_one(ex, baseline=a.baseline)
        s = score(pred, ex["answers"], ex.get("metric", "all"))
        tot_o += ob; tot_c += cb
        rows.append({"id": ex["id"], "task": ex.get("task"), "n": n, "score": s, "pred": pred,
                     "answers": ex["answers"], "time": dt, "tcomp": r.t_comp, "ratio": ob / cb})
        print(f"{ex['id']:>20} {ex.get('task',''):>12} n={n:5d} s={s:.2f} r={ob/cb:6.2f} t={dt:5.1f}s c={r.t_comp:5.1f}s | {pred[:80]!r}", flush=True)
    mean = sum(x["score"] for x in rows) / len(rows)
    print(f"MEAN_SCORE {mean:.4f}  RATIO {tot_o/tot_c:.3f}  MAXTIME {max(x['time'] for x in rows):.1f}")
    if a.out:
        json.dump(rows, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
