"""Collect pre-RoPE K and V statistics on generic calibration text (wikitext train[:150000],
disjoint from eval haystacks) and build per-(layer, kv-head) PCA bases -> assets_pca.pt"""
import os, sys, torch
os.environ.setdefault("HF_HOME", "hf_cache")
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("QWEN_PATH", "models/Qwen3-8B")
OUT = sys.argv[1] if len(sys.argv) > 1 else "assets_pca.pt"
NSEQ, SEQ = int(os.environ.get("NSEQ", 12)), int(os.environ.get("SEQ", 6144))

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval()
wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:150000]")
text = "\n".join(t for t in wiki["text"] if t.strip())
ids = tok(text[: NSEQ * SEQ * 6], return_tensors="pt").input_ids[0][: NSEQ * SEQ]
# Chinese half: generic Chinese Wikipedia text (ext/zhwiki_calib.txt), no LongBench data
zt = [open(os.environ.get("ZHWIKI_TXT", "zhwiki_calib.txt")).read()]
import random; random.Random(1).shuffle(zt)
zids = tok("\n".join(zt)[: NSEQ * SEQ * 2], return_tensors="pt").input_ids[0]
assert zids.numel() >= NSEQ * SEQ, zids.numel()
ids = torch.stack([ids.view(NSEQ, SEQ), zids[: NSEQ * SEQ].view(NSEQ, SEQ)], 1).reshape(-1)  # interleave en/zh chunks
NSEQ = 2 * NSEQ

L, H, D = 36, 8, 128
stats = {kind: [[{"s": torch.zeros(D, dtype=torch.float64, device="cuda"),
                  "ss": torch.zeros(D, D, dtype=torch.float64, device="cuda"), "n": 0} for _ in range(H)]
                for _ in range(L)] for kind in ("k", "v")}


qsq = torch.zeros(L, H, D, dtype=torch.float64, device="cuda"); qn = [0]


def addq(li, q):  # q [n, 32, D] pre-RoPE (after q_norm)
    g = q.shape[1] // H
    qsq[li] += q.double().pow(2).view(q.shape[0], H, g, D).sum((0, 2))
    if li == 0:
        qn[0] += q.shape[0] * g


def add(kind, li, x):  # x [n, H, D]
    for h in range(H):
        xx = x[:, h].double()
        st = stats[kind][li][h]
        st["s"] += xx.sum(0); st["ss"] += xx.T @ xx; st["n"] += xx.shape[0]


hooks = []
for li, layer in enumerate(model.model.layers):
    at = layer.self_attn
    hooks.append(at.k_norm.register_forward_hook(lambda m, i, o, li=li: add("k", li, o[0, 4:].float())))
    hooks.append(at.q_norm.register_forward_hook(lambda m, i, o, li=li: addq(li, o[0, 4:].float())))
    hooks.append(at.v_proj.register_forward_hook(lambda m, i, o, li=li: add("v", li, o[0, 4:].view(-1, H, D).float())))

with torch.no_grad():
    for s in range(NSEQ):
        chunk = ids[s * SEQ:(s + 1) * SEQ][None].cuda()
        if chunk.shape[1] < SEQ:
            break
        model(input_ids=chunk, use_cache=False, logits_to_keep=1)
        print("seq", s, flush=True)
for h in hooks:
    h.remove()

assets = {}
qw = (qsq / qn[0]).float()
qw = (qw[..., :D // 2] + qw[..., D // 2:]) / 2
qw = torch.cat([qw, qw], -1)  # RoPE-pair averaged query energy [L,H,D]
assets["q_w"] = qw.cpu()
# query-weighted K basis: PCA of diag(sqrt(w)) (k - mu)
kw_b, kw_e = [], []
for li in range(L):
    b_l, e_l = [], []
    for h in range(H):
        st = stats["k"][li][h]
        mu = st["s"] / st["n"]
        cov = st["ss"] / st["n"] - torch.outer(mu, mu)
        sw = qw[li, h].double().sqrt()
        e, U = torch.linalg.eigh(sw[:, None] * cov * sw[None, :])
        o = e.argsort(descending=True)
        b_l.append(U[:, o].float()); e_l.append(e[o].clamp_min(0).float())
    kw_b.append(torch.stack(b_l)); kw_e.append(torch.stack(e_l))
assets["kw_basis"] = torch.stack(kw_b).half().cpu()
assets["kw_eig"] = torch.stack(kw_e).float().cpu()
for kind in ("k", "v"):
    means, bases, eig = [], [], []
    for li in range(L):
        m_l, b_l, e_l = [], [], []
        for h in range(H):
            st = stats[kind][li][h]
            mu = st["s"] / st["n"]
            cov = st["ss"] / st["n"] - torch.outer(mu, mu)
            e, U = torch.linalg.eigh(cov)
            order = e.argsort(descending=True)
            m_l.append(mu.float()); b_l.append(U[:, order].float()); e_l.append(e[order].clamp_min(0).float())
        means.append(torch.stack(m_l)); bases.append(torch.stack(b_l)); eig.append(torch.stack(e_l))
    assets[kind + "_mean"] = torch.stack(means).half().cpu()   # [L,H,D]
    assets[kind + "_basis"] = torch.stack(bases).half().cpu()  # [L,H,D,D] columns = components
    assets[kind + "_eig"] = torch.stack(eig).float().cpu()     # [L,H,D]
torch.save(assets, OUT)
for kind in ("k", "v"):
    e = assets[kind + "_eig"]
    frac = (e.cumsum(-1) / e.sum(-1, keepdim=True)).mean((0, 1))
    print(kind, "energy captured by top 8/16/32/64 dims:", [round(frac[i - 1].item(), 4) for i in (8, 16, 32, 64)])
print("saved", OUT, os.path.getsize(OUT) / 2**20, "MiB")
