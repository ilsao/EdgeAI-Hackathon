"""Compare latent residual energy and reads on held-out, unlabeled calibration suffixes."""

import json
import sys

import torch
from cross_dev import HERE, OLD, cross_layers, f, folder, load, loc, unpack
from cross_train import examples, scale_head
from mc import logits
from neighbors import held_queries
from thermal_dev import groups


def diagnose(obj, kv, rec, trial, groups, probes):
    g = obj.finalize.__globals__
    n = groups.size(2)
    pos = torch.arange(n, device=groups.device)
    measures = []
    for j, ((k, v), (k0, v0, _), (kh, vh, _), (q, z)) in enumerate(
        zip(kv, rec, trial, probes)
    ):

        def soft(key, q=q, z=z):
            l = (q @ key[0].transpose(1, 2)).float() / 128**0.5
            normal = torch.logaddexp(l.logsumexp(-1), z)
            return l - normal[:, :, None], z - normal

        a, ar = soft(k)
        b, br = soft(kh)
        kl = (a.exp() * (a - b)).sum(2) + ar.exp() * (ar - br)
        miss = groups[j] == 0
        vscale = scale_head(v0[0])
        kscale = scale_head(g["rotary"](k0[0], pos, True))
        ek = ((k[0].float() - kh[0].float()) / kscale).square().mean(-1)
        ev = ((v[0].float() - vh[0].float()) / vscale).square().mean(-1)
        attn = (a.exp().bfloat16() @ v[0]).float() - (
            b.exp().bfloat16() @ vh[0]
        ).float()
        p = a.exp().mean(1)
        measures.append(
            torch.stack(
                [
                    (p * miss).sum(),
                    p.sum(),
                    (ek * miss).sum(),
                    (ev * miss).sum(),
                    (ek * p).sum(),
                    (ev * p).sum(),
                    kl.mean(),
                    (attn / vscale).square().mean(),
                ]
            )
        )
    return torch.stack(measures).sum(0).tolist()


@torch.inference_mode()
def main(job):
    model, tok = load()
    obj = f.codec(OLD.parent / "spectrum197/compress.py", 1, model, tok)
    params = unpack(torch.load(folder(job) / "cross.pt", weights_only=True))
    prefix, questions = list(examples(tok, 14 + f.shard // 8, 8, seed=772361))[
        f.shard % 8
    ]
    ids = torch.tensor([prefix], device="cuda")
    _, kv, q = f.prefill(model, ids, 32)
    packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
    assert not packet[2]
    data = obj.inner_packet(packet)
    rec = obj.decompress(packet)
    pred = cross_layers(obj, data, rec, params)
    probes = held_queries(obj, kv, ids, questions)
    mask = groups(data)
    out = {"n": len(prefix)}
    teacher = torch.stack([logits(model, kv, s, [0])[0] for s in questions])
    for name in ("base", "key", "value", "joint"):
        live = [
            (
                k if name in ("base", "value") else kh,
                v if name in ("base", "key") else vh,
                m,
            )
            for (k, v, m), (kh, vh, _) in zip(rec, pred)
        ]
        got = torch.stack([logits(model, live, s, [0])[0] for s in questions])
        out[name] = diagnose(obj, kv, rec, live, mask, probes) + [
            (teacher.exp() * (teacher - got)).sum(1).mean().item(),
            (teacher.argmax(-1) == got.argmax(-1)).float().mean().item(),
        ]
    print(out)
    loc(f.job, f.shard).write_text(json.dumps(out, allow_nan=False))


def report(job):
    data = [json.loads(loc(job, i).read_bytes()) for i in range(16)]
    total = sum(x["n"] for x in data)
    assert (
        total
        == json.loads((HERE / "results/cross-fit.json").read_bytes())["held_tokens"]
    )
    out = {
        "job": job,
        "prefixes": len(data),
        "tokens": total,
        "suffixes": len(data) * 5,
    }
    for k in ("base", "key", "value", "joint"):
        scores = torch.tensor([x[k] for x in data], dtype=torch.float64)
        if k == "base":
            base = scores
            out["mass"] = float(scores[:, 0].sum() / scores[:, 1].sum())
        change = (scores.sum(0) / base.sum(0) - 1) * 100
        out[k] = dict(
            zip(
                (
                    "key_miss",
                    "val_miss",
                    "key_read",
                    "val_read",
                    "attention_kl",
                    "output_error",
                    "logit_kl",
                ),
                change[2:9].tolist(),
            )
        )
        out[k].update(
            kl_mean=float(scores[:, 8].mean()), agree=float(scores[:, 9].mean())
        )
    print(out)
    (HERE / "results/diagnostic.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        main(sys.argv[2])
    else:
        report(sys.argv[2])
