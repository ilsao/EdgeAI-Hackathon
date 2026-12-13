"""Use already transmitted product-code innovations to predict KV errors in other layers."""

import sys
from pathlib import Path

import torch
from fd import f
from shared185 import OLD
from thermal_dev import groups
from training import examples

HERE = Path(__file__).resolve().parent


def folder(job):
    d = f.WORK / "refine198" / str(job)
    d.mkdir(parents=True, exist_ok=True)
    return d


def scale_head(x):
    return x[:, 4:-4].float().var(1).mean(1).clamp_min(1e-10).sqrt()[:, None, None]


def encoded_features(obj, data, layers, mask):
    g = obj.finalize.__globals__
    n = mask.size(2)
    pos = torch.arange(n, device=mask.device)
    features = []
    params = obj.params
    for j, (pred, (k, v, _)) in enumerate(zip(g["shared"](obj, data[0][0][1]), layers)):
        x = torch.cat([g["rotary"](k[0], pos, True), v[0].float()])
        observed = mask[j] == 1
        z = x - params["mean"][j, :, None].float() - pred
        project = params["basis"][j].float() @ params["rotate"][j, :, :, :8].float()
        y = (z @ project) * observed.repeat(2, 1)[:, :, None]
        features.append(
            torch.cat([y[:8], y[8:], observed.float()[:, :, None]], -1)
            .transpose(0, 1)
            .flatten(1)
        )
    x = torch.cat(features, 1)
    scale, mean = torch.std_mean(x[4:-4], 0)
    x = ((x - mean) / scale.clamp_min(1e-6)).clamp(-6, 6)
    x[:4] = x[-4:] = 0
    return x.bfloat16()


def target(g, kv, layers, mask):
    n = mask.size(2)
    pos = torch.arange(n, device=mask.device)
    for j, ((k, v), (kh, vh, _)) in enumerate(zip(kv, layers)):
        true = g["rotary"](k[0], pos, True)
        rec = g["rotary"](kh[0], pos, True)
        a = (true - rec) / scale_head(rec)
        b = (v[0].float() - vh[0].float()) / scale_head(vh[0])
        y = torch.cat([a, b])
        m = (mask[j] == 0).repeat(2, 1)[:, :, None]
        yield (y.clamp(-4, 4) * m).transpose(0, 1).reshape(n, -1).bfloat16()


@torch.inference_mode()
def train(count):
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(OLD.parent / "spectrum197/compress.py", 1, model, tok)
    g = obj.finalize.__globals__
    xx = torch.zeros(4896, 4896, device="cuda")
    xy = torch.zeros(36, 4896, 2048, device="cuda")
    yy = torch.zeros(36, 2, device="cuda")
    total = 0
    for it, (prefix, _) in enumerate(examples(tok, f.shard, count, seed=772361)):
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
        assert not packet[2]
        data = obj.inner_packet(packet)
        layers = obj.decompress(packet)
        mask = groups(data)
        x = encoded_features(obj, data, layers, mask)
        xx += (x.T @ x).float()
        for j, y in enumerate(target(g, kv, layers, mask)):
            xy[j] += (x.T @ y).float()
            yy[j] += y.float().square().view(len(y), 2, 1024).sum((0, 2))
        total += len(x)
        print(it, len(x), float(yy.sum() / total), flush=True)
        assert not f.hooks(model)
        del data, layers, x, y, kv, q, packet
    torch.save(
        (xx.cpu(), xy.bfloat16().cpu(), yy.cpu(), total),
        folder(f.job) / f"moment{f.shard}.pt",
    )


if __name__ == "__main__":
    train(int(sys.argv[1]))
