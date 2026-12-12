"""Synthetic-only candidate factory. Load only calibration statistics, never task data."""

import copy
import os
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F


def coordinates(self, layer, head, group, code):
    book = self.params["keys" if head < 8 else "values"][layer, head % 8]
    idx = torch.arange(book.size(0), device=code.device)
    z = book[idx[None], code.long()].transpose(1, 2).flatten(1)
    return F.pad(z.float(), (0, 128 - z.size(1))) * self.params["scale"][layer, head]


def quantize(self, x, layer, head, group, power):
    x = x.float() - self.params["mean"][layer, head]
    raw = x @ self.params["basis"][layer, head].float()
    z = raw / self.params["scale"][layer, head]
    book = self.params["keys" if head < 8 else "values"][layer, head % 8].float()
    bias = book.square().sum(-1)[:, None]
    parts = []
    groups, _, width = book.shape
    for block in z.split(1024):
        q = block[:, : groups * width].reshape(-1, width, groups).permute(2, 0, 1)
        parts.append((2 * (q @ book.transpose(1, 2)) - bias).argmax(-1).T.byte())
    code = torch.cat(parts)
    approx = self.coordinates(layer, head, group, code)
    gain = (raw.norm(dim=1) / approx.norm(dim=1).clamp_min(1e-6)).pow(power)
    return code, (gain * 96).round().clamp(1, 255).byte()


def configure(obj, name):
    if not hasattr(obj, "experiments"):
        obj.experiments = {}
    if name in obj.experiments:
        return obj.experiments[name]
    trial = copy.copy(obj)
    params = dict(obj.params)
    job = os.getenv("BOOKS_JOB", "1017599")
    root = Path(os.environ["KV_WORK"]) / "latent" / job

    def load(k):
        return torch.load(
            root / (k + ".pt"), map_location="cpu", weights_only=True
        ).cuda()

    original_name = name
    if name.startswith("tuned"):
        from adjust import attach

        trial = copy.copy(configure(obj, os.environ["VARIANT"]))
        attach(trial, name[5:])
        obj.experiments[name] = trial
        return trial
    if name.startswith("res"):
        from residual import attach

        trial = copy.copy(configure(obj, "gate1"))
        attach(trial, name[3:])
        obj.experiments[name] = trial
        return trial
    if name.startswith("dense"):
        from shared import attach

        trial = copy.copy(configure(obj, "gate1"))
        attach(trial, name[5:])
        obj.experiments[name] = trial
        return trial
    if name.startswith("anchor"):
        from anchors import attach

        trial = copy.copy(configure(obj, "gate1"))
        attach(trial, name[6:])
        obj.experiments[name] = trial
        return trial
    if name.startswith("gate"):
        from gate import attach

        trial = copy.copy(configure(obj, os.getenv("TYPE", "f12")))
        attach(trial, name[4:])
        obj.experiments[name] = trial
        return trial
    if name == "pair":
        from pair import attach

        root = Path(os.environ["KV_WORK"]) / "latent" / "1017637"
        attach(trial, load)
        obj.experiments[name] = trial
        return trial
    if name.startswith("sharp"):
        root = Path(os.environ["KV_WORK"]) / "latent" / "1017654"
        name = "f" + name[5:]
    if name.startswith("opq"):
        root = Path(os.environ["KV_WORK"]) / "latent" / os.environ["OPQ_JOB"]
        left, right = map(int, name[3:].split("x"))
        trial.groups = (128 // left, 128 // right)
        params["keys"] = load(f"k{left}")
        params["values"] = load(f"v{right}")
        for k in ("basis", "inverse"):
            params[k] = torch.cat(
                [load(f"{k}{left}")[:, :8], load(f"{k}{right}")[:, 8:]], 1
            )
        for k in ("scale", "mean"):
            params[k] = load(k)
    elif name.startswith("rate"):
        left, right = map(int, name[4:].split("x"))
        trial.groups = (128 // left, 128 // right)
        params["keys"] = load(f"k{left}")
        params["values"] = load(f"v{right}")
        for k in ("basis", "inverse", "scale", "mean"):
            params[k] = load(k)
    elif name.startswith("f"):
        size = int(name[1:])
        trial.groups = (128 // size, 128 // (24 - size))
        params["keys"] = load(f"k{size}")
        params["values"] = load(f"v{24 - size}")
        for k in ("basis", "inverse", "scale", "mean"):
            params[k] = load(k)
    elif name == "value":
        params["values"] = load("v8")
        for k in ("basis", "inverse", "scale", "mean"):
            params[k] = torch.cat([params[k][:, :8], load(k)[:, 8:]], 1)
    elif name == "key":
        params["keys"] = load("k16")
        for k in ("basis", "inverse", "scale", "mean"):
            params[k] = torch.cat([load(k)[:, :8], params[k][:, 8:]], 1)
    else:
        raise ValueError(name)
    trial.params = params
    trial.quantize = MethodType(quantize, trial)
    trial.coordinates = MethodType(coordinates, trial)
    obj.experiments[original_name] = trial
    return trial


def compress(name, obj, kv, q, info):
    return configure(obj, name).compress(kv, q, info)


def decompress(name, obj, packet):
    return configure(obj, name).decompress(packet)
