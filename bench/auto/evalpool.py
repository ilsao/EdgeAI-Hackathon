"""Persistent development model. Query construction and scoring stay outside codecs."""

import importlib.util
from types import SimpleNamespace

import torch
from base_store import load, version
from base_store import path as cachefile
from compact import expand_fields, flatten_fields
from fd import f, size
from formats import observe
from panel176 import grade, labels
from poolio import POOL, REPO, freeze, read, sha
from real185 import score_group
from transfer_dev import text_scores
from trial176 import equal


def plugin(folder, lock):
    file = folder / "candidate.py"
    if sha(file) != lock:
        raise ValueError("candidate hash")
    spec = importlib.util.spec_from_file_location("candidate_" + lock, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Evaluator:
    def __init__(self):
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
        self.model, self.tok = f.load_model(), f.tokenizer()
        self.obj = f.codec(
            REPO / "highrate/submissions/refine198/compress.py", 1, self.model, self.tok
        )
        self.plan = read(POOL / "plan.json")
        check = self.plan.pop("sha")
        assert check == freeze(self.plan) and version() == self.plan["version"]
        self.plan_hash = check
        self.letters = torch.tensor(
            [self.tok.encode(x, add_special_tokens=False)[0] for x in "ABCD"],
            device="cuda",
        )
        self.stamp = [p._version for p in self.model.parameters()]

    def score(self, key, ids, query, grading, layers, base):
        spec, control, bf = grading
        if key[0] == "r":
            result = grade(self.model, self.tok, "race", layers, base)
            return [
                sum(v[2] for v in result),
                control,
                987 / 240,
                sum(v[0] for v in result) / len(result),
            ]
        if key[0] == "l":
            pred = score_group(self.model, self.tok, "delayed", ids, *query, layers)
            return [text_scores(spec, spec["answers"], pred)[0], control, bf]
        x = [
            observe(
                self.model,
                self.tok,
                layers,
                torch.nn.functional.pad(
                    torch.tensor([s], device="cuda"), (ids.numel(), 0)
                ),
                ids.numel(),
                8,
                self.letters,
            )
            for s in query
        ]
        scores = [
            sum(r[i] == answer for r, answer in zip(x, spec, strict=True))
            for i in range(3)
        ]
        return [
            scores[0],
            control[0],
            bf[0],
            scores[1] - control[1],
            scores[2] - control[2],
        ]

    @torch.inference_mode()
    def prefix(self, key, units, stage):
        rec = self.plan["meta"][key]
        p = POOL / "data" / (key + ".pt")
        assert sha(p) == rec["sha"]
        tokens, queries, grading = torch.load(p, weights_only=True)
        ids = tokens.reshape(1, -1).cuda()
        n = ids.numel()
        section = "novels" if key[0] == "q" else "blocks"
        assert (
            n == rec["n"] and sha(cachefile("1027631-203", section, ids)) == rec["base"]
        )
        torch.cuda.reset_peak_memory_stats()
        start = f.seconds()
        _, kv, q = f.prefill(self.model, ids, 32)
        obj = self.obj
        g = obj.finalize.__globals__
        wire, block, _ = load("1027631-203", section, ids)
        data = obj.inner_packet((wire, block, False))
        mask = g["groups"](data)
        layers = obj.recover(data)
        probes = g["future_queries"](obj, kv, ids)
        echoes = g["readbacks"](obj, kv, ids)
        if block is not None:
            layers = g["apply"](layers, block, 1.0)
            pred = g["cross_layers"](
                obj, data, layers, g["transfer_weights"](obj.params)
            )
            choose = g["transfer_tests"](kv, layers, pred, probes, echoes)
            layers = g["insert"](layers, pred, choose)
            del pred
            wire = g["record_choice"](wire, choose)
        base = (wire, block, False)
        budget = 1474560 * n // 1754 - size(flatten_fields(base)) - 4096
        common = f.seconds() - start
        gold = (
            labels(self.model, self.tok, "race", queries, kv, ids)
            if key.startswith("r")
            else None
        )
        output = {}
        for family, mod, arms in units:
            ctx = SimpleNamespace(
                n=n,
                ids=ids,
                kv=kv,
                queries=q,
                layers=layers,
                mask=mask,
                g=g,
                room=budget,
                shared={},
                obj=obj,
                probes=probes,
                echoes=echoes,
            )
            for arm in arms:
                t = f.seconds()
                if getattr(mod, "FULL_CODEC", False):
                    packet = mod.encode_full(obj, kv, q, ids, arm)
                    restored = mod.decode_full(packet, obj.params)
                else:
                    side = mod.encode(ctx, arm) if budget > 0 else None
                    packet = (
                        flatten_fields((*base, side))
                        if side is not None
                        else flatten_fields(base)
                    )
                    unpacked = expand_fields(packet)
                    restored = (
                        mod.decode(layers, unpacked[3], mask, g)
                        if len(unpacked) > 3
                        else layers
                    )
                    if stage == 0 and len(unpacked) > 3:
                        assert equal(unpacked[3], side)
                b = size(packet)
                elapsed = f.seconds() - t
                assert b > 0 and b * 175 <= 147456 * n and len(restored) == 36
                if stage == 0:
                    assert all(
                        k.shape == v.shape == (1, 8, n, 128)
                        and k.dtype == v.dtype == torch.bfloat16
                        and m.shape == (1, 8, n)
                        and m.dtype == torch.bool
                        for k, v, m in restored
                    )
                    assert torch.stack(
                        [x.isfinite().all() for layer in restored for x in layer[:2]]
                    ).all()
                scores = self.score(key, ids, queries, grading, restored, gold)
                output[family + "." + arm] = {
                    "key": key,
                    "score": scores,
                    "raw": 147456 * n,
                    "bytes": b,
                    "extra": elapsed,
                    "shared": common,
                    "duration": f.seconds() - t,
                    "peak": torch.cuda.max_memory_allocated() / 2**30,
                }
                del packet, restored
            del ctx
        assert not f.hooks(self.model) and self.stamp == [
            p._version for p in self.model.parameters()
        ]
        return output

    def evaluate(self, job):
        assert self.plan_hash == job["plan"]
        units = [
            (family, plugin(POOL / "bundles" / d["hash"], d["code"]), d["arms"])
            for family, d in job["families"].items()
        ]
        return [self.prefix(key, units, job["stage"]) for key in job["keys"]]
