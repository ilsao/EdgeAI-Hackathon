"""Two-process size, boundary and ownership checks on synthetic prefixes."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "highrate"))
from common import ROOT, WORK, load_model, prefill, tokenizer
from evaluate import codec, seconds
from razor_stack_masks import complete_masked
from screen import article

TMP = Path(os.environ["SCRATCH_EVAL"])
FOLDER = ROOT / "highrate/submissions" / sys.argv[2]
JOB = os.environ["SLURM_ARRAY_JOB_ID"]


def hooks(model):
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules()
    )


@torch.inference_mode()
def run(model, tok, phase):
    enc = phase == "encode"
    proc = codec(
        FOLDER / "compress.py", 1, model if enc else None, tok if enc else None
    )
    stamp = [w._version for w in model.parameters()]
    pointers = {w.untyped_storage().data_ptr() for w in model.parameters()}
    assert all(
        t.untyped_storage().data_ptr() not in pointers for t in proc.params.values()
    )
    assert hooks(model) == 0
    if hasattr(proc, "compact"):
        labels = [f"Entry {j}: " for j in range(1, 9)]
        lines = [f"City {j} | " + "water inventory " * 9 for j in range(8)]

        def document(rows):
            return "\n\n".join(["Inventory"] + [k + v for k, v in zip(labels, rows)])

        assert proc.compact(document(lines)) is None
        assert proc.compact(document(lines[:4] * 2)) == document(lines[:4])
        templates = [
            f"Record:\nCity {i}\nA lengthy description\nCategory: Z" for i in range(8)
        ]
        shorter = proc.compact("\n\n".join(["Archive", *templates]))
        assert shorter.count("Category: Z") == 8 and "description" not in shorter
    summary = {}
    lengths = [4096, 8193, 16384]
    if hasattr(proc, "compact"):
        entries = [article(73 + i).splitlines()[0:18] for i in range(6)]
        repeated = "\n\n".join(
            ["Inventory"]
            + [f"Record {i + 1}: " + " ".join(x) for i, x in enumerate(entries * 2)]
        )
        structured = tok.encode(repeated, return_tensors="pt", add_special_tokens=False)
        assert 4096 <= structured.size(1) <= 16384
        lengths.append(structured.size(1))
    for n in lengths:
        path = TMP / f"packet-{n}"
        meta = TMP / f"meta-{n}"
        torch.cuda.reset_peak_memory_stats()
        if enc:
            ids = tok(article(52) * 8, return_tensors="pt").input_ids[:, :n].cuda()
            if n not in (4096, 8193, 16384):
                ids = structured.cuda()
            assert ids.size(1) == n
            t = seconds()
            _, kv, qs = prefill(model, ids, proc.query_window)
            info = {"input_ids": ids, "context_length": n}
            packet = proc.compress(kv, qs, info)
            with path.open("wb") as f:
                torch.save(packet, f)
            r = {
                "produce_s": seconds() - t,
                "raw": sum(x.nbytes for p in kv for x in p),
                "size": path.stat().st_size,
                "peak": torch.cuda.max_memory_allocated(),
            }
            r["ratio"] = r["raw"] / r["size"]
            assert r["ratio"] > 100
            meta.write_text(json.dumps(r))
            del kv, qs, packet
        else:
            r = json.loads(meta.read_text())
            t = seconds()
            with path.open("rb") as f:
                packet = torch.load(f, weights_only=True, map_location="cpu")
            layers = proc.decompress(packet)
            restore_s = seconds() - t
            assert len(layers) == 36
            for j, (k, v, mask) in enumerate(layers):
                assert (
                    k.shape == v.shape == (1, 8, k.shape[2], 128)
                    and 1 <= k.shape[2] <= n
                )
                assert (
                    k.dtype == v.dtype == torch.bfloat16
                    and k.isfinite().all()
                    and v.isfinite().all()
                )
                assert mask.dtype == torch.bool and mask.shape == k.shape[:3]
                assert mask.sum(-1)[0].tolist() == [m + 8 for m in packet[0][j]]
            # Only now provide an unseen question. Prefix token IDs are unnecessary.
            suffix = tok.encode(
                "\nName one city in the records.",
                return_tensors="pt",
                add_special_tokens=False,
            ).cuda()
            ids = torch.nn.functional.pad(suffix, (n, 0))
            t = seconds()
            _ = complete_masked(model, tok, layers, ids, n, 64)
            r.update(
                total_s=r["produce_s"] + restore_s + seconds() - t,
                restore_s=restore_s,
                peak=max(r["peak"], torch.cuda.max_memory_allocated()),
            )
            assert r["total_s"] < 60
            summary[n] = r
            del packet, layers
        assert stamp == [w._version for w in model.parameters()] and hooks(model) == 0
        print(n, phase, r)
    if not enc:
        summary["sha256"] = {
            name: hashlib.sha256((FOLDER / name).read_bytes()).hexdigest()
            for name in ("compress.py", "assets.pt")
        }
        out = WORK / "agnostic" / JOB
        out.mkdir(exist_ok=True, parents=True)
        (out / "stress.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    run(load_model(), tokenizer(), sys.argv[1])
