"""Pre-submission checks.

  python harness/checks.py [--compressor compress.py] [--data data/dev.jsonl]
"""
import argparse
import ast
import gc
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
import torch  # noqa: E402

ALLOWED_TOP = {"torch", "triton", "transformers", "tokenizers", "safetensors", "accelerate",
               "huggingface_hub", "numpy"}
STDLIB = set(sys.stdlib_module_names)

ok_all = True


def report(ok, msg):
    global ok_all
    ok_all &= bool(ok)
    print(("  PASS " if ok else "  FAIL ") + msg)


def static_checks(path):
    print("[static]")
    raw = open(path, "rb").read()
    try:
        src = raw.decode("utf-8")
        report(True, "utf-8")
    except UnicodeDecodeError:
        report(False, "utf-8"); return
    report(len(raw) <= 2**20, f"size {len(raw)} bytes <= 1 MiB")
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top not in ALLOWED_TOP and top not in STDLIB:
                    bad.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                bad.append("relative import")
            elif node.module:
                top = node.module.split(".")[0]
                if top not in ALLOWED_TOP and top not in STDLIB:
                    bad.append(node.module)
        elif isinstance(node, ast.Name) and node.id == "__import__":
            bad.append("__import__")
        elif isinstance(node, ast.Attribute) and node.attr == "import_module":
            bad.append("import_module")
    report(not bad, f"imports whitelisted {bad if bad else ''}")
    names = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    report("KVCompressor" in names, "defines class KVCompressor")
    assets = os.path.join(os.path.dirname(os.path.abspath(path)), "assets.pt")
    if os.path.exists(assets):
        report(os.path.getsize(assets) <= 100 * 2**20, f"assets.pt {os.path.getsize(assets)/2**20:.1f} MiB <= 100 MiB")


def tensors_in(obj, depth=0, seen=None):
    seen = seen if seen is not None else set()
    if id(obj) in seen or depth > 6:
        return
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, torch.nn.Module):
        return  # holding modules is allowed
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from tensors_in(v, depth + 1, seen)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from tensors_in(v, depth + 1, seen)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        yield from tensors_in(vars(obj), depth + 1, seen)


def hook_count(model):
    n = 0
    for m in model.modules():
        n += len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        n += len(getattr(m, "_forward_hooks_with_kwargs", {}))
    import torch.nn.modules.module as M
    n += len(M._global_forward_hooks) + len(M._global_forward_pre_hooks) + len(M._global_backward_hooks)
    return n


def runtime_checks(path, data, cfg):
    print("[runtime]")
    model, tok = lib.load_model()
    mod = lib.load_compressor_module(path)
    if cfg:
        import json
        mod.CONFIG.update(json.loads(cfg))
    params = {p.data_ptr() for p in model.parameters()} | {b.data_ptr() for b in model.buffers()}
    weights_before = {n: p.detach().float().sum().item() for n, p in list(model.named_parameters())[:20]}

    h_init = hook_count(model)
    c1 = mod.KVCompressor(model, tok)
    c2 = mod.KVCompressor(model, tok)
    report(hook_count(model) == h_init, "no hooks left after __init__")
    t1, t2 = list(tensors_in(c1)), list(tensors_in(c2))
    same = len(t1) == len(t2) and all(a.shape == b.shape and torch.equal(a.cpu(), b.cpu()) for a, b in zip(t1, t2))
    report(same, f"__init__ deterministic ({len(t1)} tensors in self)")
    report(not any(t.data_ptr() in params for t in t1 if t.numel()), "self holds no weight references")
    qw = getattr(c1, "query_window", 64)
    report(isinstance(getattr(mod.KVCompressor, "query_window", 64), int), f"query_window = {qw}")

    exs = sorted(lib.load_jsonl(data), key=lambda e: e["n_tokens"])
    for ex in (exs[0], exs[-1]):
        h0 = hook_count(model)
        ids = lib.build_prompt_ids(tok, ex["prompt"]).cuda()
        S = ids.shape[1]
        kv, q, logits = lib.prefill(model, ids, c1, qw)
        report(len(q) == 36 and q[0].shape[2] == (min(qw, S) if qw > 0 else S), "queries shape")
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        t0 = lib.sync()
        obj = c1.compress(kv, q, {"input_ids": ids, "context_length": S, "query_window": qw})
        t1_ = lib.sync()
        extra = (torch.cuda.max_memory_allocated() - base_mem) / 2**30
        report(hook_count(model) == h0, "no hooks left after compress")
        report(extra < 12, f"compress extra peak memory {extra:.2f} GiB < 12")
        buf = io.BytesIO(); torch.save(obj, buf); size = buf.tell()
        report(size < 2 * lib.original_kv_bytes(S), f"S={S} size={size} ratio={lib.original_kv_bytes(S)/size:.1f}x, compress {t1_-t0:.2f}s")
        del kv, q
        gc.collect(); torch.cuda.empty_cache()
        buf.seek(0)
        obj2 = torch.load(buf, weights_only=False)
        c3 = mod.KVCompressor(model, tok)
        try:
            h_dec = hook_count(model)
            with lib.PoisonModel(model) as pm:
                h_poison = hook_count(model)
                out = c3.decompress(obj2)
                h_after = hook_count(model)
            report(True, "decompress runs with poisoned model")
            report(h_after == h_poison and hook_count(model) == h_dec, "no hooks left after decompress")
        except Exception as e:  # noqa: BLE001
            report(False, f"decompress with poisoned model: {type(e).__name__}: {e}")
            continue
        try:
            lib.validate_decompressed(out, S)
            report(True, "decompressed shapes/dtypes/masks valid")
        except AssertionError as e:
            report(False, f"validate: {e}")
        with lib.PoisonModel(model):
            out2 = mod.KVCompressor(model, tok).decompress(obj2)
        det = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(out, out2))
        report(det, "decompress deterministic across fresh instances")
        del out, out2, obj, obj2
        gc.collect(); torch.cuda.empty_cache()

    weights_after = {n: p.detach().float().sum().item() for n, p in list(model.named_parameters())[:20]}
    report(weights_before == weights_after, "weights unchanged")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compressor", default=os.path.join(lib.ROOT, "compress.py"))
    ap.add_argument("--data", default=os.path.join(lib.ROOT, "data", "dev.jsonl"))
    ap.add_argument("--cfg", default="")
    ap.add_argument("--static-only", action="store_true")
    args = ap.parse_args()
    static_checks(args.compressor)
    if not args.static_only:
        runtime_checks(args.compressor, args.data, args.cfg)
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
