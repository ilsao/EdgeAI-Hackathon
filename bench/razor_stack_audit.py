"""Measure pre- and post-quantization page distortions on actual article prefixes."""
import json
from concurrent.futures import ThreadPoolExecutor

import torch
from common import WORK, load_model, prefill, tokenizer
from d2o_check import load
from prompt_audit import make_input


@torch.inference_mode()
def main():
    names = ("compress90_razor_puzzle_mix", "razor_refit", "razor_guarded")
    codecs = [load(name) for name in names]
    control = codecs[0].KVCompressor(None, None)
    model, tok = load_model(), tokenizer()
    manifest = json.loads((WORK/"manifest.json").read_text())
    stats = torch.zeros(2, 8, dtype=torch.float64, device="cuda")
    page_count = 0
    ids_sample = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row in manifest[:3]:
            source = next(s for line in (WORK/"data"/(row["task"]+".jsonl")).open()
                          if (s := json.loads(line))["_id"] == row["id"])
            ids, cut = make_input(tok, row, source, "original_delayed")
            _, raw, qs = prefill(model, torch.tensor([ids[:cut]], device="cuda"), window=32)
            selected = control.selected(raw, qs, control.budgets(cut, len(raw)))
            ids_sample.append(row["id"])
            for i, members in enumerate(control.batches([k.shape[2] for k,v in selected])):
                if i % 5:
                    continue
                # Use only real lanes. One lane repeated to fill the helper's batch.
                layer, head, end = members[0]
                pair = []
                for x in selected[layer]:
                    x = x[0, head]
                    if end:
                        x = torch.cat((x[:4], x[4:end].float().mean(0, keepdim=True).bfloat16(), x[end:]))
                    pair.append(x[None,None].expand(1,8,-1,-1))
                query = qs[layer][:,4*head:4*head+4].repeat(1,8,1,1)
                outputs = []
                for mod in codecs:
                    packet = mod.encode_factors(pair, query, "factor_mix", pool)
                    outputs.append(mod.decode_factors(packet, "factor_mix", pool))
                n = pair[0].size(2)
                stop = (n//32-1)*32
                for kind, rank in enumerate((16,14)):
                    x = pair[kind][0,0,32:stop].reshape(-1,32,128).float()
                    _,vec = torch.linalg.eigh(x @ x.transpose(1,2))
                    u = vec[:,:,-rank:].transpose(1,2)
                    a = codecs[0].restore_rows(codecs[0].quant_rows(u.bfloat16(),4),4).float()
                    old = u @ x
                    new = codecs[1].fit_coefficients(a,x)
                    def sse(err):
                        return err.square().sum(dtype=torch.float64)
                    bucket = stats[kind]
                    bucket[0] += sse(x)
                    bucket[1] += sse(x-a.transpose(1,2)@old)
                    bucket[2] += sse(x-a.transpose(1,2)@new)
                    errors = []
                    for j, out in enumerate(outputs):
                        delta = x-out[kind][0,0,32:stop].reshape_as(x).float()
                        bucket[3+j] += sse(delta)
                        errors.append(delta.square().sum((1,2)))
                    assert (errors[2] <= errors[0]+1e-4).all()
                    bucket[6] += (errors[1] > errors[0]).sum()
                    bucket[7] += len(x)
                    if kind == 0:
                        page_count += len(x)
            del raw, selected, qs
    print("ARTICLE_PREFIX_IDS", ids_sample)
    for label, values in zip(("K","V"),stats.tolist(),strict=True):
        energy, before, after, d, refit, guard, worse, count = values
        print(label, "pages",int(count),"before_right_quant_nmse",before/energy,after/energy,
              "final_nmse_D_refit_guard",d/energy,refit/energy,guard/energy,
              "refit_worse_pages",int(worse), flush=True)


if __name__ == "__main__":
    main()
