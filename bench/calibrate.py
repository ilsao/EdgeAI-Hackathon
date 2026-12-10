import random
import sys

import torch
from common import ROOT, load_model, prefill, prompt_ids, tokenizer

sys.path.insert(0, str(ROOT))
from compress import KVCompressor


def attend(q, keys, values):
    # Only the final prefill query observes every prompt position.
    query = q[:, :, -1:].reshape(1, 8, 4, 128)
    prob = ((query @ keys.transpose(-2, -1)).float() / 128**0.5).softmax(-1)
    return prob.reshape(32, -1), (prob.to(values.dtype) @ values).reshape(1, 1, 4096)


@torch.inference_mode()
def main():
    model, tok = load_model(), tokenizer()
    rng = random.Random(42)
    ranks = torch.zeros(36, 32, device="cuda")
    errors = torch.zeros(36, device="cuda")
    filler = [
        "The district revised its bus schedule in spring.",
        "Repairs to the bridge began on Monday.",
        "The water survey covered twelve villages.",
        "The library extended its opening hours.",
    ]
    bilingual = "--bilingual" in sys.argv
    chinese_filler = [
        "該區在春季調整了公車時刻表。",
        "橋梁工程於星期一開始。",
        "這次水質調查涵蓋十二個村莊。",
        "圖書館延長了開放時間。",
    ]
    for phase in ("rank",) if bilingual else ("rank", "allocate"):
        for i in range(24):
            chinese = bilingual and i % 2 == 1
            lines = rng.choices(chinese_filler if chinese else filler, k=450)
            town = f"District {i + 200}"
            label = f"orchid {rng.randrange(10000, 99999)}"
            pos = rng.randrange(30, 420)
            evidence = f"The confidential reference for {town} is {label}."
            question = f"Which reference was assigned to {town}? Answer with the reference only."
            if chinese:
                town = f"第{i + 200}區"
                label = label.replace("orchid ", "蘭花")
                evidence = f"{town}的保密識別碼為{label}。"
                question = f"{town}獲分配的識別碼是什麼？請只回答識別碼。"
            lines[pos] = evidence
            prompt = "\n".join(lines) + "\n" + question
            ids = prompt_ids(tok, prompt)
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            offset = text.index(evidence)
            offsets = tok(
                text, add_special_tokens=False, return_offsets_mapping=True
            ).offset_mapping
            span = [
                j
                for j, (a, b) in enumerate(offsets)
                if b > offset and a < offset + len(evidence)
            ]
            _, kv, queries = prefill(model, torch.tensor([ids], device="cuda"))
            for layer, ((k, v), q) in enumerate(zip(kv, queries)):
                prob, full = attend(q, k, v)
                if phase == "rank":
                    ranks[layer] += prob[:, span].sum(-1)
                else:
                    heads = ranks[layer].topk(4).indices.tolist()
                    idx = KVCompressor.positions(
                        k, q, heads, max(8, round(len(ids) * 0.05))
                    )
                    _, sub = attend(q, k.index_select(2, idx), v.index_select(2, idx))
                    project = model.model.layers[layer].self_attn.o_proj
                    errors[layer] += project(full - sub).float().norm() / project(
                        full
                    ).float().norm().clamp_min(1e-8)
    if bilingual:
        original = torch.load(ROOT / "compresskv_kivi/assets.pt", weights_only=True)
        weights = original["weights"]
        folders = (ROOT / "compresskv_kivi_bilingual",)
    else:
        weights = (errors / errors.mean()).clamp(0.5, 2)
        folders = (ROOT, ROOT / "compresskv_kivi")
    assets = {"heads": ranks.topk(4, dim=1).indices.cpu(), "weights": weights.cpu()}
    for folder in folders:
        temp = folder / "assets.pt.tmp"
        torch.save(assets, temp)
        temp.replace(folder / "assets.pt")
    print("Calibrated 36 layers on independent synthetic passages")


if __name__ == "__main__":
    main()
