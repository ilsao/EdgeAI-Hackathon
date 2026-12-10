"""Generate independent calibration passages for experiments B through E."""

import random
import sys

import torch
from common import ROOT, WORK, load_model, prefill, prompt_ids, tokenizer

EN = [
    "The district revised its bus schedule in spring.",
    "Repairs to the bridge began on Monday.",
    "The water survey covered twelve villages.",
    "The library extended its opening hours.",
]
ZH = [
    "該區在春季調整了公車時刻表。",
    "橋梁工程於星期一開始。",
    "這次水質調查涵蓋十二個村莊。",
    "圖書館延長了開放時間。",
]


def passage(rng, i, language, kind):
    lines = rng.choices(ZH if language == "zh" else EN, k=450)
    town = f"District {i + 200}"
    number = rng.randrange(10000, 99999)
    label = f"orchid {number}"
    pos = rng.randrange(30, 420)
    evidence = [f"The confidential reference for {town} is {label}."]
    question = (
        f"Which reference was assigned to {town}? Answer with the reference only."
    )
    if language == "zh":
        evidence = [f"第{i + 200}區的保密識別碼為蘭花{number}。"]
        question = f"第{i + 200}區獲分配的識別碼是什麼？請只回答識別碼。"
    elif kind == 1:
        evidence = [f"The current confidential reference for {town} is {label}."]
        lines[(pos + 199) % 450] = (
            f"The expired confidential reference for {town} was iris {number + 1}."
        )
        question = (
            f"What is the current reference for {town}? Return the reference only."
        )
    elif kind == 2:
        evidence = [f"The registry lists {label} as the filing key for {town}."]
        question = f"A clerk must locate the documents of {town}. Which identifier should they look up?"
    elif kind == 3:
        office = f"Cedar Office {i + 63}"
        evidence = [
            f"The records of {town} are handled by {office}.",
            f"The filing identifier of {office} is {label}.",
        ]
        lines[(pos + 173) % 450] = evidence[1]
        lines[(pos + 89) % 450] = (
            f"The filing identifier of Maple Office {i + 63} is iris {number + 1}."
        )
        question = (
            f"Which filing identifier belongs to the office handling records of {town}?"
        )
    lines[pos] = evidence[0]
    return "\n".join(lines) + "\n" + question, evidence


@torch.inference_mode()
def main():
    model, tok = load_model(), tokenizer()
    weights = torch.load(ROOT / "compresskv_kivi/assets.pt", weights_only=True)[
        "weights"
    ]
    cumulative = torch.zeros(36, 32, device="cuda")
    halves = torch.zeros(2, 36, 32, device="cuda")
    phases = {"C": ("C",), "BD": ("B", "D"), "E": ("B", "E")}[sys.argv[1]]
    for phase in phases:
        rng = random.Random(43 if phase in ("D", "E") else 42)
        for i in range(96):
            prompt, evidence = passage(
                rng, i, "zh" if phase == "D" else "en", i % 4 if phase == "C" else 0
            )
            ids = prompt_ids(tok, prompt)
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            offsets = tok(
                text, add_special_tokens=False, return_offsets_mapping=True
            ).offset_mapping
            spans = [(text.index(e), text.index(e) + len(e)) for e in evidence]
            index = [
                j
                for j, (a, b) in enumerate(offsets)
                if any(b > lo and a < hi for lo, hi in spans)
            ]
            _, kv, qs = prefill(model, torch.tensor([ids], device="cuda"))
            for l, ((k, _), q) in enumerate(zip(kv, qs, strict=True)):
                prob = (
                    (q[:, :, -1:].reshape(1, 8, 4, 128) @ k.transpose(-2, -1)).float()
                    / 128**0.5
                ).softmax(-1)
                mass = prob.reshape(32, -1)[:, index].sum(-1)
                cumulative[l] += mass
                halves[i // 48, l] += mass
        heads = cumulative.topk(4).indices.cpu()
        if phase == "B" and sys.argv[1] == "E":
            original = torch.load(
                ROOT / "calibration_variants/B/assets.pt", weights_only=True
            )
            assert torch.equal(heads.sort().values, original["heads"].sort().values)
            continue
        split = halves.topk(4).indices.cpu().tolist()
        overlap = sum(len(set(a) & set(b)) for a, b in zip(*split))
        print(f"{phase}: independent half-set head overlap {overlap}/144", flush=True)
        folder = ROOT / "calibration_variants" / phase
        temp = folder / "assets.pt.tmp"
        torch.save({"heads": heads, "weights": weights}, temp)
        temp.replace(folder / "assets.pt")
        (WORK / f"calibration-overlap-{phase}.txt").write_text(str(overlap))


if __name__ == "__main__":
    main()
