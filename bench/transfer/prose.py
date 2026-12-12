"""Independent bilingual calibration articles with randomly assigned facts."""

import functools
import json
import operator
import os
import random
import sys
from pathlib import Path

from synthetic import key, name


def topics(i):
    r = random.Random(int(os.getenv("TOPIC_SEED", "7404809")) + i)
    city, lead, fund = name(r), name(r), name(r)
    number = str(r.randrange(1200, 9876))
    code = key(r, 4) + "-" + str(r.randrange(120, 986))
    area = r.choice(
        [
            "transportation",
            "history",
            "modern dance",
            "sports",
            "medical education",
            "solid waste",
            "renewable energy",
            "aquaculture",
            "ecology",
            "photography",
            "algebra",
            "folk music",
            "robotics",
            "engineering",
            "landscaping",
            "volunteering",
            "publishing",
            "astronomy",
            "museum education",
            "small businesses",
            "classical music",
            "subway construction",
            "philanthropy",
            "creative writing",
            "community gardening",
        ]
    )
    zh = i % 2
    kind = i // 2 % 4
    fmt = r.choice(
        [
            "a newspaper article",
            "an excerpt from a public hearing transcript",
            "a first-person story",
            "a descriptive project report",
            "a retrospective essay",
            "an interview",
            "a casual conversation",
        ]
    )
    choices = [
        (
            f"the director is {lead}",
            f"Who is the director of the project in {city}?",
            f"{city} 的計畫由誰擔任主管？",
            lead,
        ),
        (
            f"the registration number is {code}",
            f"What is the registration code of the initiative in {city}?",
            f"{city} 這項計畫的登記編號是什麼？",
            code,
        ),
        (
            f"there were exactly {number} participants",
            f"How many people participated in the event in {city}?",
            f"在 {city} 的活動有多少人參加？只寫數字。",
            number,
        ),
        (
            f"the main sponsor is {fund}",
            f"Who provides the main funding for the program in {city}?",
            f"哪個單位是 {city} 這項活動的主要金主？",
            fund,
        ),
    ]
    fact, en, cn, answer = choices[kind]
    language = "Traditional Chinese" if zh else "English"
    prompt = f"Write {fmt} in {language} about a new initiative in the field of {area} in the fictional city of {city}. In the opening paragraph mention {city} and the following fact: {fact}. Keep these names and numbers verbatim, in Latin characters. Add plenty of concrete, original details. About 230 words. Write only the text."
    return prompt, cn if zh else en, answer


def generate():
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import WORK, load_model, tokenizer

    tok, model = tokenizer(), load_model()
    tok.padding_side = "left"
    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    torch.manual_seed(12157 + shard)
    out = WORK / "transfer" / os.environ["SLURM_ARRAY_JOB_ID"]
    out.mkdir(exist_ok=True, parents=True)
    samples = []
    for j in range(2):
        idx = [shard + 16 * (k + 24 * j) for k in range(24)]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": topics(i)[0]}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            for i in idx
        ]
        batch = tok(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        with torch.inference_mode():
            ids = model.generate(
                **batch,
                max_new_tokens=355,
                do_sample=True,
                temperature=0.87,
                top_p=0.94,
            )
        texts = tok.batch_decode(
            ids[:, batch.input_ids.size(1) :], skip_special_tokens=True
        )
        for i, t in zip(idx, texts):
            _, q, a = topics(i)
            samples.append((i, t, q, a))
        print("written", len(samples))
    (out / f"{shard}.json").write_text(json.dumps(samples, ensure_ascii=False))


def make(tok, index, seed):
    root = Path(os.environ["KV_WORK"]) / "transfer" / os.environ["PROSE_JOB"]
    docs = functools.reduce(
        operator.iadd,
        [
            json.loads((root / f"{i}.json").read_text())
            for i in range(16)
            if i % 2 == index % 2
        ],
        [],
    )
    rng = random.Random(index * 37 + seed)
    rng.shuffle(docs)
    header, end = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    ).split("CONTENT")
    size = [4300, 7500, 11500, 15600][(index // 8 + index % 8) % 4]
    ids = tok.encode(header, add_special_tokens=False)
    eligible = []
    for i, text, q, a in docs:
        ids.extend(tok.encode(text + "\n\n", add_special_tokens=False))
        if len(ids) > size:
            break
        if a in text and i % 8 == index % 8:
            eligible.append((q, a))
    if len(eligible) < 3:
        eligible = [
            (q, a) for i, t, q, a in docs if a in t and a in tok.decode(ids[:size])
        ]
    assert len(eligible) >= 3
    probes = []
    for q, a in rng.sample(eligible, 3):
        suffix = (
            "\n\n"
            + q
            + (
                "\n只提供答案。"
                if index % 2
                else "\nGive only the answer, with no explanation."
            )
            + end
        )
        probes.append((tok.encode(suffix, add_special_tokens=False), a))
    return ids[:size], probes


if __name__ == "__main__":
    generate()
