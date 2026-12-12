"""Create fictional independent documents. No files or prompts from any benchmark."""

import json
import os
import random
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
sys.path.insert(0, str(here.parent / "transfer"))
from common import WORK, load_model, tokenizer
from synthetic import name


def prompt(i):
    rng = random.Random(int(os.getenv("SEED", "3806572")) + i)
    place, a, b, c = [name(rng) for _ in range(4)]
    mode = i // 2 % 6
    lang = "English" if i % 2 == 0 else "Chinese, using natural vocabulary"
    field = rng.choice(
        [
            "astronomy",
            "public transit",
            "orchard planning",
            "marine archaeology",
            "music",
            "painting",
            "glass manufacturing",
            "urban trees",
            "climate modeling",
            "photography",
            "robotics",
            "architecture",
            "fermentation",
            "ocean currents",
            "theatre",
            "sound recording",
            "museum lighting",
            "solar energy",
            "cultural tourism",
            "local radio",
            "children's literature",
            "medieval history",
            "marathon running",
            "geology",
            "linguistics",
            "optical engineering",
        ]
    )
    genre = [
        f"a collection of letters between {a} and {b} over several years about a journey they are planning, with datelines, shifting opinions, and commitments",
        f"a lively online forum thread with timestamps where {a}, {b}, {c} and other users post detailed questions and conflicting replies to each other",
        f"an excerpt from a university textbook, with worked examples, footnotes, questions for further study and a bibliography. Mention results by {a} and {b}",
        f"a set of dated sports and cultural event announcements including past results, participants, programme highlights and ticket prices. Mention {a} and {c}",
        f"a radio play in four scenes with characters called {a}, {b} and {c}. Add stage notes. The characters uncover an unexpected predicament and deal with it",
        f"a detailed travel guide to several villages including {a} and {c}. Give landmarks, local traditions, a map description and practical suggestions",
    ][mode]
    msg = f"Write {genre}. The setting is the fictional region of {place} and the subject is {field}. Use {lang}. Use plausible names, locations, dates and concrete details throughout. Imagine this is part of a longer work. Write approximately 1400 words. Give only the document itself."
    return msg


def run():
    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    out = WORK / "broad" / os.environ["SLURM_ARRAY_JOB_ID"]
    out.mkdir(exist_ok=True, parents=True)
    model, tok = load_model(), tokenizer()
    torch.manual_seed(35207 + shard + int(os.getenv("SEED", "3806572")))
    tok.padding_side = "left"
    samples = []
    for j in range(2):
        idx = [shard + 16 * (k + 16 * j) for k in range(16)]
        requests = [
            tok.apply_chat_template(
                [{"role": "user", "content": prompt(i)}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for i in idx
        ]
        batch = tok(
            requests, return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        with torch.inference_mode():
            y = model.generate(
                **batch,
                max_new_tokens=1664,
                do_sample=True,
                temperature=0.86,
                top_p=0.95,
            )
        texts = tok.batch_decode(
            y[:, batch.input_ids.size(1) :], skip_special_tokens=True
        )
        samples.extend(zip(idx, texts, strict=True))
        print("generated", len(samples))
    (out / f"{shard}.json").write_text(json.dumps(samples, ensure_ascii=False))


if __name__ == "__main__":
    run()
