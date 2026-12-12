"""Only RACE training articles outside RACE dev. Do not load answer columns."""

import json
import sys

import torch
from affinity import signature
from dev import f
from mc import DATA, HERE
from training import examples


@torch.inference_mode()
def run():
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    head, tail = tok.apply_chat_template(
        [{"role": "user", "content": "BODY"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("BODY")

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    rows = []
    for j, (prefix, qs) in enumerate(examples(tok, f.shard, 18, seed=174611)):
        index = j * 16 + f.shard
        cut = len(enc(tail))
        style = index % 6
        article = prefix
        if style >= 4:
            article = prefix[len(enc(head)) :]
        q = qs[3 + index % 2] if j % 4 else qs[0]
        start = len(q) - cut
        if style == 3:
            q = enc(
                "\n\nDescribe the key ideas and the reasoning of the authors. Include details in your response."
                + tail
            )
        if style == 4:
            q = q[:start] + enc("\nAnswer:\n")
        if style == 5:
            q = q[:start] + enc("\n\nResponse\n")
        # Calibrate against both clean paragraph endings and interrupted text.
        context = article if index % 5 else article[:-53]
        for immediate, seq in enumerate((context, article + q)):
            _, kv, queries = f.prefill(model, torch.tensor([seq], device="cuda"), 1)
            rows.append((style, immediate, signature(kv, queries).cpu()))
            del kv, queries
        print("pair", index)
    folder = DATA / f.job
    folder.mkdir(exist_ok=True)
    torch.save(rows, folder / f"{f.shard}.pt")


def fit(x, y):
    center = x.mean(0)
    z = x - center
    rhs = y - y.mean()
    gram = z @ z.T
    reg = gram.diagonal().mean() * 0.3
    w = z.T @ torch.linalg.solve(gram + reg * torch.eye(len(gram)), rhs)
    return torch.cat([w, (y.mean() - center @ w).view(1)])


def report(job):
    rows = [
        r
        for i in range(16)
        for r in torch.load(DATA / job / f"{i}.pt", weights_only=True)
    ]
    x = torch.stack([r[-1] for r in rows])
    y = torch.tensor([r[1] for r in rows]).float()
    split = torch.arange(len(rows)) // 2 % 5 > 0
    reg = fit(x[split], y[split])
    pred = x[~split] @ reg[:-1] + reg[-1]
    info = {}
    for label in (0, 1):
        info[label] = torch.quantile(
            pred[y[~split] == label], torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0])
        ).tolist()
    print(info)
    torch.save(fit(x, y), DATA / job / "demand.pt")
    (HERE / "results" / f"{job}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report(sys.argv[2])
    else:
        run()
