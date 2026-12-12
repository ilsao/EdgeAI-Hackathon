"""Split unseen fiction into independent notes and issue multiple styles of requests."""

import json
import os
import random

import torch


def prepare(p):
    tok = p.tokenizer()
    head, end = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("CONTENT")
    root = p.WORK / "broad" / os.getenv("DOC_JOB", "1018374")
    batches = [
        pair for j in range(16) for pair in json.loads((root / f"{j}.json").read_text())
    ]
    lengths = [4352, 7680, 11264, 15104]
    seed = int(os.getenv("TEST_SEED", "838716"))
    for i in p.examples:
        rng = random.Random(i + seed)
        language = i % 2
        sources = [t for j, t in batches if j % 12 == i % 12]
        random.Random(i % 12 + seed).shuffle(sources)
        count = lengths[(i // 12 + i) % 4]
        ids = tok.encode(head, add_special_tokens=False)
        full = tok.encode("\n\n".join(sources), add_special_tokens=False)
        start = sum(lengths[(j + i) % 4] for j in range(i // 12))
        if len(full) < start + count:
            start = max(0, len(full) - count)
        ids += full[start : start + count - len(ids)]
        assert len(ids) == count
        a = rng.randrange(120, count // 3)
        b = rng.randrange(count // 3, count * 2 // 3)
        c = rng.randrange(count * 2 // 3, count - 150)
        quote = tok.decode(ids[a : a + 20])
        quote2 = tok.decode(ids[b : b + 28])
        quote3 = tok.decode(ids[c : c + 19])
        prompts = [
            (
                "Explain the main ideas of these documents in two sentences.",
                "請用兩句話概括以上內容的重點。",
            ),
            (
                f"Why is the following excerpt important in its original context? Refer to two specific details.\n{quote2}",
                f"下面這段文字在原文中為何重要？請引用兩個具體細節。\n{quote2}",
            ),
            (
                f"Give a verbatim continuation of this fragment from the document. Answer with only the next 30 words.\n{quote}",
                f"找出這段引文接下來的原文。只回答緊接在後的三十個字。\n{quote}",
            ),
            (
                f"Copy the complete sentence containing this excerpt. Do not add commentary.\n{quote3}",
                f"請摘錄包含這一小段文字的完整句子，只輸出原句。\n{quote3}",
            ),
            (
                "Write down all proper nouns in their order of appearance in the first document.",
                "請列出第一篇文章提到的所有專有名詞，依照出現順序列出。",
            ),
            (
                f"Which theme connects the following two excerpts? Use one phrase only.\n{quote2}\n{quote3}",
                f"這兩段文字有何共同主題？只回答一個短語。\n{quote2}\n{quote3}",
            ),
        ]
        requests = [
            tok.encode("\n\n" + pair[language] + end, add_special_tokens=False)
            for pair in prompts
        ]
        assert all(4096 <= len(ids) < len(ids) + len(q) <= 16384 for q in requests)
        torch.save(torch.tensor(ids), p.tmp / f"prefix{i}")
        torch.save(requests, p.tmp / f"queries{i}")
        print("ready", i, count, len(full), start)
