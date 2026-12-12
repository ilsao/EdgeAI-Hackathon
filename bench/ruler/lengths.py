"""Report how removing demonstrations affects lengths without using any scores."""

import json
import re
import sys

import pyarrow.parquet as pq
from plan import LEAD
from protocol import HERE, SOURCE, parquet

sys.path.insert(0, str(HERE.parent))
from common import tokenizer

tok = tokenizer()
intro = tok.apply_chat_template(
    [{"role": "user", "content": "{DOC}"}],
    tokenize=False,
    enable_thinking=False,
    add_generation_prompt=True,
).split("{DOC}")[0]
rows = json.loads((HERE / "results/initial/plan.json").read_text())["rows"]
for b in SOURCE:
    table = pq.read_table(parquet(b), columns=["context", "task"])
    for r in rows:
        if r["bucket"] != b or r["task"] not in ("cwe", "vt"):
            continue
        context = table["context"][r["index"]].as_py().strip()
        heads = list(re.finditer(LEAD[r["task"]], context))
        assert len(heads) == 2
        body = context[heads[-1].end() :].strip()
        assert "Question:" not in body and "Answer:" not in body
        cut = len(tok.encode(intro + body, add_special_tokens=False))
        print(r["id"], r["task"], r["cut"], cut, "short" if cut < 4096 else "ok")
