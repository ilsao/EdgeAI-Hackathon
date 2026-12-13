"""Compare three first-token protocols on a common set of serialized packets.

Diagnostic only, with each task's original limit. Use a separate decoder
instance as in alternate.py. Independent processes are tested in prompt.py.
"""
from pathlib import Path
from unittest.mock import patch
from config import read,sha
import alternate
import prompt

def select_complete(task):
    # Only use the public regression set or the already exposed replication
    # set. Selection, plan hash and shuffle are identical to prompt.py.
    assert task["split"] in ("lb","replication")
    assert all(k not in task for k in ("start","stop","kinds","seed"))
    folder,digest,rows=prompt.selection(task)
    count,limit={"lb":(156,512),"replication":(600,32)}[task["split"]]
    assert len(rows)==count and max(r["limit"] for r in rows)==limit
    meta=dict(split=task["split"],plan=digest,selected=[r["id"] for r in rows],
              count=count,short_only=False,prompt_source=sha(Path(prompt.__file__)),
              adapter=sha(Path(__file__)),cap=limit)
    return folder,rows[task["part"]::task["parts"]],meta

def run(task,model,tok):
    assert not task["short_only"]
    assert task["names"]==["v13_r180","asp_zephyr","asp_keel"]
    assert task["locks"]=={n:read(Path(__file__).with_name("blind-lock.json"))[n]
                           for n in task["names"]}
    assert sha(alternate.HERE)==task["source_sha"]
    limit={"lb":512,"replication":32}[task["split"]]
    with patch.object(alternate,"WINDOWS",(limit,)), patch.object(alternate,"selection",select_complete):
        alternate.run(task,model,tok)
