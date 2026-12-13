"""Alternative calibration without labels from articles excluded from fixed tests."""
import hashlib
import random
import pyarrow.parquet as pq
from config import BENCH,WORK,read,sha

def articles(tok,part,seed):
    manifest=BENCH/"fusion200/training.json"
    assert sha(manifest)=="c5dcceb37a3e16b472657fdd0c406c5d868ca3114ae1f351ba9f365b1db25c96"
    panel=read(manifest)
    file=WORK/"fusion200/quality-train.parquet"
    assert sha(file)==panel["summary"]["source"]
    # Specify the text columns. Never read, serialize or optimize correctness labels.
    data=pq.read_table(file,columns=["article_id","article","question","question_unique_id","options"])
    fixed=read(BENCH/"fresh174/results/plan.json")["rows"]
    docs={d["body"] for d in fixed}
    qids={d["qid"] for d in fixed if d["task"]=="quality"}
    aids={d["doc"] for d in fixed if d["task"]=="quality"}
    rng=random.Random(seed+part*65537)
    left,right=tok.apply_chat_template([{"role":"user","content":"TEXT"}],tokenize=False,add_generation_prompt=True,enable_thinking=False).split("TEXT")
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    for row in panel["rows"]:
        if row["shard"]!=part:continue
        idx=row["queries"][0][0]
        text=data["article"][idx].as_py().strip()
        assert hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()==row["body"]
        assert row["body"] not in docs and hashlib.sha256(text.encode()).hexdigest() not in docs
        prefix=encode(left+text)
        assert len(prefix)==row["n"]
        questions=list(row["queries"])
        rng.shuffle(questions)
        prompts=[]
        for j,(i,*_) in enumerate(questions):
            assert data["question_unique_id"][i].as_py() not in qids
            assert "q"+str(data["article_id"][i].as_py()) not in aids
            q=data["question"][i].as_py().strip()
            options=data["options"][i].as_py()
            rng.shuffle(options)
            choices="\n".join(f"{l}. {item.strip()}" for l,item in zip("ABCD",options))
            if j%4==3:
                query=f"Answer briefly using evidence from the passage. {q}"
            elif j%4==2:
                query=f"Which option is best? {q}\n{choices}\nGive a concise explanation."
            else:
                query=f"{q}\n{choices}\n"+rng.choice(["Return one letter only.","Give only the answer, A, B, C or D.","Choose the best option."])
            prompts.append(encode("\n\n"+query+right))
        yield prefix,prompts
