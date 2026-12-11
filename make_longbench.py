"""從 LongBench v1 建立本地評測測資（jsonl），涵蓋全部 21 個子任務。

每個子任務依官方 prompt 模板組出 prompt，以 tokenizer 計算長度，只保留 4k–16k tokens 的題目，
再隨機抽取指定題數。輸出格式（每行）：
  {"id": ..., "task": ..., "prompt": ..., "answers": [...], "max_new_tokens": ...}

資料來源：HF 上的 zai-org/LongBench（data.zip）。第一次執行會下載並快取，需要外網。
prompt 模板與各任務 max_new_tokens 取自 LongBench 官方 config，存放於 longbench_config.json。

用法：python make_longbench.py --out longbench.jsonl --model /path/to/Qwen3-8B [--per-task 5] [--seed 0]
"""
import argparse
import json
import os
import random
import zipfile

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPO_ID = "zai-org/LongBench"
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "longbench_config.json")
TASKS = [
    "narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh", "hotpotqa", "2wikimqa",
    "musique", "dureader", "gov_report", "qmsum", "multi_news", "vcsum", "trec", "triviaqa",
    "samsum", "lsht", "passage_count", "passage_retrieval_en", "passage_retrieval_zh",
    "lcc", "repobench-p",
]


def load_task_rows(zf, task):
    names = [n for n in zf.namelist() if n == f"{task}.jsonl" or n.endswith(f"/{task}.jsonl")]
    if not names:
        raise FileNotFoundError(f"data.zip 中找不到 {task}.jsonl")
    with zf.open(names[0]) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", required=True, help="用於計算 token 長度的 tokenizer（本地路徑或 repo ID）")
    parser.add_argument("--per-task", type=int, default=5)
    parser.add_argument("--min-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-zip", default=None, help="已下載的 data.zip 路徑；未指定則自動下載")
    args = parser.parse_args()

    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    zip_path = args.data_zip or hf_hub_download(REPO_ID, "data.zip", repo_type="dataset")
    tok = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(args.seed)

    with zipfile.ZipFile(zip_path) as zf, open(args.out, "w", encoding="utf-8") as out_f:
        for task in TASKS:
            candidates = []
            for row in load_task_rows(zf, task):
                prompt = cfg["prompts"][task].format(context=row["context"], input=row["input"])
                n_tokens = len(tok(prompt, add_special_tokens=False).input_ids)
                if args.min_tokens <= n_tokens <= args.max_tokens:
                    candidates.append((row, prompt))
            chosen = rng.sample(candidates, min(args.per_task, len(candidates)))
            print(f"{task}: 符合長度的候選 {len(candidates)} 題，抽取 {len(chosen)} 題")
            for row, prompt in chosen:
                item = {
                    "id": f"{task}-{row['_id']}",
                    "task": task,
                    "prompt": prompt,
                    "answers": row["answers"],
                    "max_new_tokens": cfg["maxlen"][task],
                }
                out_f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
