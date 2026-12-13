# From https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lbmetrics.py
"""LongBench-v1 official per-task metrics (THUDM/LongBench metrics.py + eval.py), no
external packages: rouge-L (LCS F1 on whitespace tokens) and difflib in place of
fuzzywuzzy for code similarity.  score(task, pred, answers, all_classes) in [0, 1]."""

import difflib
import re
import string
from collections import Counter


def _norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred, gt):
    p, g = _norm(pred).split(), _norm(gt).split()
    c = sum((Counter(p) & Counter(g)).values())
    return 0.0 if c == 0 else 2 * c / (len(p) + len(g))


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred, gt):
    p, g = pred.lower().split(), gt.lower().split()
    c = _lcs(p, g)
    if c == 0:
        return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def classification(pred, gt, all_classes):
    m = [c for c in (all_classes or []) if c in pred]
    m = [t for t in m if not (t in gt and t != gt)]
    return 1.0 / len(m) if gt in m else 0.0


def retrieval(pred, gt):
    ids = re.findall(r"Paragraph (\d+)", gt)
    nums = re.findall(r"\d+", pred)
    if not ids or not nums:
        return 0.0
    return sum(n == ids[0] for n in nums) / len(nums)


def count(pred, gt):
    nums = re.findall(r"\d+", pred)
    return sum(n == str(gt) for n in nums) / len(nums) if nums else 0.0


def code_sim(pred, gt):
    line = ""
    for ln in pred.lstrip("\n").split("\n"):
        if "`" not in ln and "#" not in ln and "//" not in ln:
            line = ln
            break
    return difflib.SequenceMatcher(None, line, gt).ratio()


METRIC = {
    "narrativeqa": qa_f1,
    "qasper": qa_f1,
    "multifieldqa_en": qa_f1,
    "hotpotqa": qa_f1,
    "2wikimqa": qa_f1,
    "musique": qa_f1,
    "triviaqa": qa_f1,
    "gov_report": rouge_l,
    "qmsum": rouge_l,
    "multi_news": rouge_l,
    "samsum": rouge_l,
    "trec": classification,
    "passage_retrieval_en": retrieval,
    "passage_count": count,
    "lcc": code_sim,
    "repobench-p": code_sim,
}
FIRST_LINE = {"trec", "triviaqa", "samsum", "lsht"}


def score(task, pred, answers, all_classes=None):
    if task in FIRST_LINE:
        pred = pred.lstrip("\n").split("\n")[0]
    fn = METRIC[task]
    if fn is classification:
        return max(classification(pred, a, all_classes) for a in answers)
    return max(fn(pred, a) for a in answers)
