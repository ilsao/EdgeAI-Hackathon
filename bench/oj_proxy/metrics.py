"""Text-only OJ proxies. All references for one question are alternatives.

For a list-valued answer, render the entire required list as one reference.
Exact and contains use only strip and casefold. The latter deliberately tests
literal substrings, including short matches such as "2" in "12". Use the
stricter metrics to distinguish multiple-choice options and numeric answers.
"""

import math
import re
import string
import unicodedata
from collections import Counter

METRICS = ("exact", "contains", "normalized", "f1")
# Character-level overlap for scripts commonly written without word separators.
_CJK = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uac00-\ud7a3\uf900-\ufaff\U00020000-\U000323af]"
)
_NUMBER = re.compile(
    r"(?<!\w)[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:e[+-]?\d+)?%?(?!\w)"
)
_IN_WORD = re.compile(r"(?<=[^\W\d_])[.'’](?=[^\W\d_])")


def _words(text):
    # Join contractions and abbreviations. Other punctuation separates words.
    text = _IN_WORD.sub("", text)
    return "".join(
        " " if c in string.punctuation or unicodedata.category(c)[0] == "P" else c
        for c in text
    ).split()


def _tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    text = _CJK.sub(r" \g<0> ", text)
    tokens = []
    start = 0
    # Protect signs, decimal points and percentages from punctuation removal.
    for number in _NUMBER.finditer(text):
        tokens.extend(_words(text[start:number.start()]))
        tokens.append(number.group().replace(",", ""))
        start = number.end()
    tokens.extend(_words(text[start:]))
    # A terminal "A" or a list of option letters can be a multiple-choice answer.
    if all(len(w) == 1 and w.isascii() and w.isalpha() for w in tokens):
        return tokens
    return [
        w for i, w in enumerate(tokens)
        if i == len(tokens) - 1 or w not in {"a", "an", "the"}
    ]


def per_answer(text, refs):
    """Return the best score for each metric over nonempty reference strings."""
    if isinstance(refs, str):
        refs = [refs]
    gold = [ref.strip().casefold() for ref in refs if ref.strip()]
    if not gold:
        raise ValueError("A question needs at least one nonempty reference")
    pred = text.strip().casefold()
    tokens = _tokens(pred)
    counts = Counter(tokens)
    normalized = 0
    f1 = 0.0
    for ref in gold:
        target = _tokens(ref)
        # Punctuation-only answers must agree literally. Empty predictions fail.
        if not target:
            if pred == ref:
                normalized, f1 = 1, 1.0
            continue
        normalized = max(normalized, int(tokens == target))
        hits = (counts & Counter(target)).total()
        f1 = max(f1, 2 * hits / (len(tokens) + len(target)))
    return {
        "exact": int(pred in gold),
        "contains": int(any(ref in pred for ref in gold)),
        "normalized": normalized,
        "f1": f1,
    }


def agreement(text, bf16):
    """Raw decoded text equality, including case and whitespace."""
    return int(text == bf16)


def _summary(base, candidate):
    bf16 = math.fsum(base)
    score = math.fsum(candidate)
    correct = base.count(1)
    retained = sum(a == b == 1 for a, b in zip(base, candidate, strict=True))
    return {
        "bf16": bf16,
        "score": score,
        "performance": 100 * score / bf16 if bf16 else None,
        "bf16_correct": correct,
        "correct": candidate.count(1),
        "retained": retained,
        "retention": 100 * retained / correct if correct else None,
        "losses": sum(a > b for a, b in zip(base, candidate, strict=True)),
        "gains": sum(a < b for a, b in zip(base, candidate, strict=True)),
    }


def aggregate(rows):
    """Summarize matched answers, using each question once for every version.

    Each row has bf16 scores and a versions mapping of names to scores with
    agreement flags. Agreement is a fraction. Performance and retention are
    percentages, or None for zero denominators. Retention tracks perfect items
    even for F1. Gains and losses count any increase and decrease respectively.
    """
    rows = list(rows)
    if not rows:
        return {}
    names = rows[0]["versions"].keys()
    for row in rows:
        if row["versions"].keys() != names:
            raise ValueError("Every question must have scores for the same versions")
        for scores in (row["bf16"], *row["versions"].values()):
            binary = all(scores[k] in (0, 1) for k in METRICS[:-1])
            if not binary or not 0 <= scores["f1"] <= 1:
                raise ValueError("Invalid per-answer score")
        if any(scores["agreement"] not in (0, 1) for scores in row["versions"].values()):
            raise ValueError("Invalid raw agreement flag")

    output = {}
    for name in names:
        version = [r["versions"][name] for r in rows]
        matches = sum(v["agreement"] for v in version)
        result = {
            "n": len(rows),
            "agreement": matches / len(rows),
            "agreement_count": matches,
        }
        for key in METRICS:
            result[key] = _summary(
                [r["bf16"][key] for r in rows], [v[key] for v in version]
            )
        output[name] = result
    return output
