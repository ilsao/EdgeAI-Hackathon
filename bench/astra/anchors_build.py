"""Build asp_anchors from asp_batch without changing the replay or decoder.

Ablate all structural priors with anchor_fraction=0, anchor_bytes=0.
The encoder never reads the delayed suffix. Structural cues use only length,
line boundaries, punctuation and repeated token prefixes. No task phrases,
dataset identifiers, answer labels or external text are needed.
"""
from hashlib import sha256
from pathlib import Path

from build import materialize, swap


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "highrate/submissions/asp_batch"
EXPECTED = {
    "compress.py": "f7b40f7559d29027d2dcd852b26047da4332fdc8eb6a866576060192f948becb",
    "assets.pt": "73b92cf184354be055280a8af7b0b9ebbc91e6e15999260a2e2f6ec4666f1e26",
}


METADATA = r'''
        # The token vocabulary is fixed per tokenizer. Byte-level BPE marks
        # newlines with U+010A, while some tokenizers expose literal LF.
        flags = []
        for token in vocab:
            s = (token or "").replace("\u010a", "\n").replace("\u0120", " ")
            line = min(2, s.count("\n"))
            quoted = any(x in s for x in ('"', chr(96), "“", "”", "«", "»", "「", "」"))
            separator = any(x in s for x in (":", "：", "=", "→"))
            flags.append((line, quoted, separator))
        self.structure_flags = np.asarray(flags, dtype=np.uint8)
'''


METHODS = r'''
    # Zero fraction is the unmodified asp_batch allocation. A positive
    # fraction caps the number of new PQ reservations across all heads.
    anchor_fraction = 0.045
    lead_gain = 3.0
    quote_gain = 1.5
    header_gain = 1.5
    example_gain = 1.5
    probe_gain = 0.65
    floor_gain = 0.35
    prefix_max = 160
    header_max = 24
    probe_width = 8
    # Optional absolute INT4 budget, in bytes per original position.
    anchor_bytes = 0.0

    def anchor_roles(self, ids):
        """Estimate the structural role of a position without any word lists."""
        token = ids.reshape(-1).cpu().numpy()
        n = len(token)
        flags = self.structure_flags[token.clip(0, len(self.structure_flags) - 1)]
        newline, quote, sep = flags.T
        ends = np.flatnonzero(newline) + 1
        if len(ends) == 0 or ends[-1] != n:
            ends = np.append(ends, n)
        starts = np.r_[0, ends[:-1]]
        lengths = ends - starts
        prior = np.zeros(n, dtype=np.float32)
        cap = min(n, max(8, int(self.prefix_max)))

        # A short role marker at the beginning of a chat should not be
        # mistaken for the entire introduction. Prefer a paragraph break.
        breaks = ends[(ends >= 8) & (ends <= cap)]
        double = breaks[newline[breaks - 1] > 1]
        if len(double):
            stop = int(double[0])
            confidence = 1.0
        elif len(breaks):
            stop = int(breaks[0])
            confidence = 0.8
        else:
            stop = min(cap, 48)
            confidence = 0.35
        prior[:stop] = confidence * self.lead_gain
        # Keep a short transition into the first new line or subject.
        prior[stop:stop + 4] = 0.55 * confidence * self.lead_gain
        if self.quote_gain:
            # The contents of short delimited spans may specify output
            # formatting. Match adjacent delimiters only within the lead.
            marks = np.flatnonzero(quote[:stop])
            for left, right in zip(marks[::2], marks[1::2]):
                if right - left <= 18:
                    prior[left:right + 1] += confidence * self.quote_gain

        # A short heading followed by a substantially longer block, or a
        # short field name followed by punctuation within a longer line.
        headers = np.zeros(n, dtype=np.float32)
        if self.header_gain:
            after = np.r_[lengths[1:], 0]
            short = (lengths <= self.header_max) & (lengths >= 2)
            heading = short & ((after >= np.maximum(20, 2 * lengths)) | (newline[ends - 1] > 1))
            for j in np.flatnonzero(heading):
                headers[starts[j]:ends[j] + 1] = 1.0
            bound = min(8, int(self.header_max))
            for j in np.flatnonzero(lengths >= 6):
                a = starts[j]
                marks = np.flatnonzero(sep[a:min(a + bound, ends[j])])
                if len(marks) and marks[0] > 0:
                    headers[a:a + int(marks[0]) + 2] = 0.8

        examples = np.zeros(n, dtype=np.float32)
        if self.example_gain:
            # Repeated short line prefixes suggest recurring roles. The
            # material after a delimiter can be more useful than the label.
            valid = np.flatnonzero((lengths >= 3) & (lengths <= 96))
            counts = {}
            for j in valid:
                a = starts[j]
                pair = (int(token[a]), int(token[a + 1]))
                counts[pair] = counts.get(pair, 0) + 1
            for j in valid:
                a, b = starts[j], ends[j]
                repeats = counts[(int(token[a]), int(token[a + 1]))]
                if repeats < 2:
                    continue
                boundary = np.flatnonzero(sep[a:min(a + 10, b)])
                role = 1.0 if len(boundary) else 0.45
                if len(boundary):
                    point = a + int(boundary[0])
                    examples[point:min(b, point + 7)] = role
                examples[max(a, b - 5):b] = role
                if b - a <= 18:
                    examples[a:b] = np.maximum(examples[a:b], 0.75 * role)

        # Downweight common layouts such as a long stream of short rows.
        # Overlapping roles share one budget rather than adding blindly.
        local = np.maximum(self.header_gain * headers, self.example_gain * examples)
        local *= min(1.0, (0.08 * n / max(1, np.count_nonzero(local))) ** 0.5)
        prior = np.maximum(prior, local)
        prior[:4] = prior[-4:] = 0
        return torch.from_numpy(prior).to(ids.device)

    def anchor_priority(self, kv, queries, ids):
        if self.anchor_fraction <= 0 and self.anchor_bytes <= 0:
            return None
        role = self.anchor_roles(ids)
        if self.probe_gain == 0 or not self.probe_width:
            return role[None, None]
        # Use the full causal denominator, including sinks and recent rows.
        # A head that consults a structural position during the prefix gets
        # a stronger prior there. No additional model execution is needed.
        n = len(role)
        out = []
        for (k, _), q in zip(kv, queries):
            width = min(q.size(2), n, int(self.probe_width))
            x = q[0, :, -width:].reshape(8, 4 * width, 128)
            logits = (x @ k[0].transpose(1, 2)).float().mul_(128 ** -0.5)
            future = torch.arange(width, device=x.device)
            logits[:, :, -width:].masked_fill_(
                future[None] > future.repeat(4)[:, None], -torch.inf
            )
            prob = logits.softmax(-1).amax(1)
            # Bounded lift, with half magnitude for a peak probability of 4/n.
            lift = prob / (prob + 4.0 / n)
            out.append(role * (1.0 + self.probe_gain * (2 * lift - 1)).clamp_min(0.1))
        return torch.stack(out)

    def protect(self, rank, bonus, rows):
        """Improve structural coverage within a fixed total number of rows.

        For each row r, the new score is r + b*(r + f*mean_head).
        Only the highest floor(q*R) bids below the original cutoff
        may enter the R-row allocation. Head-, token- and future-query
        priorities therefore compete with the document body at the same price.
        """
        if bonus is None or self.anchor_fraction <= 0:
            return rank
        count = min(rows, int(rows * self.anchor_fraction))
        if count < 1:
            return rank
        cut = rank.flatten().topk(rows, sorted=True).values[-1]
        head = rank.clamp_min(0).mean(-1, True)
        enhanced = rank + bonus * (rank + self.floor_gain * head)
        below = (rank >= 0) & (rank < cut) & (enhanced > cut)
        bids = torch.where(below, enhanced, -1.0)
        accepted = bids.flatten().topk(count, sorted=False).indices
        result = torch.where(rank >= cut, enhanced, rank)
        result.view(-1)[accepted] = torch.maximum(
            result.flatten()[accepted], bids.flatten()[accepted]
        )
        return result
'''


def program():
    for name, digest in EXPECTED.items():
        if sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unrecognized asp_batch {name}")
    raw = (SOURCE / "compress.py").read_text()
    raw = swap(raw, "Parallel rANS and reuse of sparse rows.", "Budgeted protection of prefix structure.")
    line = "        self.tclass = torch.tensor(cls, dtype=torch.uint8)"
    raw = swap(raw, line, line + METADATA)
    raw = swap(raw, "    repeat_mix = 1.0", METHODS + "\n    repeat_mix = 1.0")
    raw = swap(raw,
        "        core = self.allocate(\n            kv, scores, side, residual, scores.clone(), 0, 0, tight, ids, groups",
        "        bonus = self.anchor_priority(kv, queries, ids)\n"
        "        core = self.allocate(\n"
        "            kv, scores, side, residual, scores.clone(), 0, 0, tight, ids, groups, bonus")
    raw = swap(raw, "stats, budget, weight, tight, ids, groups):",
               "stats, budget, weight, tight, ids, groups, bonus):")
    before = """        count = max(1, int(n * budget / 148))
        picked, extra = self.detail(kv, stats * boost, count)"""
    after = """        count = max(1, int(n * self.anchor_bytes / 148))
        detail_score = stats * boost
        if bonus is not None and self.anchor_bytes > 0:
            # Never spend an absolute INT4 slot outside structural rows.
            eligible = (bonus > 0).expand_as(scores)
            available = int(eligible.sum())
            count = max(1, min(count, available))
            if available:
                detail_score = torch.where(eligible, detail_score * bonus, -1.0)
        picked, extra = self.detail(kv, detail_score, count)"""
    raw = swap(raw, before, after)
    line = "        rank = share_budget(rank, groups, self.repeat_discount)"
    raw = swap(raw, line, line + "\n        rank = self.protect(rank, bonus, rows)")
    return raw


if __name__ == "__main__":
    materialize("asp_anchors", program(), SOURCE / "assets.pt")

