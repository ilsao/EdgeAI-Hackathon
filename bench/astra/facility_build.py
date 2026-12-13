"""Build a sparse facility-location allocator for the nonlocal KV decoder."""

import hashlib
from pathlib import Path

from build import materialize, swap

SOURCE = Path(__file__).resolve().parents[2] / "highrate/submissions/asp_quick"
SOURCE_SHA = "139d36c6cc4f9906296eed0b1939021991575059625e6fc51c43cb9efc16c674"
ASSET_SHA = "73b92cf184354be055280a8af7b0b9ebbc91e6e15999260a2e2f6ec4666f1e26"


OPTIONS = '''
    # Donor graph and marginal gains are encoder-only. No graph data,
    # residual statistics or neighbor assignments are sent to the decoder.
    facility_mode = "pivot"
    facility_neighbors = 8
    facility_steps = 4
    facility_strength = 0.90
    facility_power = 2.0
    facility_key = 0.65
    facility_margin = 0.04
    facility_dim = 64
    facility_actual = True
    facility_legacy = 0.0
    facility_stride = 4
    facility_trace = False
'''


HELPERS = '''

def facility_graph(obj, rank, side, rows):
    """Approximate the decoder's available contexts before assigning rows."""
    n = rank.size(-1)
    # Estimate each token's role using the unadjusted replay ordering.
    # The final PQ mask does not exist yet. The neighbors are recomputed
    # on the final reconstruction by the ordinary nonlocal decoder.
    center = torch.zeros_like(rank, dtype=torch.bool)
    center.view(-1)[rank.flatten().topk(rows, sorted=False).indices] = True
    index, similarity = nearby_contexts(obj, side, center)
    k = min(index.size(1), max(2, obj.facility_neighbors))
    sim, offset = similarity.topk(k, dim=1)
    index = index.gather(1, offset)
    # A weak latent match is unlikely to be used by the decoder even
    # when one head happens to have a high residual dot product.
    trust = ((sim - obj.min_similarity) / 0.44).clamp(0, 1)
    trust = (0.35 + 0.65*trust) * (sim >= obj.min_similarity)
    trust = trust * obj.facility_strength
    # Project both endpoints with the same fixed orthogonal cosine columns.
    # Width 128 evaluates the original full-dimensional dot products.
    dim = obj.facility_dim
    if 0 < dim < 128:
        u = torch.arange(128, device=rank.device, dtype=torch.float32)[:, None]
        v = (37*torch.arange(dim, device=rank.device) + 11) % 128
        projection = ((u + 0.5)*v*(3.141592653589793 / 128)).cos()
        projection[:, v == 0] *= 0.7071067811865476
    else:
        projection = None
    return index, tuple(x.contiguous() for x in index.unbind(1)), trust, projection


def facility_affinity(obj, graph, residual, key, key_residual, basis, pos):
    """Estimate the transferable fraction of calibrated K/V residual energy.

    If one positive scalar multiples donor j to reconstruct row i, the
    least-squares fraction of energy explained is max(0,cos(e_i,e_j))^2.
    Estimate the K and V fractions separately before averaging. Both keys
    are measured before RoPE, as in the decoder's actual transfer.
    """
    _, neighbors, trust, projection = graph
    if obj.facility_actual:
        # The direct PQ residual is defined against the full shared
        # prediction, whereas an omitted key retains 70 percent of it.
        # Correct the omitted-row residual using the actual prediction.
        shared_k = key[0].float() - key_residual[0].float()
        missing = rotary(shared_k, pos, True) @ basis[:8].float()
        residual[:8].add_(missing, alpha=1.0 - 0.1*obj.fill)
    if projection is not None:
        residual = residual @ projection
    unit = torch.nn.functional.normalize(residual, dim=-1, eps=1e-7).half()
    weights = []
    # Stream neighbor columns to avoid materializing [16, N, k, 128].
    for donor in neighbors:
        other = unit.index_select(1, donor)
        dot = (unit*other).sum(-1, dtype=torch.float32).clamp_(0, 1).square_()
        k, v = dot.chunk(2, dim=0)
        weights.append(obj.facility_key*k + (1.0-obj.facility_key)*v)
    return (torch.stack(weights, 2) * trust).clamp_(0, 0.95).half()


def facility_select(obj, rank, rows, index, affinity):
    """Use a non-duplicating proxy or refine the actual facility objective.

    The objective is sum_i w_i max_{j in S} a_ij with a_ii = 1.
    Parallel insertions can otherwise all claim the same demand, or
    simultaneous deletions can remove the entire set of similar donors.
    """
    score = rank.flatten(0, 1)
    eligible = score > 0
    initial = score.flatten().topk(rows, sorted=False)
    price = initial.values.min().clamp_min(1e-10)
    w = (score.clamp_min(0) / price).clamp_max(32).pow(obj.facility_power)
    w = w.nan_to_num(nan=0.0, posinf=1024.)
    affinity = affinity.nan_to_num(nan=0.0)
    original = torch.zeros_like(eligible)
    original.view(-1)[initial.indices] = True
    neighbors = index.flatten()[None].expand(len(w), -1)

    def vote():
        # Assign each customer to at most one stronger nearby supplier.
        # Only the transferable part of its own utility moves to that
        # supplier; total utility is conserved before applying the cutoff.
        other = w[:, index]
        choice = (affinity * other.sqrt()).masked_fill_(other <= w[:, :, None], -1)
        best, slot = choice.max(2)
        rho = affinity.gather(2, slot[:, :, None]).squeeze(2).float()
        donor = neighbors.view(len(w), *index.shape).gather(2, slot[:, :, None]).squeeze(2)
        # The cap affects only rows far above the selection threshold.
        delegated = (w.clamp_max(16) * rho).masked_fill_(best <= 0, 0)
        demand = (delegated * 4096).round_().int()
        received = torch.zeros_like(demand).scatter_add_(1, donor, demand)
        priority = w + (received - demand).float() / 4096
        priority.masked_fill_(~eligible, -1)
        result = torch.zeros_like(original)
        result.view(-1)[priority.flatten().topk(rows, sorted=False).indices] = True
        return result

    def cover(active):
        available = active[:, index]
        best, winner = (available * affinity).topk(2, dim=2, sorted=True)
        first, second = best.float().unbind(2)
        return first, second, winner[:, :, :1]

    def value(active, first):
        # Subtract the cost with all rows encoded before summing. The lost
        # energy avoids cancellation from the few largest replay scores.
        return -(w * (1-first)).masked_fill(active, 0).sum(1)

    def bids(active, state):
        first, second, winner = state
        # Insertion of j pays for max(a_ij - best_i, 0). Removal of a
        # current winner loses best_i - second_i. A coded destination
        # needs no donor and hence contributes no outgoing demand.
        delta = (affinity - first[:, :, None]).clamp_min_(0)
        delta.scatter_add_(2, winner, (first-second)[:, :, None])
        delta.mul_(w.masked_fill(active, 0)[:, :, None])
        # Fixed-point accumulation avoids reduction-order changes for
        # many-to-one edges. At most N distinct customers credit a donor.
        demand = (delta.clamp_max_(16) * 4096).round_().int().flatten(1)
        credit = torch.zeros_like(w, dtype=torch.int32).scatter_add_(1, neighbors, demand)
        return (w * (1 - first) + credit.float() / 4096).masked_fill_(~eligible, -1)

    mode = obj.facility_mode
    best = vote() if mode in ("pivot", "refine") else original
    if mode != "pivot":
        stripe = max(1, obj.facility_stride)
        token = torch.arange(score.size(1), device=w.device, dtype=torch.int64)
        # Spread contiguous repeats over several deterministic subsets.
        group = (((token * 1103515245 + 12345) >> 12) % stripe)[None, :]
        counts = best.sum(1, True)
        for step in range(obj.facility_steps):
            state = cover(best)
            before = value(best, state[0])
            marginal = bids(best, state)
            marginal.mul_(1.0 + obj.facility_margin * best)
            locked = group != (step % stripe)
            marginal.masked_fill_(locked & best, float("inf"))
            marginal.masked_fill_(locked & ~best, float("-inf"))
            if mode == "local":
                # Preserve head quotas and accept improvements independently.
                order = marginal.argsort(dim=1, descending=True)
                proposal = torch.zeros_like(best).scatter_(1, order, token[None] < counts)
            else:
                order = marginal.flatten().topk(rows, sorted=False).indices
                proposal = torch.zeros_like(best)
                proposal.view(-1)[order] = True
            first = cover(proposal)[0]
            delta = value(proposal, first) - before
            accept = delta[:, None] > 0 if mode == "local" else delta.sum() > 0
            best = torch.where(accept, proposal, best)
    if obj.facility_trace:
        initial_score = value(original, cover(original)[0]).sum()
        final_score = value(best, cover(best)[0]).sum()
        print("facility", mode, "rows", rows, "changed", int((best & ~original).sum()),
              "max affinity", float(affinity.amax()), "weight threshold", float(price),
              "loss reduction", float((final_score-initial_score)/(-initial_score).clamp_min(1e-9)))
    # Encode the selected set as a priority map for the existing packer.
    # The within-set score still determines ordering if the byte cap binds.
    priority = best.float() + 0.5*w/(1+w)
    return torch.where(eligible, priority, score).view_as(rank)
'''


def apply_facility(code):
    """Insert the allocator into an asp_nonlocal-compatible source string."""
    code = swap(code, "    repeat_discount = 0.9", "    repeat_discount = 0.9\n" + OPTIONS)
    code = swap(code, "    def encode_packet(self, kv, queries, info, tight):",
                """    def facility_active(self):
        return self.facility_mode in ("swap", "pivot", "local", "refine") and self.facility_strength > 0

    def encode_packet(self, kv, queries, info, tight):""")
    if "        groups = gram_groups(lexical_rows(ids))" in code:
        code = swap(code, "        groups = gram_groups(lexical_rows(ids))",
                    """        groups = None
        if self.facility_mode == "legacy" or self.facility_legacy:
            groups = gram_groups(lexical_rows(ids))""")
    else:
        code = swap(code, "        labels = lexical_rows(ids)\n        groups = gram_groups(labels)",
                    """        groups = None
        if self.facility_mode == "legacy" or self.facility_legacy:
            groups = gram_groups(lexical_rows(ids))""")
    code = swap(code, "        pos = torch.arange(n, device=stats.device)\n        for i, (k, v) in enumerate(residual):",
                """        pos = torch.arange(n, device=stats.device)
        graph = None
        if self.facility_active():
            graph = facility_graph(self, rank*boost, side, rows)
            affinity = []
        for i, (k, v) in enumerate(residual):""")
    code = swap(code, '            err = (r @ self.params["basis"][i].float()).norm(dim=-1)',
                '''            basis = self.params["basis"][i]
            projected = r @ basis.float()
            err = projected.norm(dim=-1)
            if graph is not None:
                affinity.append(facility_affinity(self, graph, projected, kv[i][0], k, basis, pos))''')
    code = swap(code, "        rank = share_budget(rank, groups, self.repeat_discount)",
                """        if self.facility_mode == "legacy":
            rank = share_budget(rank, groups, self.repeat_discount)
        elif graph is not None:
            if self.facility_legacy:
                rank = share_budget(rank, groups, self.facility_legacy)
            rank = facility_select(self, rank, rows, graph[0], torch.cat(affinity))
            del graph, affinity""")
    return code + HELPERS


def program():
    code = (SOURCE / "compress.py").read_bytes()
    if hashlib.sha256(code).hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected asp_quick source")
    if hashlib.sha256((SOURCE / "assets.pt").read_bytes()).hexdigest() != ASSET_SHA:
        raise ValueError("Unexpected asp_quick assets")
    return apply_facility(code.decode())


if __name__ == "__main__":
    materialize("asp_facility2", program(), SOURCE / "assets.pt")
