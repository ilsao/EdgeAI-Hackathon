"""Weight shared activation reconstruction by replay saliency, locally for each token."""

import sys
from pathlib import Path
from types import MethodType

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "latent"))
from pair import rotary
from residual import predicted


def encode(obj, kv, scores, strength):
    n = scores.size(-1)
    pos = torch.arange(n, device="cuda")
    log = scores.clamp_min(1.0e-10).log()
    avg = log[:, :, 4:-4].mean(-1, True)
    relative = log - avg
    # A bounded diagonal metric W for the normal equations A^T W A z = A^T W x.
    w = (relative * 0.5).tanh()
    w = 1 + strength * w
    w = w.repeat(1, 2, 1).bfloat16()
    base = []
    reduced = torch.zeros(n, obj.dim, device="cuda")
    for i, (k, v) in enumerate(kv):
        x = (
            torch.cat((rotary(k[0], pos, True), v[0].float()))
            - obj.params["mean"][i, :, None]
        )
        y = (x @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
        mat = y.transpose(0, 1).reshape(n, -1).bfloat16()
        base.append(mat)
        reduced += (mat @ obj.params["map"][i]).float()
    for _ in range(3):
        current = reduced.bfloat16()
        update = torch.zeros_like(reduced)
        for i, x in enumerate(base):
            a = obj.params["map"][i]
            error = (x - current @ a.T).view(n, 16, 128) * w[i].T[:, :, None]
            update += (error.flatten(1) @ a).float()
        reduced.add_(update, alpha=0.82)
    proj = (reduced / obj.params["sigma"]).view(n, -1, 64)
    step = (proj.abs().amax(-1).clamp_min(1.0e-7) / 7).half()
    code = (proj / step[:, :, None]).round().clamp(-7, 7).byte() + 7
    code = code.flatten(1)
    return (code[:, ::2] + 16 * code[:, 1::2]).cpu(), step.cpu()


def attach(obj, strength):
    @torch.inference_mode()
    def compress(self, kv, queries, info):
        scores = self.importance(kv, queries, info)
        side = encode(self, kv, scores, strength)
        residual = []
        for i, pred in enumerate(predicted(self, side)):
            pair = []
            for x, recon in zip(kv[i], pred):
                y = x.clone()
                y[0, :, 4:-4] = (x[0, :, 4:-4].float() - recon[:, 4:-4]).bfloat16()
                pair.append(y)
            residual.append(pair)
        counts, edge, step, mask, kc, vc, kg, vg = self.pack(
            residual, scores, self.ratio
        )

        def shrink(g):
            return (10 * (g.float() / 88).log2()).round().clamp(0, 15).byte()

        return (counts, edge, step, mask, kc, vc, 16 * shrink(kg) + shrink(vg)), side

    obj.compress = MethodType(compress, obj)
