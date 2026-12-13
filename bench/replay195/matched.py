"""Use inference SDPA for the forward pass. Recompute differentiably with math SDPA."""

import sys

import head_dev
import torch
from transformers import DynamicCache


@torch.inference_mode(False)
def gradient_layers(model, trial, qs, std, step, objective):
    # Checkpoint the inputs, then release each layer's graph during reverse traversal.
    tokens, pos, mask, keep, cache_pos = [v.clone() for v in qs]
    scale = std.clone()
    delta = step.clone()
    core = model.model

    def compute(i, h, d):
        k, v = trial[i][:2]
        cache.layers[i].keys = k
        x = v[:, :, 4:-4] + (d * scale[i]).bfloat16()[None, :, None]
        cache.layers[i].values = torch.cat((v[:, :, :4], x, v[:, :, -4:]), dim=2)
        out = core.layers[i](
            h,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_pos,
            position_embeddings=rot,
        )
        cache.layers[i].keys = k
        cache.layers[i].values = v
        return out

    with torch.no_grad():
        cache = DynamicCache.from_legacy_cache([p[:2] for p in trial])
        h = core.embed_tokens(tokens)
        rot = core.rotary_emb(h, pos)
        states = []
        for i in range(len(trial)):
            states.append(h)
            h = compute(i, h, delta[i])
    # Recompute only for differentiation with a deterministic attention kernel.
    # Store the states produced by the same backend as regular forward passes.
    with (
        torch.enable_grad(),
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
    ):
        h = h.detach().requires_grad_(True)
        y = model.lm_head(core.norm(h)[0, keep]).float().log_softmax(-1)
        loss = objective(y)
        grad = torch.autograd.grad(loss, h)[0]
        saved = loss.detach()
        del h, y, loss
        grads = torch.empty_like(delta)
        for i in range(len(states) - 1, -1, -1):
            h = states.pop().detach().requires_grad_(True)
            d = delta[i].detach().requires_grad_(True)
            out = compute(i, h, d)
            grad, dd = torch.autograd.grad(out, (h, d), grad)
            grads[i] = dd
            del out, h, d
    return grads, saved


if __name__ == "__main__":
    if len(sys.argv) == 1:
        head_dev.gradient_layers = gradient_layers
        head_dev.evaluate("matched", 15)
    else:
        head_dev.summarize("matched", sys.argv[1])
