"""Fit a single shared activation subspace, without model weights or benchmark access."""

import torch
from fit import out, root


@torch.no_grad()
def run():
    torch.manual_seed(351294)
    states = [
        torch.load(root / "transfer" / d / f"{i}.pt", weights_only=True, mmap=True)
        for d in ("1016884", "1017008")
        for i in range(16)
    ]

    def load(k):
        return (
            torch.load(root / "latent" / "1017599" / (k + ".pt"), weights_only=True)
            .cuda()
            .float()
        )

    basis, mean = load("basis"), load("mean")
    height = sum(t.size(2) for t, _ in states)
    x = torch.empty(height, 36, 16, 128, device="cuda", dtype=torch.bfloat16)
    scale = torch.empty_like(mean)
    for i in range(36):
        a = torch.cat([t[i] for t, _ in states], 1).cuda().float()
        y = (a - mean[i, :, None]) @ basis[i]
        rms = y.square().mean(1).clamp_min(1e-12).sqrt()
        channel = rms**0.30
        head = (y / channel[:, None]).square().mean((1, 2)).sqrt().clamp_min(1e-6)
        scale[i] = head[:, None] * channel
        x[:, i] = (y / scale[i, :, None]).transpose(0, 1)
    x = x.flatten(1)
    q = torch.randn(x.size(1), 640, device="cuda")
    for _ in range(7):
        q = torch.linalg.qr(q, mode="reduced")[0].bfloat16()
        proj = x @ q
        print("retained", proj.float().square().mean().item() * q.size(1) / x.size(1))
        q = (x.T @ proj).float()
    q = torch.linalg.qr(q, mode="reduced")[0]
    proj = (x @ q.bfloat16()).float()
    eig, p = torch.linalg.eigh(proj.T @ proj / height)
    sigma = eig.flip(0)[:512].sqrt()
    mat = (q @ p.flip(1)[:, :512]).view(36, 16, 128, 512)
    # Share the same 8-bit matrix between analysis and synthesis.
    step = mat.abs().amax(2, keepdim=True).clamp_min(1e-8) / 127
    quant = (mat / step).round().clamp(-127, 127).to(torch.int8)
    print(
        "spectrum",
        sigma[::32].tolist(),
        (sigma.square().cumsum(0)[127::128] / x.size(1)).tolist(),
    )
    result = {
        "axis": quant.cpu(),
        "step": step.half().cpu(),
        "sigma": sigma.cpu(),
        "rms": scale.cpu(),
    }
    torch.save(result, out / "projection.pt")


if __name__ == "__main__":
    run()
