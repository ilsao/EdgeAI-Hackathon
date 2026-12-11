"""Cross-check grouped PuzzleKV pages against independent per-layer encodes."""
import torch
from d2o_check import load
from papers_check import wire


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    codec = load("razor_puzzlekv").KVCompressor(None, None)
    reference = load("puzzlekv").KVCompressor(None, None)
    assert codec.heads == load("razor").KVCompressor(None, None).heads
    assert codec.ranks == reference.ranks and codec.page == reference.page
    layers = 5
    for n in (24, 96, 4004, 4129):
        inputs = [tuple(torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
                        for _ in range(2)) for _ in range(layers)]
        restored = wire(codec, inputs, [])
        end = n - codec.recent(n)
        for layer, (pair, result) in enumerate(zip(inputs, restored, strict=True)):
            for retrieval in set(codec.heads[layer]):
                compact = not retrieval and end > 4
                retained = pair
                if compact:
                    retained = tuple(torch.cat((x[:, :, :4], x[:, :, 4:end].float().mean(2, keepdim=True).bfloat16(),
                                                x[:, :, end:]), dim=2) for x in pair)
                expected, = reference.decompress(reference.compress([retained], [], {}))
                heads = [i for i, flag in enumerate(codec.heads[layer]) if flag == retrieval]
                for actual, gold in zip(result, expected, strict=True):
                    if compact:
                        gold = torch.cat((gold[:, :, :4], gold[:, :, 4:5].expand(-1, -1, end-4, -1),
                                          gold[:, :, 5:]), dim=2)
                    torch.testing.assert_close(actual[:, heads], gold[:, heads], rtol=0, atol=0)
    print("Passed independent per-head PuzzleKV reconstruction and Razor compensation.", flush=True)


if __name__ == "__main__":
    main()
