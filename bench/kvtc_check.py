"""Export the frozen submissions and verify independent round trips before benchmarking."""
import io
import shutil
from pathlib import Path

import torch

from common import ROOT, WORK
from evaluate import codec

ARMS = ("kvtc_1","kvtc_2","kvtc_4","kvtc_kitty","kvtc_mix")
SUBMISSIONS = ROOT / "diagnostic_submissions"


@torch.inference_mode()
def main():
    complete = torch.load(WORK/"kvtc/calibration.pt", weights_only=True)
    template = SUBMISSIONS/ARMS[0]/"compress.py"
    torch.manual_seed(2026)
    for arm in ARMS:
        dest = SUBMISSIONS/arm
        dest.mkdir(exist_ok=True)
        if arm != ARMS[0]:
            shutil.copyfile(template, dest/"compress.py")
        kind = arm.split("_")[1]
        params = {k:v for k,v in complete.items() if k != "layouts"}
        params["method"] = "dp" if kind.isdigit() else kind
        if kind.isdigit():
            layout = complete["layouts"][int(kind)]
            for layer in layout:
                for head in layer:
                    assert [i for s,w,b in head for i in range(s,s+w)] == list(range(128))
                    assert sum(w*b+(32 if b else 0) for _,w,b in head) <= 128*int(kind)
            params["layout"] = layout
        torch.save(params,dest/"assets.pt")
        assert (dest/"assets.pt").stat().st_size <= 100*1024**2
        assert (dest/"compress.py").stat().st_size <= 1024**2
        obj = codec(dest/"compress.py",1,None,None)
        reader = codec(dest/"compress.py",1,None,None)
        # Test byte packing on arbitrary codes, including partial final bytes.
        helpers = type(obj).compress.__wrapped__.__globals__
        for bits in (1,2,4,8):
            vals = torch.randint(0,1<<bits,(11,7),device="cuda",dtype=torch.uint8)
            row = torch.cat((helpers["as_bytes"](torch.zeros(11,device="cuda",dtype=torch.float16)),
                             helpers["as_bytes"](torch.ones(11,device="cuda",dtype=torch.float16)),
                             helpers["pack"](vals,bits)))
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(2) as pool:
                decoded = helpers["inflate"](helpers["deflate"](row,pool),pool,"cuda")
            assert torch.equal(row,decoded)
            assert torch.equal(vals.float(),helpers["Reader"](decoded).quant(11,7,bits))
        for n in (1,132,133,197,16384):
            # A single layer suffices for boundary/16K checks; real samples check all 36.
            real = [(torch.randn(1,8,n,128,device="cuda",dtype=torch.bfloat16),
                     torch.randn(1,8,n,128,device="cuda",dtype=torch.bfloat16))]
            q = [torch.randn(1,32,min(n,32),128,device="cuda",dtype=torch.bfloat16)]
            buf = io.BytesIO()
            torch.save(obj.compress(real,q,{}),buf)
            buf.seek(0)
            restored = reader.decompress(torch.load(buf,weights_only=True))
            for a,b in zip(real[0],restored[0],strict=True):
                assert a.shape==b.shape and b.isfinite().all()
                assert torch.equal(a[:,:,:4],b[:,:,:4]) and torch.equal(a[:,:,-128:],b[:,:,-128:])
        print("passed",arm,flush=True)


if __name__ == "__main__":
    main()
