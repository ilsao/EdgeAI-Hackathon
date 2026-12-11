"""Check low-rank orientations, page boundaries, retrieval masks and compensation."""
import io
import torch
from d2o_check import load


def wire(obj,kv,queries):
    buf=io.BytesIO()
    torch.save(obj.compress(kv,queries,{}),buf)
    assert buf.tell()<=2*sum(t.nbytes for pair in kv for t in pair)
    buf.seek(0)
    return type(obj)(None,None).decompress(torch.load(buf,weights_only=True))


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    for n in (11,64,95,96,103):
        k,v=[torch.randn(1,8,n,128,device="cuda",dtype=torch.bfloat16) for _ in range(2)]
        obj=load("puzzlekv").KVCompressor(None,None)
        (dk,dv),=wire(obj,[(k,v)],[])
        start,end=obj.split(n)
        for dense,rec,r in zip((k,v),(dk,dv),obj.ranks,strict=True):
            assert torch.equal(dense[:,:,:start],rec[:,:,:start]) and torch.equal(dense[:,:,end:],rec[:,:,end:])
            if end>start:
                page=dense[0,0,start:start+32].float()
                u,s,h=torch.linalg.svd(page,full_matrices=False)
                optimal=(s[r:]**2).sum()
                err=(page-rec[0,0,start:start+32].float()).square().sum()
                assert err<=optimal*1.002
    obj=load("xkv").KVCompressor(None,None)
    n=183
    obj.ranks=(12,18)
    a=torch.randn(n,8,device="cuda")
    kv=[]
    for _ in range(4):
        k,v=[(a@torch.randn(8,1024,device="cuda")).reshape(n,8,128).transpose(0,1) for _ in range(2)]
        from_k=type(obj).trig.__globals__["rotate"](k,obj.trig(n))
        kv.append((from_k[None].bfloat16(),v[None].bfloat16()))
    restored=wire(obj,kv,[])
    for orig,rec in zip(kv,restored,strict=True):
        for a,b in zip(orig,rec,strict=True):
            assert (a.float()-b.float()).norm()/a.float().norm()<0.012
    for name in ("razor","razor_kitty"):
        obj=load(name).KVCompressor(None,None)
        for n in (24,4067):
            # Exercise retrieval and non-retrieval heads even in the one-layer fixture.
            layer=next(i for i,heads in enumerate(obj.heads) if any(heads) and not all(heads))
            kv=[tuple(torch.randn(1,8,n,128,device="cuda",dtype=torch.bfloat16) for _ in range(2))
                for _ in range(layer+1)]
            q=[None]*len(kv)
            out=wire(obj,kv,q)
            assert len(out)==len(kv)
            for h,retrieval in enumerate(obj.heads[layer]):
                for kind in (0,1):
                    x=kv[layer][kind][0,h]
                    y=out[layer][kind][0,h]
                    assert x.shape==y.shape and y.isfinite().all()
                    end=n-obj.recent(n)
                    if name=="razor":
                        if retrieval or end<=4:
                            assert torch.equal(y,x)
                        else:
                            avg=x[4:end].float().mean(0).bfloat16()
                            assert torch.equal(y[:4],x[:4]) and torch.equal(y[end:],x[end:])
                            assert torch.all(y[4:end]==avg)
                    if not retrieval and end>4:
                        assert torch.all(y[4:end]==y[4])
                    if name=="razor_kitty":
                        assert torch.equal(x[-8:],y[-8:])
            # Standard attention over copies equals log(m) on one compensation logit.
            if n>4004:
                h=obj.heads[layer].index(False)
                k,v=(t[0,h].float() for t in out[layer])
                query=torch.randn(128,device="cuda")/128**.5
                dense=(k@query).softmax(0)@v
                logits=torch.cat((k[:5],k[end:]))@query
                logits[4]+=torch.tensor(float(end-4)).log()
                direct=logits.softmax(0)@torch.cat((v[:5],v[end:]))
                torch.testing.assert_close(dense,direct,atol=2e-5,rtol=2e-4)
    print("Passed two-instance round trips, spectral checks and head-wise attention equivalence.",flush=True)


if __name__=="__main__":
    main()
