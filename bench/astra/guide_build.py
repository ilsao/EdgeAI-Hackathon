"""Allocate information by local novelty and observe actual wire size."""
from build import swap,SUB
from field_build import code_only

METHODS='''
    # Smooth priors over continuous statistics of the compressed prefix.
    # Decisions needed by the decoder travel with the packet.
    target_ratio = 0.
    rate_rich = 0.
    rate_struct = 0.
    rate_limit = 2
    field_route = 1.
    extra_route = 0.
    prose_change = 0.
    structure_change = 0.
    rare_guard = 0.

    def structure(self,ids,groups):
        x=ids.flatten().cpu().clamp_max(len(self.tclass)-1)
        cls=self.tclass[x]
        digit=float((cls==1).float().mean())
        words=groups[1].cpu()
        repetition=float((torch.bincount(words)[words]>=3).float().mean())
        def ramp(x):
            return min(1.,max(0.,x))
        field=ramp((digit-.105)/.065)*ramp((repetition-.31)/.13)
        prose=ramp((.055-digit)/.045)*ramp((.43-repetition)/.13)
        # Repetition of long spans changes the expected utility of the
        # high precision residual. Distinguish this from local word reuse.
        gram=groups[3].cpu()
        redundancy=float((torch.bincount(gram)[gram]>=3).float().mean())
        return field,prose,redundancy

    @torch.inference_mode()
    def compress(self,kv,queries,info):
        n=kv[0][0].size(2)
        if n<2048:
            return "raw",[(k.clone(),v.clone()) for k,v in kv]
        track=[]
        payload,coeff=self.encode_packet(kv,queries,info,False,track)
        rank=track.pop()
        limit=int(n*147456/self.target_ratio)-1024 if self.target_ratio else 0
        for i in range(self.rate_limit+1):
            wire=fast_wire(self,payload),None,"parallel"
            packet=wire,coeff
            if not limit or i==self.rate_limit:
                return packet
            gap=archive_size(packet)-limit
            if gap<=0:
                return packet
            # Increase the safety margin for a second correction. The
            # retained rows keep their original PQ symbols and gains.
            cut=int(gap/(13.6 if i==0 else 9.0))+128
            payload=trim_residual(payload,rank,cut)

'''

HELPER='''
def trim_residual(payload,rank,remove):
    ((fields,side),detail),shift=payload
    counts,edge,step,mask,kc,vc,gains=fields
    n=rank.size(2)
    index=np.flatnonzero(np.unpackbits(np.frombuffer(zlib.decompress(mask.numpy()),np.uint8)))
    if len(index)<=1:
        return payload
    idx=torch.from_numpy(index).cuda()
    benefit=rank.flatten()[idx]
    drop=benefit.topk(min(remove,len(index)-1),largest=False,sorted=False).indices.cpu()
    keep=torch.ones(len(index),dtype=torch.bool)
    keep[drop]=False
    idx=idx[keep.cuda()]
    flags=torch.zeros_like(rank,dtype=torch.bool)
    flags.view(-1)[idx]=True
    counts=flags.sum(-1).tolist()
    mask=standardize_bytes(zlib.compress(np.packbits(flags.cpu().numpy()),1))
    raw=standardize_bytes(zlib.decompress(gains.numpy()))
    gains=standardize_bytes(zlib.compress(raw[keep].numpy(),1))
    return ((((counts,edge,step,mask,kc[keep],vc[keep],gains),side),detail),shift)
'''

def apply(raw):
    a=raw.index("    @torch.inference_mode()\n    def compress(")
    b=raw.index("        ids = ",raw.index("    def encode_packet(",a))
    raw=raw[:a]+METHODS+"    def encode_packet(self,kv,queries,info,tight,track=None):\n"+raw[b:]
    raw=swap(raw,"        scores, side, residual = self.prepare(kv, queries, info)","""        factors=self.structure(ids,groups)
        field,prose,redundancy=factors
        level=self.dynamic_gain+field*self.structure_change+prose*self.prose_change
        scores, side, residual = self.prepare(kv, queries, info)""")
    raw=swap(raw,"0, 0, tight, ids, groups\n","0, 0, tight, ids, groups,factors,track\n")
    raw=swap(raw,"tight, ids, groups):","tight, ids, groups,factors,track):")
    raw=swap(raw,"        return payload, coeff","        return payload, (coeff,level)")
    raw=swap(raw,"        wire, coeff = packet","        wire, (coeff,level) = packet")
    raw=swap(raw,"        if self.dynamic_gain:","        if level:")
    raw=swap(raw,"*strength*self.dynamic_gain","*strength*level")
    raw=swap(raw,"        stat2 = sample_future(self,kv,ids) if self.plain", """        field,prose,redundancy=factors
        reserve=max(0.,self.plain+self.extra_route*(1-prose))
        rate=self.residual_budget+self.rate_rich*prose+self.rate_struct*redundancy
        stat2 = sample_future(self,kv,ids) if reserve""")
    raw=swap(raw,"n*self.plain/148","n*reserve/148")
    raw=swap(raw,"self.residual_budget*n-self.overhead","rate*n-self.overhead")
    raw=swap(raw,"        scale = scale * (strength*self.field_gain)","""        gain=self.field_gain*((1-self.field_route)+self.field_route*field)
        scale = scale * (strength*gain)
        if self.rare_guard:
            gram=groups[2]
            f=torch.bincount(gram,minlength=n).float()[gram].rsqrt()
            rare=torch.nn.functional.avg_pool1d(f[None,None],5,1,2,count_include_pad=False)[0,0]
            scale=scale+self.rare_guard*redundancy*(rare-rare.mean())""")
    raw=swap(raw,"        while True:\n            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)","""        if track is not None:
            track.append(rank)
        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)""")
    return raw+HELPER

if __name__=="__main__":
    import sys
    parent=sys.argv[1] if len(sys.argv)>1 else "asp_dynamic"
    name=sys.argv[2] if len(sys.argv)>2 else "asp_guide"
    code_only(name,apply((SUB/parent/"compress.py").read_text()),parent)
