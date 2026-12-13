"""Sparse subvector bidding under a global payload budget."""
from build import SUB,swap
from field_build import code_only

METHODS='''
    fragment = 8.
    frag_min_k = 4
    frag_min_v = 2
    frag_k = 1.5
    frag_rank = 1.2
    frag_rescale = .0
    frag_angular = .0
    frag_overhead = 2.95

    def sub_gains(self,j,p,layer,slot,book,q,sym,gain):
        # Per subspace, compare a sent product vector to a zero residual.
        # Measure the reduction in the pre-whitening metric, accounting for
        # rounded gain. C is indexed independently in each group.
        b,g,_,d = book.shape
        z = book.gather(2,sym.transpose(1,2)[:,:,:,None].expand(-1,-1,-1,d))
        w = p["scale"][layer,slot,:g*d].float().view(b,d,g).transpose(1,2)
        target = q*w[:,:,None]
        raw = z*w[:,:,None]
        if self.frag_angular:
            optimal = (raw*target).sum((1,3))/raw.square().sum((1,3)).clamp_min(1e-7)
            gain = gain.lerp(optimal,self.frag_angular).clamp(.92,2.6)
        coded = 88*torch.exp2(((gain*96/88).log2()*10).round().clamp(0,15)*.1)/96
        decoded = raw*coded[:,None,:,None]
        quality = (decoded*(2*target-decoded)).sum(-1)
        denom = target.square().sum((1,3),True).squeeze(-1).clamp_min(1e-7)
        savings = (quality/denom).transpose(1,2)
        return savings.contiguous(),gain

    def partial(self,fields,benefits,weight):
        count=len(weight)
        u,v=benefits
        pri=torch.cat([self.frag_k*u,v],1)
        floor=torch.zeros_like(pri,dtype=torch.bool)
        for start,g,minimum in ((0,u,self.frag_min_k),(8,v,self.frag_min_v)):
            if minimum:
                floor.scatter_(1,start+g.topk(minimum,dim=1).indices,True)
        price=weight/weight.mean().clamp_min(1.e-7)
        objective=pri*price.clamp(.05,30).pow(self.frag_rank)[:,None]
        objective.masked_fill_(floor,float("inf"))
        chosen=objective.flatten().topk(int(count*self.fragment),sorted=False).indices
        select=torch.zeros_like(floor)
        select.view(-1)[chosen]=True
        for j,(avail,dist) in enumerate(((select[:,:8],u),(select[:,8:],v))):
            if self.frag_rescale:
                pos=dist.clamp_min(0)
                loss=(pos.sum(-1)/(pos*avail).sum(-1).clamp_min(1e-5)).clamp(1,3)
                g=fields[j+2].cuda().float()*loss.pow(.5*self.frag_rescale)
                fields[j+2]=g.round().clamp(1,255).byte().cpu()
            fields[j]=fields[j].short().masked_fill_(~avail.cpu(),256)

'''
def apply(raw):
    raw=swap(raw,"    batch_pq = True",METHODS+"    batch_pq = True")
    raw=swap(raw,"138*count)/self.price","138*count)/(self.fragment+self.frag_overhead)")
    raw=swap(raw,"            if buf.tell() + offset_cost <= limit:",'''            expected = buf.tell() - rows*(28-self.fragment-1.8)
            if expected + offset_cost <= limit:''')
    raw=swap(raw,"rows -= max(128, (buf.tell() + offset_cost - limit + 12) // 13)","rows -= max(128, int((expected + offset_cost - limit + 12) // 10))")
    raw=swap(raw,"        picked = torch.cat(gathered)","        picked = torch.cat(gathered)\n        benefits=[]")
    raw=swap(raw,"            codes, gains = [], []","            codes, gains, bids = [], [], []")
    raw=swap(raw,"                codes.append(sym.byte())",'''                delta,gain=self.sub_gains(j,p,layer,slot,book,q,sym,gain)
                bids.append(delta)
                codes.append(sym.byte())''')
    raw=swap(raw,"        edges = torch.stack(edge).float()",'''            benefits.append(torch.cat(bids).flatten(0,1)[unpad])
        self.partial(fields,benefits,scores.flatten()[idx])
        edges = torch.stack(edge).float()''')
    raw=swap(raw,"    z = book.gather(2, idx).permute(0, 2, 3, 1).flatten(2)",'''    z = book.gather(2, idx.clamp_max(255))
    z = torch.where(idx==256,0.,z).permute(0, 2, 3, 1).flatten(2)''')
    i=raw.index("    if obj.copy_codes:",raw.index("def fast_wire("))
    j=raw.index("    bank = ans[0]",i)
    raw=raw[:i]+'''    # The support consumes up to 1.75 bytes per refined row, charged here.
    symbols=torch.cat([k,v],dim=1).numpy()
    sent=symbols!=256
    bits=np.packbits(sent.T)
    active=standardize_bytes(zlib.compress(bits,1))
    literal=torch.from_numpy(symbols[sent].astype(np.uint8))
    seed=(raw[:2*lanes].view(torch.int16).int()&65535)+65536
    ans,table=(seed,(active,literal,gains)),"fragments"
'''+raw[j:]
    raw=swap(raw,'''        if len(offset) == 3 and isinstance(offset[2], torch.Tensor):''','''        if len(offset)==3 and isinstance(offset[2],str) and offset[2]=="fragments":
            active,literal,g=ans[1]
            rows=sum(sum(l) for l in counts)
            bits=np.frombuffer(zlib.decompress(active.numpy()),dtype=np.uint8)
            sent=np.unpackbits(bits)[:rows*14].reshape(14,rows).T.astype(bool)
            symbols=np.full((rows,14),256,dtype=np.int16)
            symbols[sent]=literal.numpy()
            k=torch.from_numpy(symbols[:,:8])
            v=torch.from_numpy(symbols[:,8:])
            prefix=bank.short().view(torch.uint8)
        elif len(offset) == 3 and isinstance(offset[2], torch.Tensor):''')
    return raw

if __name__=="__main__":
    code_only("asp_frag",apply((SUB/"asp_bridge"/"compress.py").read_text()),"asp_bridge")
