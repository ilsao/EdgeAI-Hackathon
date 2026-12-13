def previous_rows(side,bits):
    # Nearest earlier positions in the same head among the 64 closest latents.
    # Round in FP64 then use integer-valued dot products and an explicit tie break.
    code,step=side
    n=len(code)
    x=code.cuda()
    x=(torch.stack([x%16,x//16],-1).flatten(1).double()-7)*step.cuda().repeat_interleave(64,1).double()
    x=(x*(384/x.norm(dim=1,keepdim=True).clamp_min(1.e-5))).round().clamp(-120,120).float()
    idx=torch.arange(n,device=x.device,dtype=torch.long)
    order=[]
    for j in range(0,n,512):
        y=x[j:j+512]@x.T
        y.masked_fill_(idx[None,:]>=idx[j:j+512,None],-200000)
        order.append(((y.long()<<16)+idx).topk(64,dim=1).values)
    order=torch.cat(order,0)
    scores=order>>16
    positions=order&65535
    mask=torch.from_numpy(np.unpackbits(np.frombuffer(zlib.decompress(bits.numpy()),np.uint8))).cuda().reshape(288,n)
    loc=mask.flatten().cumsum(0,dtype=torch.int32).view_as(mask)*mask
    row,col=mask.nonzero(as_tuple=True)
    ids=loc[row[:,None],positions[col]]
    score=scores[col].masked_fill(ids==0,-200001)
    pick=torch.where(score>=0,64-torch.arange(64,device=ids.device),0)
    vals,hits=pick.topk(4,dim=1)
    near=ids.gather(1,hits).long()-1
    sim=score.gather(1,hits)
    cls=torch.where(vals>0,(row[:,None]//48)*12+sim.clamp(0,147455)//12288,72)
    return near.clamp_min(0),cls


def intervals(table,cls,pad,lanes):
    # Fit disjoint slots in parent order, keeping at least 4096 in the
    # ordinary alphabet for every possible 12-bit boundary.
    left=torch.full((len(cls),2),16384,dtype=torch.int32,device=cls.device)
    marks=[]
    for j,c in enumerate(cls.unbind(1)):
        rate=table[j,c].int()
        left=(left-((left*rate+8192)>>14)).clamp_min(4096)
        marks.append(left)
    k,v=torch.stack(marks,-1).unbind(1)
    limits=torch.cat([k[:,None].expand(-1,8,-1),v[:,None].expand(-1,6,-1),k.new_full((len(k),1,4),16384)],1)
    return torch.nn.functional.pad(limits.flatten(0,1),(0,0,0,pad),value=16384).view(-1,lanes,4)

def copy_encode(params,fields,side,initial):
    counts,_,_,mask,k,v,gains=fields
    parent,cls=previous_rows(side,mask)
    lanes=len(initial)//2
    rows,_total,pad=ans_rows(counts,lanes)
    gain=torch.frombuffer(bytearray(zlib.decompress(gains.numpy())),dtype=torch.uint8)
    symbols=torch.cat([k,v,gain[:,None]],1).cuda()
    # Estimate conditional copy probabilities only on symbols still unmatched.
    available=torch.ones_like(symbols,dtype=torch.bool)
    tables=[]
    for j,c in enumerate(cls.unbind(1)):
        hit=(symbols==symbols[parent[:,j]])&available
        sample=torch.stack([available[:,:8].sum(1),available[:,8:14].sum(1),hit[:,:8].sum(1),hit[:,8:14].sum(1)],1)
        hist=torch.zeros(73,4,device=c.device,dtype=torch.int32)
        hist.index_add_(0,c,sample.int())
        count,yes=hist.long().chunk(2,dim=1)
        rate=(yes*16384+count//2)//count.clamp_min(1)
        rate=torch.where((rate>=320)&(count>=64),rate,0).clamp_max(12288)
        rate[72]=0
        tables.append(rate.short())
        prob=rate[c]
        available[:,:8]&=~(hit[:,:8]&(prob[:,:1]>0))
        available[:,8:14]&=~(hit[:,8:14]&(prob[:,1:]>0))
    table=torch.stack(tables)
    borders=intervals(table,cls,pad,lanes)
    table=table.cpu()
    width=borders[:,:,3]
    data=torch.nn.functional.pad(symbols.flatten(),(0,pad)).view_as(rows)
    entry=params["enc"][rows*256+data.int()]
    lo=entry&4095
    hi=lo+(entry>>12)
    start=(lo*width+4095)>>12
    end=(hi*width+4095)>>12
    for j in range(3,-1,-1):
        same=torch.nn.functional.pad((symbols==symbols[parent[:,j]]).flatten(),(0,pad)).view_as(rows)
        high=borders[:,:,j-1] if j else 16384
        low=borders[:,:,j]
        use=same&(low<high)
        start=torch.where(use,low,start)
        end=torch.where(use,high,end)
    freq=(end-start).long()
    if pad:
        start[-1,-pad:]=0
        freq[-1,-pad:]=16384
    state=(initial.view(torch.int16).cuda().long()&65535)|65536
    emitted=torch.empty_like(entry)
    for j in range(len(rows)-1,-1,-1):
        f=freq[j]
        active=state>=(f<<18)
        emitted[j]=torch.where(active,state&65535,-1)
        u=torch.where(active,state>>16,state)
        quotient=torch.div(u,f,rounding_mode="floor")
        state=(quotient<<14)+u-quotient*f+start[j]
    words=emitted[emitted>=0].short()
    return (state.int().cpu(),words.cpu()),table

def copy_decode(params,counts,side,mask,packed,table):
    seed,words=packed
    parent,cls=previous_rows(side,mask)
    rows,total,pad=ans_rows(counts,len(seed))
    borders=intervals(table.cuda(),cls,pad,len(seed))
    width=borders[:,:,3].contiguous()
    bounds=torch.nn.functional.pad(borders,(1,0),value=16384)
    lanes=torch.arange(len(seed),device=cls.device)
    base=rows*4096
    state=seed.cuda().long()&4294967295
    stream=torch.nn.functional.pad(words.cuda().int()&65535,(1,1))
    at=torch.zeros((),device="cuda",dtype=torch.int32)
    decoded=torch.empty(rows.shape,device="cuda",dtype=torch.int16)
    dec=params["dec"]
    for j in range(len(rows)):
        m=state.int()&16383
        w=width[j]
        pred=m>=w
        # The smallest rank matching the interval is the parent of this symbol.
        choice=(m[:,None]<borders[j]).sum(1).clamp_max(3)
        z=torch.div(m<<12,w,rounding_mode="floor").clamp_max(4095)
        entry=dec[base[j]+z]
        decoded[j]=torch.where(pred,256+choice,entry&255)
        lo=(entry>>8)&4095
        hi=lo+((entry>>20)&4095)
        start=torch.where(pred,bounds[j,lanes,choice+1],(lo*w+4095)>>12)
        freq=torch.where(pred,bounds[j,lanes,choice],(hi*w+4095)>>12)-start
        u=(state>>14)*freq+m-start
        if pad and j==len(rows)-1:
            u[-pad:]=state[-pad:]
        need=u<65536
        rank=torch.cumsum(need,0,dtype=torch.int32)
        loaded=stream[at+rank]
        state=torch.where(need,(u<<16)+loaded,u)
        at=at+rank[-1]
    # Resolve only the sparse subset that are references, with independent
    # parent choices per channel. All references point to earlier rows.
    data=decoded.flatten()[:15*total].view(total,15)
    row,col=(data>=256).nonzero(as_tuple=True)
    ptr=parent[row,data[row,col].long()-256]
    slot=torch.empty((total,15),device=data.device,dtype=torch.int32)
    slot[row,col]=torch.arange(len(ptr),device=data.device,dtype=torch.int32)
    for _ in range(len(side[0]).bit_length()):
        # Clamp the lookup on terminal rows by looking up the current slot.
        target=torch.where(data[ptr,col]>=256,ptr,row)
        ptr=ptr[slot[target,col].long()]
    data[row,col]=data[ptr,col]
    k,v,g=data.byte().cpu().split([8,6,1],dim=1)
    gain=torch.frombuffer(bytearray(zlib.compress(g.contiguous().numpy(),1)),dtype=torch.uint8)
    return k.contiguous(),v.contiguous(),gain,state.short().view(torch.uint8).cpu()

