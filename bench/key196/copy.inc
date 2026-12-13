def previous_rows(side,bits):
    # Nearest earlier position in the same head among the 64 closest latents.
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
    hit=(ids>0).int().argmax(1)
    parent=ids.gather(1,hit[:,None]).flatten().long()-1
    gain=scores[col,hit]
    # Class 72 disables the copy symbol.
    valid=(parent>=0)&(gain>=0)
    cls=torch.where(valid,(row//48)*12+(gain//12288).clamp(0,11),72)
    return parent.clamp_min(0),cls

def copy_range(cls,table,pad):
    t=table.cuda().int()[cls]
    field=torch.cat([t[:,0:1].expand(-1,8),t[:,1:2].expand(-1,6),t.new_full((len(t),1),16384)],1)
    return torch.nn.functional.pad(field.flatten(),(0,pad),value=16384).view(-1,4096)

def copy_encode(params,fields,side,initial):
    counts,_,_,mask,k,v,gains=fields
    parent,cls=previous_rows(side,mask)
    rows,total,pad=ans_rows(counts,4096)
    gain=torch.frombuffer(bytearray(zlib.decompress(gains.numpy())),dtype=torch.uint8)
    symbols=torch.cat([k,v,gain[:,None]],1).cuda()
    hit=symbols==symbols[parent]
    # Fit two integer rates for each depth and similarity bin, K and V separately.
    hist=torch.zeros(73,3,device=symbols.device,dtype=torch.int32)
    obs=torch.stack([hit.new_ones(total),hit[:,:8].sum(1),hit[:,8:14].sum(1)],1)
    hist.index_add_(0,cls,obs.int())
    denom=hist[:,:1].long()*hist.new_tensor([8,6])
    rates=(hist[:,1:].long()*16384+denom//2)//denom.clamp_min(1)
    rates=torch.where((rates>=320)&(denom>=64),rates,0).clamp_max(12288)
    rates[72]=0
    table=(16384-rates).short().cpu()
    width=copy_range(cls,table,pad)
    data=torch.nn.functional.pad(symbols.flatten(),(0,pad)).view_as(rows)
    match=torch.nn.functional.pad(hit.flatten(),(0,pad)).view_as(rows)&(width<16384)
    entry=params["enc"][rows*256+data.int()]
    lo=entry&4095
    hi=lo+(entry>>12)
    # Shrink the standard 12-bit CDF into [0,width) of a 14-bit interval.
    # width >= 4096 ensures every original symbol has a nonempty interval.
    start=torch.where(match,width,(lo*width+4095)>>12)
    freq=(torch.where(match,16384,(hi*width+4095)>>12)-start).long()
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
    rows,total,pad=ans_rows(counts,4096)
    widths=copy_range(cls,table,pad)
    base=rows*4096
    state=seed.cuda().long()&4294967295
    stream=torch.nn.functional.pad(words.cuda().int()&65535,(1,1))
    at=torch.zeros((),device="cuda",dtype=torch.int32)
    decoded=torch.empty(rows.shape,device="cuda",dtype=torch.int16)
    dec=params["dec"]
    for j in range(len(rows)):
        m=state.int()&16383
        width=widths[j]
        pred=m>=width
        z=torch.div(m<<12,width,rounding_mode="floor").clamp_max(4095)
        entry=dec[base[j]+z]
        decoded[j]=torch.where(pred,256,entry&255)
        lo=(entry>>8)&4095
        hi=lo+((entry>>20)&4095)
        start=torch.where(pred,width,(lo*width+4095)>>12)
        freq=torch.where(pred,16384,(hi*width+4095)>>12)-start
        u=(state>>14)*freq+m-start
        if pad and j==len(rows)-1:
            u[-pad:]=state[-pad:]
        need=u<65536
        rank=torch.cumsum(need,0,dtype=torch.int32)
        loaded=stream[at+rank]
        state=torch.where(need,(u<<16)+loaded,u)
        at=at+rank[-1]
    # Pointer doubling resolves all runs of copies in log2(n) gathers.
    data=decoded.flatten()[:15*total].view(total,15)
    for _ in range(len(side[0]).bit_length()):
        data=torch.where(data==256,data[parent],data)
        parent=parent[parent]
    k,v,g=data.byte().cpu().split([8,6,1],dim=1)
    gain=torch.frombuffer(bytearray(zlib.compress(g.contiguous().numpy(),1)),dtype=torch.uint8)
    return k.contiguous(),v.contiguous(),gain,state.short().view(torch.uint8).cpu()

