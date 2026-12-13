def latent_parents(x):
    # One causal link per shared code. Transmit the link, no floating point
    # similarity calculation is needed when reading the stream.
    a=x.flatten(1).float()
    n=len(a)
    norm=a.square().sum(1)
    pos=torch.arange(n,device=x.device)
    refs=[]
    for i in range(0,n,512):
        cost=norm-2*(a[i:i+512]@a.T)
        cost.masked_fill_(pos[None,:]>=pos[i:i+512,None],torch.inf)
        refs.append(cost.argmin(-1))
    return torch.cat(refs)

def latent_classes(c):
    col=torch.arange(128,device=c.device)
    return torch.where(c[:,None]>0,127+c[:,None].long(),col[None,:])

def latent_plan(x):
    d=x.cuda()
    a=torch.stack([d>>4,d&15],2)
    n=len(a)
    parent=latent_parents(a)
    residual=(a-a[parent])&15
    sd=(((residual.float()+8)%16-8).square().mean((1,2))).sqrt()
    cutoff=sd.new_tensor([0.35,0.70,1.05,1.4,1.75,2.1,2.5])
    group=1+(sd[:,None]>cutoff).sum(1)
    dist=(residual[:,:,0]*16+residual[:,:,1]).long()
    cls=torch.zeros_like(parent)
    cols=torch.arange(128,device=d.device)
    def fit(data,ix):
        hist=torch.zeros((136*16,2),device=d.device,dtype=torch.int32)
        cells=16*latent_classes(ix)[:,:,None]+data.long()
        hist.scatter_add_(0,cells.flatten(0,1),torch.ones_like(cells.flatten(0,1),dtype=torch.int32))
        return hist.view(136,16,2).transpose(1,2)
    # Fit marginal laws for literal and residual symbols, then price each
    # optional link against transmitting the row literally.
    def to_hist(count):
        h=count.float().sqrt()
        return (h*(240/h.amax((1,2),keepdim=True).clamp_min(240))).round().byte().cpu()
    count=fit(a,cls)
    count[128:]=fit(residual,group)[128:]
    cost=-nibble_model(to_hist(count)).float().log2()
    saving=(cost[cols,d.long()]-cost[127+group[:,None],dist]).sum(1)
    use=(saving>20)&(torch.arange(n,device=d.device)>0)
    cls=torch.where(use,group,0)
    digits=torch.where(use[:,None,None],residual,a)
    hist=to_hist(fit(digits,cls))
    offset=(torch.arange(n,device=d.device)-parent)*use
    meta=torch.cat([cls.byte(),offset.short().view(torch.uint8)]).cpu()
    blob=standardize_bytes(zlib.compress(meta.numpy(),1))
    return (digits[:,:,0]*16+digits[:,:,1]).long(),cls,hist,blob

def latent_encode(x,lanes=2048,bank=None):
    d,cls,hist,blob=latent_plan(x)
    prob=nibble_model(hist)
    base=prob.cumsum(1,dtype=torch.int32)-prob
    pad=(-d.numel())%lanes
    if pad:
        d=torch.nn.functional.pad(d,(0,0,0,pad//128))
        cls=torch.nn.functional.pad(cls,(0,pad//128))
    tables=latent_classes(cls)
    freq=prob[tables,d].view(-1,lanes).long()
    start=base[tables,d].view(-1,lanes)
    state = (
        torch.full((lanes,), 65536, device="cuda", dtype=torch.long)
        if bank is None
        else (bank[:lanes].cuda().long() & 4294967295)
    )
    emitted = torch.empty_like(start)
    for j in range(len(start) - 1, -1, -1):
        f = freq[j]
        active = state >= (f << 20)
        emitted[j] = torch.where(active, state & 65535, -1)
        u = torch.where(active, state >> 16, state)
        quotient = torch.div(u, f, rounding_mode="floor")
        state = (quotient << 12) + u - quotient * f + start[j]
    words = emitted[emitted >= 0].short()
    return len(x), hist, blob, state.int().cpu(), words.cpu()


def latent_decode(pair,shape,bank=None):
    count,hist,blob,seed,words=pair
    if isinstance(seed,int):
        seed=bank[:seed]
    lanes=len(seed)
    steps=(count*128+lanes-1)//lanes
    meta=standardize_bytes(zlib.decompress(blob.numpy())).cuda()
    cls=meta[:count].int()
    delta=meta[count:].clone().view(torch.int16).long()
    cls=torch.nn.functional.pad(cls,(0,steps*lanes//128-count))
    base=(latent_classes(cls)*4096).int().view(-1,lanes)
    freq = nibble_model(hist)
    lookup = ((freq << 12) + freq.cumsum(1, dtype=torch.int32) - freq) << 8
    lookup = lookup | torch.arange(256, device=freq.device, dtype=torch.int32)[None]
    dec = torch.repeat_interleave(
        lookup.flatten(), freq.flatten(), output_size=136 * 4096
    )
    state = seed.cuda().long() & 4294967295
    stream = torch.nn.functional.pad(words.cuda().int() & 65535, (1, 1))
    at = torch.zeros((), device="cuda", dtype=torch.int32)
    decoded = torch.empty((steps, lanes), device="cuda", dtype=torch.uint8)
    for j in range(steps):
        m = state.int() & 4095
        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]

    if bank is not None:
        bank[:lanes].copy_(state.int().cpu())
    raw=decoded.flatten()[:count*128].view(count,128)
    x=torch.stack([(raw>>4),raw&15],2)
    idx=torch.arange(count,device=x.device)
    parent=idx-delta
    root=delta==0
    # Stop at a literal. At each step add the accumulated deltas up to
    # the next unresolved link. Addition is in Z/16 per channel.
    value=torch.where(root[:,None,None],0,x)
    for _ in range(count.bit_length()):
        value=(value+value[parent])&15
        parent=parent[parent]
    x=(value+x[parent])&15
    return ((x[:,:,0]*16+x[:,:,1]).view(shape)).cpu()

