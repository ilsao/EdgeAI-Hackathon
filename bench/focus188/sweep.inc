def sweep(layers,state,block,ridge):
    # The stored offset is added to a BF16 value. Coordinate descent
    # measures distortion after that rounding step as well as INT4 packing.
    basis, err, rows = state
    idx, data, scale = block
    idx=idx.cuda().long()
    code=data.cuda()
    scale=scale.cuda()
    width=idx.shape[-1]
    h=torch.arange(8,device=idx.device)[:,None]
    v=torch.cat([v[0,h,idx[i]] for i,(_,v,_) in enumerate(layers)]).float()
    chosen=(rows[:,:,:,None]==idx[:,:,None,:]).byte().argmax(2).flatten(0,1)
    a=basis.gather(-1,chosen[:,None].expand(-1,basis.size(1),-1))
    at=a.transpose(1,2)
    gram=at@a+ridge*torch.eye(width,device=idx.device)
    num=at@err
    q=torch.stack([code%16,code//16],-1).flatten(-2).float()-7
    dx=((q*scale).view(*v.shape)+v).bfloat16().float()-v
    q=q.flatten(0,1)
    scale=scale.flatten(0,1)
    d=gram.diagonal(dim1=1,dim2=2).clamp_min(ridge)
    for j in range(width-1,-1,-1):
        step=(num[:,j]-(gram[:,j:j+1]@dx).squeeze(1))/d[:,j,None]
        x=(dx[:,j]+step).view(-1,4,1,32)
        base=v[:,j].view(-1,4,1,32)
        s=scale[:,j:j+1].transpose(1,2)
        t=x.abs().amax(-1,True).clamp_min(1.e-5)/7
        t=torch.cat([s.float(),t*.85,t*.95,t,t*1.09],2)
        for _ in range(2):
            z=(x/t).round().clamp(-7,8)
            t=((z*x).sum(-1,True)/z.square().sum(-1,True).clamp_min(1)).clamp_min(1.e-7)
        t=torch.cat([s,t.half()],2)
        z=torch.cat([q[:,j].unsqueeze(2),(x/t[:,:,1:]).round().clamp(-7,8)],2)
        val=(base+z*t).bfloat16().float()-base
        take=(val-x).square().sum(-1).argmin(-1,True).unsqueeze(-1)
        scale[:,j]=t.gather(2,take).squeeze(2)
        q[:,j]=z.gather(2,take.expand(-1,-1,-1,32)).squeeze(2)
        dx[:,j]=val.gather(2,take.expand(-1,-1,-1,32)).flatten(1)
    bits=(q.view(36,8,width,4,32)+7).byte()
    return block[0],(bits[...,::2]+bits[...,1::2]*16).cpu(),scale.view(36,8,width,4,1).cpu()

def choose_direct(model, rec, full, obs, pair, teacher, count, ops):
    local_logits, add_delta, continuation_fit = ops
    tokens, labels = pair
    goal, first = teacher
    ranked = []

    def score(block):
        cand = add_delta([(k, v.clone(), m) for k, v, m in rec], block)
        y = local_logits(model, cand, tokens)
        first_y = exact_step(model, cand, tokens)
        dist = (goal.exp() * (goal - y)).sum(1)
        gap = (first.exp() * (first - first_y)).sum()
        label = (first.argmax() != first_y.argmax()).float()
        err = dist + 0.12 * (labels != y.argmax(1)).float()
        rank = (
            0.20 * err[:4].mean()
            + 0.35 * err[:24].mean()
            + 0.45 * err.mean()
            + 0.12 * gap
            + label
        )
        ranked.append((float(rank), block))

    score(None)
    if count:
        w = min(32, tokens.size(1))
        short = [
            (q[:, : 4 * w], r[:, : 4 * w, :w], v[:, :w], y[:, : 4 * w])
            for q, r, v, y in full
        ]
        for probe, ridge, emph in [(full, 5e-5, 0.5), (obs, 3e-4, 0.5)]:
            score(continuation_fit(rec, probe, count, ridge, emph))
        for width, ridge, emph in [
            (full, 3e-5, 0.4),
            (full, 4e-6, 0.65),
            (full, 1e-6, 1.5),
            (short, 4e-6, 0.65),
            (short, 1e-6, 1.5),
            (obs, 1e-5, 2.2),
        ]:
            state = design(rec, width, count, emph)
            block = feedback(state,count,ridge)
            score(block)
            if width is full and ridge <= 4e-6:
                score(sweep(rec,state,block,ridge))
    ranked.sort(key=lambda item: item[0])
    # The model's own forecasts are disposable. Only a sparse block of value residuals is returned.
    labels = labels.tolist()
    budget = 112
    best = -1
    result = None
    for _loss, block in ranked:
        if budget <= best or best == len(labels):
            break
        layers = add_delta([(k, v.clone(), m) for k, v, m in rec], block)
        length = replay_prefix(model, layers, tokens, labels, budget)
        del layers
        budget -= length + 1
        if length > best:
            result, best = block, length
    return result, best



