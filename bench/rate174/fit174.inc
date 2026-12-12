    # Probe a short, unlabelled continuation of the given cache. Only attention
    # statistics guide byte allocation. No probe tokens enter the payload.
    steps = 16
    reserve = 64
    boost = 0.0

    def probe(self, kv, ids):
        ids = ids.reshape(1, -1).cuda()
        n = ids.numel()
        cache = DynamicCache.from_legacy_cache([(k[:, :, :-1], v[:, :, :-1]) for k, v in kv])
        token = ids[:, -1:]
        sampled = [[] for _ in kv]
        stops = self.model.generation_config.eos_token_id
        stops = set(stops if isinstance(stops, (list, tuple)) else [stops])
        with ExitStack() as stack:
            for i, layer in enumerate(self.model.model.layers):
                def record(module, args, out, *, i=i):
                    sampled[i].append(out[0,0])
                handle = layer.self_attn.q_norm.register_forward_hook(record)
                stack.callback(handle.remove)
            for t in range(self.steps):
                pos = token.new_tensor([n - 1 + t])
                out = self.model(input_ids=token, past_key_values=cache,
                                 use_cache=True, cache_position=pos, position_ids=pos[None],
                                 attention_mask={"full_attention": None}, logits_to_keep=1)
                token = out.logits[:, -1].argmax(-1, keepdim=True)
                if token.item() in stops:
                    break
        width = len(sampled[0])
        positions = torch.arange(n-1, n-1+width, device=ids.device)
        stats = []
        probes = []
        for i, group in enumerate(sampled):
            q = rotary(torch.stack(group, 1), positions).bfloat16().reshape(8,4*width,128)
            k, v = cache.layers[i].keys[0], cache.layers[i].values[0]
            scores = (q @ k.transpose(-1, -2)).float() / 128**0.5
            scores[:, :, n-1:].view(8,4,width,width).masked_fill_(
                positions[:,None] < positions[None], -torch.inf)
            a = scores.softmax(-1)
            probes.append((q,k[:,n-1:].clone(),v[:,n-1:].clone(),a @ v.float()))
            att = a[:,:,:n]
            peak = att.amax(1)
            strength = v[:,:n].float().norm(dim=-1)
            stats.append(peak * strength / strength.mean().clamp_min(1e-8))
        return torch.stack(stats), probes

    ridge = 0.0003

    def refit(self, kv, payload, probes):
        # Fit the value entries available at higher precision to reproduce
        # attention outputs. Do not use the LM or weights in the decoder.
        layers = self.decompress(payload)
        (fields, side), (indices, codes, scales) = payload
        counts, edge, step, mask, kc, vc, gain = fields
        e = edge.cuda()
        s = step.cuda()
        codes = codes.cuda()
        scales = scales.cuda()
        n = kv[0][0].size(2)
        chosen = indices.cuda().long()
        cuts = np.searchsorted(indices.numpy(), np.arange(37)*(8*n))
        selected = torch.zeros(36*8*n, dtype=torch.bool, device=e.device)
        selected[chosen] = True
        selected = selected.view(36,8,n)
        selected[:,:,:4] = True
        selected[:,:,-4:-1] = True
        for i,(q,pk,pv,goal) in enumerate(probes):
            length = pk.shape[1]
            k,v,_ = layers[i]
            keys = torch.cat((k[0,:,:-1], pk),1)
            values = torch.cat((v[0,:,:-1],pv),1)
            logits = (q @ keys.transpose(-1,-2)).float() / 128**0.5
            pos=torch.arange(length,device=q.device)
            logits[:,:,n-1:].view(8,4,length,length).masked_fill_(pos[:,None]<pos[None], -torch.inf)
            att = logits.softmax(-1)
            rhs = goal - att @ values.float()
            # Dual ridge regression, solved in probe space (at most 64 x 64).
            design = att[:,:,:n] * selected[i,:,None]
            design[:,:,:4] *= 0.15
            gram = design @ design.transpose(1,2)
            gram.diagonal(dim1=-2,dim2=-1).add_(self.ridge)
            dual = torch.linalg.solve_ex(gram,rhs)[0]
            delta = design.transpose(1,2) @ dual
            delta[:,:4] *= 0.15
            change = delta.norm(dim=-1,keepdim=True).clamp_min_(1e-6)
            bound = 0.3 * v[0].float().norm(dim=-1,keepdim=True)
            update = v[0].float() + delta * (bound / change).clamp_max_(1)
            sl = slice(cuts[i],cuts[i+1])
            index = chosen[sl]
            high = update[(index//n)%8, index%n].view(-1,4,32)
            scale = (high.abs().amax(-1,keepdim=True).clamp_min(1e-6)/7).half()
            z = ((high/scale).round().clamp(-7,7)+7).byte()
            codes[sl,1] = z[...,::2]+16*z[...,1::2]
            scales[sl,1] = scale
            boundary = torch.cat((update[:,:4], update[:,-4:]),1)
            scale = (boundary.abs().amax(-1,keepdim=True).clamp_min(1e-5)/127).half()
            e[i,1] = (boundary/scale).round().clamp(-127,127).to(torch.int8)
            s[i,1] = scale
        return (((counts,e.cpu(),s.cpu(),mask,kc,vc,gain),side), (indices,codes.cpu(),scales.cpu()))

    def detail(self, kv, priority, count):
        n = priority.shape[-1]
        priority[:, :, :4] = -1
        priority[:, :, -4:] = -1
        chosen = priority.flatten().topk(count,sorted=False).indices.sort().values
        sizes = torch.bincount(chosen // (8*n), minlength=36).tolist()
        rows = []
        for i, (pair, idx) in enumerate(zip(kv, chosen.split(sizes))):
            h, p = (idx // n) % 8, idx % n
            rows.append(torch.stack([x[0,h,p] for x in pair], 1))
        x = torch.cat(rows).float().view(count, 2, 4, 32)
        scale = (x.abs().amax(-1,keepdim=True).clamp_min(1e-6) / 7).half()
        code = ((x/scale).round().clamp(-7,7) + 7).byte()
        return chosen, (chosen.int().cpu(), (code[...,::2]+16*code[...,1::2]).cpu(), scale.cpu())

    def overwrite(self, layers, detail):
        indices, codes, scales = detail
        n = layers[0][0].size(2)
        cuts = np.searchsorted(indices.numpy(), np.arange(37)*(8*n))
        idx = indices.cuda().long()
        h, p = (idx // n) % 8, idx % n
        codes = codes.cuda()
        q = torch.stack([codes % 16, codes // 16], -1).flatten(-2)
        x = ((q.float() - 7)*scales.cuda()).flatten(-2).bfloat16()
        for i, (k,v,_) in enumerate(layers):
            s = slice(cuts[i], cuts[i+1])
            k[0,h[s],p[s]] = x[s,0]
            v[0,h[s],p[s]] = x[s,1]
        return layers

    def allocate(self, kv, scores, side, residual, stats):
        n = scores.size(-1)
        limit = (147456 * n) // 174 - 1024
        count = int(self.reserve * n / 148)
        picked, extra = self.detail(kv, stats.clone(), count)
        # Estimate packed gain and bitmap costs. Recheck the actual archive, the
        # global latent, the 8 INT8 boundary rows and torch.save metadata.
        rows = (limit - 136*n - 288*2080 - 12*n - 148*count - 8192) // 15
        rank = self.select(scores, self.ratio)
        if self.boost:
            rank += self.boost * stats * rank[:,:,4:-4].mean(-1,True).clamp_min(1e-12) * n
        rank[:,:, :4] = rank[:,:, -4:] = -1
        rank.view(-1)[picked] = -1
        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)
            def shrink(g):
                return (10*(g.float()/88).log2()).round().clamp(0,15).byte()
            gains = 16*shrink(kg)+shrink(vg)
            packed = torch.frombuffer(bytearray(zlib.compress(gains.numpy(), 1)), dtype=torch.uint8)
            payload = (((counts,edge,step,mask,kc,vc,packed),side), extra)
            buf = io.BytesIO()
            torch.save(payload,buf)
            if buf.tell() <= limit:
                return payload
            rows -= max(128, (buf.tell()-limit+12)//13)
            if rows < 1:
                raise ValueError("packet budget")

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        stats, probes = self.probe(kv,info["input_ids"])
        state = self.prepare(kv,queries,info)
        payload = self.allocate(kv,*state,stats)
        del state
        return self.refit(kv,payload,probes)

    @torch.inference_mode()
    def decompress(self, payload):
        ((fields,side),extra) = payload
        gains = torch.frombuffer(bytearray(zlib.decompress(fields[-1].numpy())),dtype=torch.uint8)
        core = ((*fields[:-1], gains),side)
        return self.overwrite(self.decode(core),extra)

