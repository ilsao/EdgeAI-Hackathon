    # Probe a short, unlabelled continuation of the given cache. Only attention
    # statistics guide byte allocation. No probe tokens enter the payload.
    # Do not test for a chat marker. This rule applies to any input.
    steps = 16
    recenter = 0.5
    reclaimed = 24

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
        for i, group in enumerate(sampled):
            q = rotary(torch.stack(group, 1), positions).bfloat16().reshape(8,4*width,128)
            k, v = cache.layers[i].keys[0], cache.layers[i].values[0]
            scores = (q @ k.transpose(-1, -2)).float() / 128**0.5
            scores[:, :, n-1:].view(8,4,width,width).masked_fill_(
                positions[:,None] < positions[None], -torch.inf)
            att = scores.softmax(-1)[:,:,:n]
            peak = att.amax(1)
            strength = v[:,:n].float().norm(dim=-1)
            stats.append(peak * strength / strength.mean().clamp_min(1e-8))
        return torch.stack(stats)

    def detail(self, kv, priority, count):
        n = priority.shape[-1]
        priority[:, :, :4] = -1
        priority[:, :, -4:] = -1
        chosen = priority.flatten().topk(count,sorted=False).indices.sort().values
        sizes = torch.bincount(chosen // (8*n), minlength=36).tolist()
        rows = []
        for pair, idx in zip(kv, chosen.split(sizes)):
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
        # More high precision rows for prompts with many strong probe contributions.
        k = (stats[:,:,4:-4]>0.035).sum().item()
        count = min(n*96//148, max(n*32//148, k))
        picked, extra = self.detail(kv, stats.clone(), count)
        # Reinvest some of the savings from compressing the mask and gains.
        # The archive-size check below is authoritative.
        offset_cost = 36 * 8 * (128 + 2) + 1024
        rows = (limit - 136*n - 288*2080 - (36-self.reclaimed)*n - 148*count - 8192 - offset_cost) // 15
        # Favor positions that have both high replay importance and high
        # prediction error in the calibrated key/value projection space.
        rank = self.select(scores)
        pos = torch.arange(n,device=stats.device)
        for i,(k,v) in enumerate(residual):
            r=torch.cat((rotary(k[0],pos,True),v[0].float())) - self.params["mean"][i,:,None].float()
            err=(r @ self.params["basis"][i].float()).norm(dim=-1)
            z=err / err[:,4:-4].mean(-1,True).clamp_min(1e-6)
            rank[i]*=z.reshape(2,8,n).mean(0).clamp(0.25,4.)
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
            if buf.tell() + offset_cost <= limit:
                return payload
            rows -= max(128, (buf.tell()+offset_cost-limit+12)//13)
            if rows < 1:
                raise ValueError("packet budget")

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        stats = self.probe(kv,info["input_ids"])
        state = self.prepare(kv,queries,info)
        core = self.allocate(kv,*state,stats)
        del state
        payload=self.finalize(kv,core)
        buf=io.BytesIO()
        torch.save(payload,buf)
        assert buf.tell() <= 147456 * kv[0][0].size(2) // 174
        return payload

    def finalize(self,kv,core):
        # Encode the per-channel V mean error with one INT8 per channel.
        # The decoder applies half the estimated shift to avoid overcorrecting.
        recon = self.unpack(core)
        offsets = torch.stack([v[0,:,4:-4].float().mean(1)-item[1][0,:,4:-4].float().mean(1)
                               for (_,v),item in zip(kv,recon)])
        scale = (offsets.abs().amax(-1,True).clamp_min(1e-4)/127).half()
        shift = (offsets / scale).round().clamp(-127,127).to(torch.int8)
        return core,(shift.cpu(),scale.cpu())


    @torch.inference_mode()
    def decompress(self, payload):
        core, adjust = payload
        layers = self.unpack(core)
        shift, scale = adjust
        offset = shift.cuda().float() * scale.cuda() * self.recenter
        for i, (_,v,_) in enumerate(layers):
            v[0,:,4:-4] = (v[0,:,4:-4].float()+offset[i,:,None]).bfloat16()
        return layers

    def unpack(self,payload):
        ((fields,side),extra) = payload
        gains = torch.frombuffer(bytearray(zlib.decompress(fields[-1].numpy())),dtype=torch.uint8)
        core = ((*fields[:-1], gains),side)
        return self.overwrite(self.decode(core),extra)

