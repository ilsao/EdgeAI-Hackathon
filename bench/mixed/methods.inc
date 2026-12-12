    # The encoder sees only prefill inputs. No task ID, question boundary or label.
    online = True

    def tail(self, kv, ids):
        marker = self.reply_prefix
        end = ids.flatten()[-24:].tolist()
        if not marker or not any(end[i:i+len(marker)] == marker for i in range(len(end))):
            return None
        # A separate grouped INT4 copy of the recent context before the INT8 edge.
        width = min(160, ids.numel() // 84)
        if width < 1:
            return None
        x = torch.stack([t[0, :, -4-width:-4] for pair in kv for t in pair])
        x = x.float().view(36, 2, 8, width, 4, 32)
        scale = (x.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 7).half()
        code = (x / scale).round().clamp(-7, 7).byte() + 7
        return (code[..., ::2] + 16 * code[..., 1::2]).cpu(), scale.cpu()

    def finish(self, decoded, tail, multiplier):
        adjusted, mask = decoded
        coef = self.params["channels"]
        layers = channels(channel_parts(adjusted, mask), adjusted, coef if multiplier == 1 else coef * multiplier)
        if tail is not None:
            codes, scale = tail
            codes = codes.cuda()
            x = torch.stack((codes % 16, codes // 16), -1).flatten(-2)
            x = ((x.float()-7) * scale.cuda()).flatten(-2).bfloat16()
            width = x.shape[3]
            for i,(k,v,_) in enumerate(layers):
                k[0, :, -4-width:-4] = x[i,0]
                v[0, :, -4-width:-4] = x[i,1]
        return layers

    def last_logits(self, layers, ids):
        # Teacher-force only the last eight *input* tokens at their original positions.
        n = ids.numel()
        width = min(n-1,8)
        cache = DynamicCache.from_legacy_cache([(p[0][:,:,:-width], p[1][:,:,:-width]) for p in layers])
        positions = torch.arange(n-width,n,device=ids.device)
        out = self.model(input_ids=ids.reshape(1,-1)[:,-width:], past_key_values=cache,
                         cache_position=positions, position_ids=positions[None], use_cache=True,
                         logits_to_keep=width)
        return out.logits[0].float().log_softmax(-1)

    def choose(self, kv, ids, packet, tail):
        teacher = self.last_logits(kv, ids)
        decoded = self.decode_packet(packet)
        options = (1.0, 0.0, 1.6)
        losses = []
        for multiplier in options:
            layers = self.finish(decoded,tail,multiplier)
            logp = self.last_logits(layers,ids)
            del layers
            kl = (teacher.exp() * (teacher-logp)).sum(-1)
            losses.append(0.5*kl.mean()+0.5*kl[-1])
        return options[torch.stack(losses).argmin().item()]

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        packet = self.encode_packet(kv,queries,info)
        ids = info["input_ids"]
        tail = self.tail(kv, ids)
        multiplier = self.choose(kv,ids,packet,tail) if self.online else 1.0
        return packet, tail, multiplier

    @torch.inference_mode()
    def decompress(self, compressed):
        packet, tail, multiplier = compressed
        return self.finish(self.decode_packet(packet),tail,multiplier)

