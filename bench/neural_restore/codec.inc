
# This extension is concatenated with the pinned plus3_fast submission by build.py.
class KVCompressor(KVCompressor):
    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        fixed = torch.load(Path(__file__).with_name("assets.pt"), map_location="cpu", weights_only=True)
        self.adapters = fixed.get("adapters", {})
        self.embeddings = fixed.get("embeddings")

    def generate_restore(self, kv):
        n = kv[0][0].size(2)
        positions = torch.arange(n, n + 8, device=kv[0][0].device)
        cache = DynamicCache.from_legacy_cache(kv)
        with ExitStack() as hooks:
            for name, (a, b) in self.adapters.items():
                module = self.model.get_submodule(name)
                a, b = a.to(positions.device), b.to(positions.device)
                def adapt(module, args, output, a=a, b=b):
                    delta = torch.nn.functional.linear(torch.nn.functional.linear(args[0], a), b)
                    return output + 2 * delta
                hooks.callback(module.register_forward_hook(adapt).remove)
            self.model.model(inputs_embeds=self.embeddings.to(positions.device)[None],
                             past_key_values=cache, position_ids=positions[None],
                             cache_position=positions, use_cache=True)
        assert all(layer.keys.size(2) == n + 8 for layer in cache.layers)
        return torch.stack([torch.stack([t[0, :, -8:] for t in (layer.keys, layer.values)])
                            for layer in cache.layers])

    def select_positions(self, scores, restore, official_mask=None):
        n = scores.size(-1)
        groups = scores.size(0) * scores.size(1)
        target = round(scores.numel() * self.cfg["keep"]) - groups * (8 if restore else 0)
        if official_mask is not None:
            mask = official_mask
        else:
            scores = scores.clone()
            scores[..., :4] = torch.inf
            scores[..., -8:] = torch.inf
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask.flatten()[scores.flatten().topk(target, sorted=False).indices] = True
        if restore and mask.sum(-1).max().item() > n-8:
            # Enforce the contest width bound without reducing the global retention budget.
            capped = scores.clone()
            capped.scatter_(-1, scores.topk(8, largest=False).indices, -torch.inf)
            mask = torch.zeros_like(mask)
            mask.flatten()[capped.flatten().topk(target, sorted=False).indices] = True
        return mask

    def pack_original(self, kv, mask):
        if self.cfg["bits"] != 16:
            return self.encode(kv, mask)
        blocks = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for layer, pair in enumerate(kv):
                blocks.append([pool.submit(entropy, t[0][mask[layer]].contiguous().cpu()) for t in pair])
        return mask.size(-1), mask.sum(-1).tolist(), [[f.result() for f in p] for p in blocks]

    def unpack_original(self, packet):
        if self.cfg["bits"] != 16:
            return super().decompress(packet)
        _, counts, blocks = packet
        layers = []
        for sizes, pair in zip(counts, blocks, strict=True):
            mask = torch.arange(max(sizes), device="cuda")[None] < torch.tensor(sizes, device="cuda")[:, None]
            fields = []
            for buf in pair:
                t = torch.zeros((8, max(sizes), 128), device="cuda", dtype=torch.bfloat16)
                t[mask] = restore(buf, torch.bfloat16, (-1, 128))
                fields.append(t[None])
            layers.append((*fields, mask[None]))
        return layers

    def pack_restore(self, x):
        bits = self.cfg["restore_bits"]
        if bits == 16:
            return (entropy(x),)
        # FP16 affine parameters per 128-channel synthetic vector; all fields transmitted.
        lo = x.amin(-1, keepdim=True).half()
        step = ((x.amax(-1, keepdim=True).float()-lo.float()) / (2**bits-1)).half()
        codes = ((x.float()-lo.float()) / step.float().clamp_min(1e-12)).round().clamp(0,2**bits-1).byte()
        packed = codes if bits == 8 else bytepack(codes, bits)
        return entropy(packed), entropy(lo), entropy(step)

    def unpack_restore(self, data):
        shape = (36,2,8,8,128)
        bits = self.cfg["restore_bits"]
        if bits == 16:
            return restore(data[0], torch.bfloat16, shape)
        codes = restore(data[0], torch.uint8, (-1,))
        if bits == 3:
            p = codes.reshape(-1,3).int()
            words = p[:,0] | (p[:,1]<<8) | (p[:,2]<<16)
            codes = torch.stack([(words>>(3*i))&7 for i in range(8)],1)
        elif bits == 4:
            codes = torch.stack((codes&15, codes>>4),1)
        lo, step = [restore(buf, torch.float16, (*shape[:-1],1)) for buf in data[1:]]
        return (codes.reshape(shape).float()*step.float()+lo.float()).bfloat16()

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        scores = self.importance(kv, queries, info)
        enabled = bool(self.cfg["restore_bits"])
        mask = self.select_positions(scores, enabled)
        original = self.pack_original(kv, mask)
        if enabled:
            return original, self.pack_restore(self.generate_restore(kv))
        return original

    @torch.inference_mode()
    def decompress(self, packet):
        if not self.cfg["restore_bits"]:
            return self.unpack_original(packet)
        original, extra = packet
        restored = self.unpack_restore(extra)
        result = []
        # Uniform rotary translation preserves (q at S+8) dot (key at p)
        # when the immutable contest decoder instead presents q at S.
        shift = torch.tensor([-8], device="cuda")
        for layer, pair in enumerate(self.unpack_original(original)):
            k, v = pair[:2]
            mask = pair[2] if len(pair)==3 else torch.ones_like(k[...,0], dtype=torch.bool)
            k = torch.cat((k, restored[layer,0][None]),2)
            v = torch.cat((v, restored[layer,1][None]),2)
            mask = torch.nn.functional.pad(mask, (0,8), value=True)
            assert k.size(2) <= original[0]
            result.append((rotary(k, shift).bfloat16(), v, mask))
        return result
