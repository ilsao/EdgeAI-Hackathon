"""Build asp_transmit from the frozen asp_dynamic encoder.

Candidate PQ symbols are quantized once. Lock the highest-priority rows,
estimate the error of omitting each remaining candidate when those donors
are available, then trim symbols to the original row count. Decoder,
assets and packet layout stay unchanged. No model forward is added.

Run python3 -B bench/astra/transmit_build.py to emit the two files.
For a matched ablation use transmit_strength=0, or transmit_donor=0
to rank by measured direct PQ reconstruction gain only.
"""
from hashlib import sha256

from build import SUB, swap
from field_build import code_only


PARENT = "asp_dynamic"
CODE = "405c4e319b1f4a63724cd4542eb277d2bceadbc90ee1254fb58695b13f9d9b8e"
ASSET = "f61f8d11032209da7e19fb156e1b2b039225e260ab5e01b12a13acc3149b2867"


METHODS = '''
    transmit_strength = 0.55
    transmit_pool = 1.45
    transmit_fixed = 0.70
    transmit_donor = 1.0
    transmit_key = 0.55
    transmit_filter = True
    transmit_trace = False

    def transmit_blend(self, i, prediction, low, high, mean):
        """Approximate the encoder fitting filters before latent refinement.

        In pre-RoPE coordinates, head gains commute with position rotation.
        Retain the frozen filter terms used by fit_filters=3. Later adaptive
        corrections depend on the final support and are fitted normally.
        """
        if self.fit_filters & 2:
            level = (prediction.square().mean(-1) + 1.e-10).log()
            std, center = torch.std_mean(level[:, 4:-4], 1, keepdim=True)
            level = ((level-center)/std.clamp_min(.1)).clamp(-2,2)
            nominal = level.new_tensor([.70]*8 + [.85]*8)[:, None, None]
            for j, x in enumerate((low, high)):
                prior = self.params["blend"][i, :, j].float()
                coeff = prior[:,None,:5] + .4 * level[:,:,None] * prior[:,None,5:]
                if j:
                    innovation = x - mean - prediction * nominal
                    x.mul_(1. + coeff[:,:,0,None])
                    x.addcmul_(innovation, coeff[:,:,2,None])
                    del innovation
                else:
                    x.mul_(1. + coeff[:,:,0,None])
                x.addcmul_(prediction, coeff[:,:,1,None])
                x.addcmul_(prediction.roll(1,1), coeff[:,:,3,None])
                x.addcmul_(prediction.roll(-1,1), coeff[:,:,4,None])
        if self.fit_filters & 1:
            gain = self.params["adjust"][i].transpose(1,2).reshape(16,2).float()
            low.mul_(gain[:,0,None,None])
            high.mul_(gain[:,1,None,None])

    def transmit_saving(self, score, error, step, band, valid):
        """Exact quadratic gain of the fitted, rounded transfer slope.

        Use the decoder's neighbor mixture and the same regression and
        int8 clipping as transfer_rows. A bad transfer can increase error.
        """
        dot = (error * step).sum(-1)
        energy = step.square().sum(-1)
        w = score / score[:,4:-4].mean(-1,True).clamp_min(1.e-8)
        w = w.sqrt().clamp(.25,4.).repeat(2,1) * valid
        def pool(value):
            return value.new_zeros(16,3).scatter_add_(1,band,value)
        size = pool(w)
        coeff = pool(w*dot) / pool(w*energy).clamp_min(1.e-8) * (size/(size+3))
        coeff = (coeff.nan_to_num().clamp(-.15,1.25)*100).round() / 100
        slope = coeff.gather(1,band) * self.repeat_mix * valid
        return slope * (2*dot - slope*energy)

    def transmit_layer(self, i, pair, prediction, codes, fixed, graph, score, pos, fill):
        # Decode the actual PQ rows, including the rounded gain and codebook
        # projection. Keep only one dense layer of counterfactuals at a time.
        h, t, k, v = codes
        mean = self.params["mean"][i,:,None].float()
        basis = self.params["basis"][i].float()
        base = prediction * fill + mean
        low = base.clone()
        high = base.clone()
        high[h,t] = prediction[h,t] + rotary(k,t,True)
        high[h+8,t] = prediction[h+8,t] + v.float()
        if self.transmit_filter:
            self.transmit_blend(i, prediction, low, high, mean)
        target = torch.cat((rotary(pair[0][0],pos,True), pair[1][0].float()))
        error = (target-low) @ basis
        energy = error.square().sum(-1)
        direct = ((target-high) @ basis).square().sum(-1)
        del target, low
        saving = 0.
        if graph is not None:
            # Only frozen PQ rows can donate. The current candidate can
            # neither copy itself nor depend on a row that may be evicted.
            delta, band, valid = neighbor_average(self,fixed,*graph,high.sub_(base))
            valid[:,:4] = valid[:,-4:] = False
            saving = self.transmit_saving(score,error,delta @ basis,band,valid)
        # At fixed support the benefit is ||e-cd||^2 - ||e_PQ||^2.
        # rank already includes a norm prior. Retain it and estimate the
        # *fraction* recoverable by PQ after donor reconstruction.
        floor = energy[:,4:-4].mean(-1,True).clamp_min(1.e-8) * .05
        gain = (energy - self.transmit_donor*saving - direct) / energy.maximum(floor)
        k, v = gain.chunk(2,dim=0)
        return self.transmit_key*k + (1-self.transmit_key)*v

    def transmit_plan(self, kv, scores, payload, rank, wanted):
        ((fields,side), extra) = payload
        _, active, pieces = self.expand_rows(payload)
        n = active.size(-1)
        fixed = torch.zeros_like(active)
        count = min(wanted-1, max(0,int(self.transmit_fixed*wanted)))
        if count:
            idx = rank.masked_fill(~active,-1).flatten().topk(count,sorted=False).indices
            fixed.view(-1)[idx] = True
        graph = None
        if self.transmit_donor and self.repeat_mix and count:
            graph = nearby_contexts(self,side,fixed)
        pos = torch.arange(n,device=active.device)
        fill = rank.new_tensor([.1*self.fill]*8 + [self.vfill]*8)[:,None,None]
        merit = torch.empty_like(rank)
        for i, prediction in enumerate(shared(self,side)):
            merit[i] = self.transmit_layer(i,kv[i],prediction,pieces[i],fixed[i],
                                           graph,scores[i],pos,fill)
        del graph, pieces
        # Within each head, interpolate replay and observed marginal gain
        # geometrically. Restrict corrections for small or noisy samples.
        free = active & ~fixed
        merit = merit.nan_to_num(nan=0.,posinf=0.,neginf=0.).clamp(0.,2.)
        total = (merit*free).sum(-1,True)
        size = free.sum(-1,True)
        center = (total+2.) / (size+5.)
        factor = (merit/center).clamp(.18,2.5).pow(.5*self.transmit_strength)
        # Frozen donors outrank free rows since sqrt(2.5) < 2. A tight
        # archive-size fallback can still trim donors in priority order.
        priority = rank.clamp_min(1.e-20) * torch.where(fixed,2.,factor)
        priority.masked_fill_(~active,-1.)
        take = priority.flatten().topk(wanted,sorted=False).indices
        selected = torch.zeros_like(active)
        selected.view(-1)[take] = True
        if self.transmit_trace:
            old = torch.zeros_like(active)
            old.view(-1)[rank.flatten().topk(wanted,sorted=False).indices] = True
            print("transmit",wanted,count,int((selected & ~old).sum()),
                  int((fixed & ~selected).sum()),float(merit[free].mean()))
        rank.copy_(priority)

        # The existing entropy coder consumes PQ symbols in increasing flat
        # index order. Thin the provisional stream with exactly the same
        # permutation for both symbols and the pair of 4-bit gains.
        _, edge, step, _, kc, vc, packed = fields
        flags = selected.cpu().numpy()
        keep = torch.from_numpy(flags[active.cpu().numpy()])
        if int(keep.sum()) != wanted:
            raise ValueError("invalid transmit support")
        counts = flags.sum(axis=-1).tolist()
        mask = standardize_bytes(zlib.compress(np.packbits(flags),1))
        gain = standardize_bytes(zlib.decompress(packed.numpy()))[keep]
        packed = standardize_bytes(zlib.compress(gain.numpy(),1))
        fields = counts, edge, step, mask, kc[keep], vc[keep], packed
        return ((fields,side),extra)

'''


def apply_transmit(raw):
    raw = swap(raw, "    def allocate(", METHODS + "    def allocate(")
    # Leave the original archive-size check in control. Only the first
    # attempt can exceed the requested number of rows internally.
    raw = swap(raw, """        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)""",
               """        wanted = rows
        if self.transmit_strength and self.transmit_pool > 1 and rows > 1:
            if not 0. <= self.transmit_strength <= 1.:
                raise ValueError("transmit_strength must be between 0 and 1")
            rows = min(288*(n-8)-count, int(rows*self.transmit_pool))
        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)""")
    raw = swap(raw, """            payload = (((counts, edge, step, mask, kc, vc, packed), side), extra)
            buf = io.BytesIO()""",
               """            payload = (((counts, edge, step, mask, kc, vc, packed), side), extra)
            if rows > wanted:
                payload = self.transmit_plan(kv, scores, payload, rank, wanted)
                rows = wanted
            buf = io.BytesIO()""")
    compile(raw, "compress.py", "exec")
    return raw


def program():
    parent = SUB / PARENT
    code = (parent / "compress.py").read_bytes()
    if sha256(code).hexdigest() != CODE or sha256((parent/"assets.pt").read_bytes()).hexdigest() != ASSET:
        raise ValueError("asp_dynamic source or assets changed")
    raw = apply_transmit(code.decode())
    if len(raw.encode()) > 2**20:
        raise ValueError("compress.py exceeds submission size")
    return raw


if __name__ == "__main__":
    code_only("asp_transmit", program(), PARENT)
