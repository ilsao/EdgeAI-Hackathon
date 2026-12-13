"""Build asp_prune from the frozen asp_dynamic submission.

Use the existing screen or choices worker with fast=False. prune_rate=0
disables every change to the logical and serialized packets. Positive rates
choose a subset of tokens to remove from both the latent and scale streams.
A small packed bitmap records holes. 'whole' removes all PQ rows there.
'mask' allows high-value PQ rows to buy back attention visibility. 'copy'
retains visibility using only reconstructed dictionary estimates.

prune_reinvest=0 saves the entire estimated rate. Positive values trade
some of the saved bytes for extra PQ rows within the same article. Evaluate
using actual torch.save bytes. The entropy estimate is not a hard byte cap.
"""
from hashlib import sha256

from build import SUB, swap
from field_build import code_only


PARENT = "asp_dynamic"
CODE = "405c4e319b1f4a63724cd4542eb277d2bceadbc90ee1254fb58695b13f9d9b8e"
ASSET = "f61f8d11032209da7e19fb156e1b2b039225e260ab5e01b12a13acc3149b2867"


HELPERS = '''

def prune_read(blob, n):
    # The stream contains the mode, number of dictionary bands, a bit per
    # token and optionally one uint16 literal index per missing token/band.
    raw = zlib.decompress(blob.numpy())
    mode, bands = raw[:2]
    end = 2 + (n + 7)//8
    keep = np.unpackbits(np.frombuffer(raw[2:end], dtype=np.uint8), count=n)
    keep = torch.from_numpy(keep.astype(bool))
    if mode == 2:
        return mode, keep, None
    refs = np.frombuffer(raw[end:], dtype="<u2").astype(np.int64)
    return mode, keep, torch.from_numpy(refs.reshape(-1, bands))


def prune_expand(code, step, layout):
    """Expand compact literals using only charged metadata, with no links
    between omitted positions. Copy both the integer symbols and scales
    verbatim. This is bit-exact for the PQ entropy coder's context search.
    """
    mode, keep, refs = layout
    compact = keep.long().cumsum(0) - 1
    if mode == 2:
        # Masked placeholders stabilize decoder-side local statistics. They
        # are never visible to attention or available as PQ donors.
        return code[compact], step[compact]
    bands = refs.shape[1]
    at = compact[refs]
    col = torch.arange(bands)
    def expand(x):
        data = x.view(len(x), bands, -1)
        out = x.new_empty((len(keep), bands, data.size(-1)))
        out[keep] = data
        out[~keep] = data[at, col]
        return out.flatten(1)
    return expand(code), expand(step)


def prune_project(side, layout):
    keep = layout[1]
    return prune_expand(side[0][keep], side[1][keep], layout)


def prune_bytes(code):
    # Charge the selected conditional nibble distribution, plus the mean
    # side information for the parent, literal class and four FP16 scales.
    digits, cls, hist, blob = latent_plan(code)
    prob = nibble_model(hist)[latent_classes(cls), digits]
    symbol = (12. - prob.float().log2()).sum(1) / 8.
    return symbol + 5.5 + blob.numel()/len(code)


'''


METHODS = '''
    prune_rate = .08
    prune_mode = "mask"
    prune_bands = 4
    prune_reinvest = .65
    prune_power = 1.6
    prune_pq_error = .55
    prune_ceiling = 0.
    prune_tail = 32
    prune_trace = False

    def prune_dictionary(self, x, trial, locked):
        """Find a product of actual retained latent rows, without fitting
        per-token residuals. Each band has its own donor and exact scale.
        """
        bands = self.prune_bands
        if bands not in (1, 2, 4):
            raise ValueError("prune_bands must be 1, 2 or 4")
        z = x.view(len(x),bands,-1)
        literal = z[locked].transpose(0,1).contiguous()
        # Compare squared distances under the shared projection. Normalize
        # before multiplying in half precision to bound the dot products.
        scale = z.abs().amax((0,2)).clamp_min(1.e-6).view(bands,1,1)
        keys = (literal/scale).half().transpose(1,2).contiguous()
        norm = (literal/scale).square().sum(-1)
        choices = []
        for block in z[trial].split(256):
            query = (block.transpose(0,1)/scale).half()
            score = (query @ keys).float()*2 - norm[:,None]
            choices.append(score.argmax(2).T)
        refs = locked[torch.cat(choices)]
        band = torch.arange(bands,device=x.device)
        return refs, z[refs,band].flatten(1)

    def prune_losses(self, residual, trial, x, proxy, mode):
        """Conditional distortion on each head under the two latent states.

        Let e be the residual around the full shared prediction a. The
        uncoded error is e + (1-f)a, where f denotes the K/V fill factors.
        Dropping the latent changes that error by f(a-b) and shifts a PQ
        target by a-b. Approximate PQ distortion by a fixed fraction of the
        target energy in the calibrated projection. Retain cross-terms.
        """
        fill = x.new_tensor([.1*self.fill]*8+[self.vfill]*8)[:,None,None]
        old = x[trial].bfloat16()
        new = proxy.bfloat16() if proxy is not None else None
        low_cost, high_cost = [], []
        def power(y):
            return y.square().mean(-1).view(2,8,-1).mean(0)
        for i, (key, value) in enumerate(residual):
            r = torch.cat((rotary(key[0].index_select(1,trial),trial,True),
                           value[0].index_select(1,trial).float()))
            r -= self.params["mean"][i,:,None].float()
            e = (r @ self.params["basis"][i].float()) / self.params["rms"][i,:,None]
            matrix = self.params["map"][i].T
            a = (old @ matrix).view(len(trial),16,128).transpose(0,1).float()
            unpaid = e + (1-fill)*a
            d0 = power(unpaid)
            d1 = self.prune_pq_error*power(e)
            base = (d0-d1).maximum(.20*d0).clamp_min(1.e-6)
            if mode != 2:
                b = (new @ matrix).view(len(trial),16,128).transpose(0,1).float()
                delta = a-b
                high = self.prune_pq_error*power(e+delta) - d1
            else:
                high = torch.zeros_like(base)
            if mode == 0:
                low = power(unpaid+fill*delta)-d0
            else:
                # The cost of losing access altogether includes an
                # allowance for the attention normalization change.
                low = (power(e+a)-d0).clamp_min(0) + .25*d0
            low_cost.append((low/base).clamp(-.25,12.))
            high_cost.append((high/base).clamp(-.25,12.))
        return torch.stack(low_cost), torch.stack(high_cost)

    def prune_plan(self, residual, side, rank, rows, picked):
        """Joint Lagrangian allocation of common and individual rows.

        Measure utility in units of the marginal PQ slot. For each head q
        is its ordinary bid. Losing the common code increases the uncoded
        cost by u and the PQ cost by v. Its new bid is q'=q+u-v. At unit
        price, retiring the common code therefore costs
          sum_h [u + max(0,q-1) - max(0,q'-1)].
        Rank this loss per entropy byte saved, then clear the revised PQ
        market once globally. All decisions use the article prefix only.
        """
        mode = ("copy","mask","whole").index(self.prune_mode)
        n = rank.size(2)
        if self.old_wire or not (self.batch_pq and self.batch_encode):
            raise ValueError("pruning requires the parallel batch codec")
        if not (0 < self.prune_rate <= .5 and self.prune_power > 0 and
                0 <= self.prune_reinvest <= 1 and 0 <= self.prune_pq_error < 1):
            raise ValueError("invalid pruning controls")
        eligible = torch.ones(n,device=rank.device,dtype=torch.bool)
        eligible[:4] = eligible[-max(4,int(self.prune_tail)):] = False
        eligible[picked % n] = False
        available = int(eligible.sum())
        limit = min(int(n*self.prune_rate), available)
        if not limit:
            return side, rank, rows, None
        price = rank.flatten().topk(rows,sorted=False).values.amin().clamp_min(1.e-9)
        q = (rank.clamp_min(0)/price).clamp_max(32.).pow(self.prune_power)
        # Keep a stable dictionary outside the trial set. Count the demand
        # of distinct heads, tempering the effect of a single large bid.
        demand = (q/(1.+q)).sum((0,1))
        count = min(available, int(n*min(.75,max(.35,3*self.prune_rate))))
        trial = demand.masked_fill(~eligible,torch.inf).topk(count,largest=False).indices
        x = normalized(self,side) * self.params["sigma"]
        refs, proxy = None, None
        if mode != 2:
            literal = torch.ones_like(eligible)
            literal[trial] = False
            literal[:4] = literal[-4:] = False
            locked = literal.nonzero().flatten()
            refs, proxy = self.prune_dictionary(x,trial,locked)
        low, high = self.prune_losses(residual,trial,x,proxy,mode)
        bid = q[:,:,trial]
        new = (bid*(1.+low-high)).clamp_min(0) if mode != 2 else torch.zeros_like(bid)
        loss = (bid*low + (bid-1).relu() - (new-1).relu()).sum((0,1))
        rate = prune_bytes(side[0])[trial]
        saving = (rate - (2*refs.size(1) if refs is not None else 0.)).clamp_min(.1)
        regret = loss * self.price / saving
        chosen = regret.topk(limit,largest=False,sorted=False).indices
        if self.prune_ceiling > 0:
            chosen = chosen[regret[chosen] <= self.prune_ceiling]
        if not chosen.numel():
            return side,rank,rows,None
        holes, order = trial[chosen].sort()
        chosen = chosen[order]
        live = torch.ones_like(eligible)
        live[holes] = False
        keep = live.cpu()
        bands = 0 if refs is None else refs.size(1)
        header = bytes((mode,bands)) + np.packbits(keep.numpy()).tobytes()
        links = b"" if refs is None else refs[chosen].cpu().numpy().astype("<u2").tobytes()
        blob = standardize_bytes(zlib.compress(header + links,1))
        saved = float(rate[chosen].sum()) - blob.numel() - 256
        if saved <= 0:
            return side,rank,rows,None
        compact = prune_project(side,prune_read(blob,n))
        # Preserve all detail exclusions. A completely retired position
        # cannot buy a residual. Other positions can compete immediately.
        if mode == 2:
            rank[:,:,holes] = -1
        else:
            gain = (1.+low[:,:,chosen]-high[:,:,chosen]).clamp(.05,8.)
            rank[:,:,holes] *= gain.pow(1./self.prune_power)
        more = int(saved*self.prune_reinvest/self.price)
        if self.prune_trace:
            after = torch.zeros_like(rank,dtype=torch.bool)
            after.view(-1)[rank.flatten().topk(rows+more,sorted=False).indices] = True
            protected = after[:,:,holes].sum((0,1))
            print("prune",self.prune_mode,n,len(holes),int((protected==0).sum()),
                  int(protected.sum()),blob.numel(),round(saved),more,
                  round(float(regret[chosen].mean()),3))
        return compact,rank,rows+more,blob

'''


def allocation(raw):
    raw = swap(raw, "    def allocate(", METHODS + "    def allocate(")
    raw = swap(raw, "        core = self.allocate(", "        core, prune_blob = self.allocate(")
    raw = swap(raw, """        del residual
        expanded = self.expand_rows(core)""",
               """        del residual
        side = core[0][1]
        layout = None if prune_blob is None else prune_read(prune_blob, ids.numel())
        expanded = self.expand_rows(core)""")
    raw = swap(raw, """            payload = replace(payload, side2)
            if self.postfit:""",
               """            if layout is not None:
                # The anchor codes also change during Lloyd refinement.
                # Re-impute the missing positions before every later fit.
                side2 = prune_project(side2,layout)
            payload = replace(payload, side2)
            if self.postfit:""")
    raw = swap(raw, """        return payload, coeff

    @torch.inference_mode()
    def decompress""", """        if prune_blob is not None:
            payload = replace(payload, (*payload[0][0][1], prune_blob))
        return payload, coeff

    @torch.inference_mode()
    def decompress""")
    raw = swap(raw, """        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)""",
               """        blob = None
        if self.prune_rate:
            side, rank, rows, blob = self.prune_plan(residual,side,rank,rows,picked)
        update = (kv,side) if blob is not None and self.prune_mode != "whole" else None
        while True:
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows, update)""")
    raw = swap(raw, """            if buf.tell() + offset_cost <= limit:
                return payload""",
               """            if buf.tell() + offset_cost <= limit:
                return payload, blob""")
    raw = swap(raw, "    def pack(self, kv, scores, rows):",
               "    def pack(self, kv, scores, rows, update=None):")
    raw = swap(raw, """        for pair, ids in zip(kv, idx.split([sum(row) for row in counts])):""",
               """        if update is not None:
            source, side = update
            estimates = predicted(self,side)
        for i, (pair, ids) in enumerate(zip(kv,idx.split([sum(row) for row in counts]))):""")
    raw = swap(raw, """            gathered.append(torch.stack([x[0, h, t] for x in pair], 1))""",
               """            if update is None:
                gathered.append(torch.stack([x[0, h, t] for x in pair], 1))
            else:
                # The PQ encoder's target is the original KV minus the
                # estimate from the actual compact dictionary, not the
                # discarded latent. Never mutate shared preparation data.
                gathered.append(torch.stack([
                    (x[0,h,t].float()-estimate[h,t]).bfloat16()
                    for x,estimate in zip(source[i],next(estimates))
                ],1))""")
    return raw


def wire(raw):
    raw = swap(raw, "def fast_wire(obj, payload):", HELPERS + "def fast_wire(obj, payload):")
    raw = swap(raw, """    ((fields, (code, step)), (idx, detail, scale)), (shift, shift_scale) = payload
    counts, edge, s, mask, k, v, gains = fields""",
               """    ((fields, side), (idx, detail, scale)), (shift, shift_scale) = payload
    code, step = side[:2]
    counts, edge, s, mask, k, v, gains = fields""")
    raw = swap(raw, """    steps = scale_encode(s, step, scale)
    pred = boundary_prediction(obj.params["predictor"], n, s)""",
               """    # PQ context coding used the imputed full sequence.
    # Only the compact subset goes into the scale and latent bitstreams.
    if len(side) == 3:
        _, keep, _ = prune_read(side[2],n)
        code, step = code[keep], step[keep]
    steps = scale_encode(s, step, scale)
    pred = boundary_prediction(obj.params["predictor"], n, s)""")
    raw = swap(raw, "    latent = handoff(latent_encode(code, lanes=lanes, bank=bank))",
               """    latent = handoff(latent_encode(code, lanes=lanes, bank=bank))
    if len(side) == 3:
        latent = (*latent,side[2])""")
    raw = swap(raw, """    side = unpack_bytes(code, torch.uint8, (-1, 128), bank)
    sparse = mask_decode(counts, n, mask, bank)
    s, step, scale = scale_decode(steps, n)""",
               """    compact = len(code) == 6
    side = unpack_bytes(code[:5] if compact else code, torch.uint8, (-1, 128), bank)
    sparse = mask_decode(counts, n, mask, bank)
    s, step, scale = scale_decode(steps, len(side))
    if compact:
        side, step = prune_expand(side,step,prune_read(code[5],n))
    full_side = (side,step,code[5]) if compact else (side,step)""")
    raw = swap(raw, """            (fields, (side, step)),
            (idx, detail, scale),""", """            (fields, full_side),
            (idx, detail, scale),""")
    raw = swap(raw, """        layers = self.recover(payload)
        if self.repeat_mix:""",
               """        side = payload[0][0][1]
        layout = None
        if len(side) == 3:
            layout = prune_read(side[2],len(side[0]))
            payload = replace(payload,side[:2])
        layers = self.recover(payload)
        if layout is not None and layout[0]:
            visible = layout[1].cuda()[None,None,:] | coded_mask(payload)
            for i, (_,_,mask) in enumerate(layers):
                mask.copy_(visible[i:i+1])
        if self.repeat_mix:""")
    return raw


def apply_prune(raw):
    code = wire(allocation(raw))
    compile(code,"compress.py","exec")
    return code


def program():
    parent = SUB / PARENT
    code = (parent / "compress.py").read_bytes()
    if sha256(code).hexdigest() != CODE or sha256((parent / "assets.pt").read_bytes()).hexdigest() != ASSET:
        raise ValueError("asp_dynamic source or assets changed")
    result = apply_prune(code.decode())
    if len(result.encode()) > 2**20:
        raise ValueError("compress.py exceeds submission limit")
    return result


if __name__ == "__main__":
    code_only("asp_prune",program(),PARENT)
