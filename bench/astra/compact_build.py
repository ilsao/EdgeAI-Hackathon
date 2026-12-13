"""Rate-distortion ablation for the shared code and the exact-position fringe."""
from build import swap,SUB
from field_build import code_only

def apply(raw):
    raw=swap(raw,"    residual_budget = 294","""    residual_budget = 294
    edge_q = 15
    latent_rate = 1.
    sig_rate = 0.
    fringe = 4
    adaptive = 0.""")
    raw=swap(raw,"        edges = torch.stack(edge).float()", """        edges = torch.stack(edge).float()
        if self.edge_q < 127:
            return self.fringe_encode(edges, mask, counts, fields)""")
    raw=swap(raw,"    def serial_rows(self, payload):",'''    def fringe_encode(self, edges, mask, counts, fields):
        # The trailing keys and values have separate scales. Keep all sink rows
        # at high precision, tune the rest against the number of reinvested codes.
        limit = edges.new_full((1,1,1,8,1),127.)
        limit[..., self.fringe:,:] = self.edge_q
        step = (edges.abs().amax(-1,keepdim=True).clamp_min(1e-5)/limit).half()
        for _ in range(3):
            q = (edges/step).round().clamp(-limit,limit)
            fit = (q*edges).sum(-1,True)/q.square().sum(-1,True).clamp_min(1.)
            step = torch.where(limit<127,fit.clamp_min(1e-7).half(),step)
        q = (edges/step).round().clamp(-limit,limit).to(torch.int8)
        packed = standardize_bytes(zlib.compress(np.packbits(mask.cpu().numpy()), 1))
        return counts, q.cpu(), step.cpu(), packed, *fields

    def serial_rows(self, payload):''')
    raw=swap(raw,'''            payload = replace(payload, lloyd(codes + self.dz_step * dz))''','''            code = codes + self.dz_step * dz
            side2 = lloyd(code)
            if self.latent_rate != 1 or self.sig_rate:
                scale = side2[1].cuda().float()
                d = torch.arange(4,device=code.device)
                scale = (scale*self.latent_rate*(1 + self.sig_rate*(d-1.5)/3)).half()
                x = code.view(len(code),4,64)
                c = ((x/scale[:,:,None]).round().clamp(-7,8)+7).byte().flatten(1)
                side2 = ((c[:,::2]+16*c[:,1::2]).cpu(),scale.cpu())
            payload = replace(payload, side2)''')
    return raw

def program(parent="asp_swift"):
    return apply((SUB/parent/"compress.py").read_text())

if __name__=="__main__":
    code_only("asp_compact",program(),"asp_swift")
