"""Encoder-only angular and gain-aware product quantization."""
from build import SUB,swap
from field_build import code_only

METHODS='''
    angular = 1
    angular_shrink = 0.0
    angular_alpha = 0.65
    angular_floor = 0.87
    angular_k = 1.0
    angular_v = 1.0
    angular_norm = 0.2

    def directional_assign(self,q,book,scales,j):
        # Within each group the whitening scale changes the metric. Given
        # a shared scalar g, find the product code minimizing ||x - g c||^2.
        # For fixed c the least-squares optimum g is <x,c>/||c||^2.
        batch,groups,_,width=q.shape
        side=(self.angular_k,self.angular_v)[j]
        if side and self.angular_alpha:
            scale=scales[:,:groups*width].view(batch,width,groups).transpose(1,2)
            scale=scale.clamp_min(1.e-6).pow(self.angular_alpha*side)
            book=book*scale[:,:,None]
            q=q*scale[:,:,None]
        b2=book.square().sum(-1)[:,:,None]
        xy=q @ book.transpose(-1,-2)
        ix=(2*xy-b2).argmax(-1,True)
        if side and self.angular:
            yy=q.square().sum((1,3))[:,None,:,None]
            for it in range(self.angular):
                cross=xy.gather(3,ix).sum(1,True)
                denom=b2.expand_as(xy).gather(3,ix).sum(1,True).clamp_min(1.e-6)
                optimum=cross/denom
                norm=(yy/denom).sqrt()
                gain=optimum.lerp(norm,self.angular_norm).clamp(self.angular_floor,1.9)
                ix=(2*xy-b2*gain).argmax(-1,True)
        return ix.squeeze(-1).transpose(1,2)
'''

def apply(raw):
    raw=swap(raw,"    batch_pq = True",METHODS+"    batch_pq = True")
    raw=swap(raw,"""                bias = book.square().sum(-1)[:, :, None]
                sym = (2 * (q @ book.transpose(-1, -2)) - bias).argmax(-1).transpose(1, 2)""",
        """                sym = self.directional_assign(q,book,p["scale"][layer,slot].float(),j)""")
    raw=swap(raw,"""                gains.append((gain * 96).round().clamp(1, 255).byte())""",
        """                if self.angular_shrink:
                    dot = (raw*approx).sum(-1)
                    opt = (dot/approx.square().sum(-1).clamp_min(1.e-6)).clamp_min(.5)
                    gain = gain.lerp(opt, self.angular_shrink*(self.angular_k,self.angular_v)[j])
                gains.append((gain * 96).round().clamp(1, 255).byte())""")
    return raw

if __name__=="__main__":
    code_only("asp_angle",apply((SUB/"asp_bridge"/"compress.py").read_text()),"asp_bridge")
