"""Allocate bits to locally unpredictable symbols in a repeated scaffold."""
import os
from build import swap,SUB

METHODS = '''
    originality = 0.65
    spread = 0.55
    letter = 0.70
    rarity = 0.25
    tail = 0.22
    density = 0.0
    head_bias = 0.
    share = 0.
    priority_mix = 0.

    def field_priority(self, ids, groups, cls):
        # LOO self-information of an occurrence given 1, 2 or 4 previous tokens.
        n = ids.numel()
        def occurrences(index):
            return torch.zeros(n, device=ids.device).scatter_add_(
                0, index, torch.ones(n, device=ids.device))[index]
        sym, bi, quad, octet, more = [occurrences(g) for g in groups]
        # Novel continuation under a repeated prefix. Absolute rarity applies
        # to short items that occur only once in a vocabulary-rich field.
        def novelty(prefix, joint):
            return ((prefix / joint).clamp_min(1).log() / 4.).clamp_max(1.)
        feat = torch.stack([
            novelty(sym.roll(1), bi),novelty(bi.roll(2), quad),novelty(quad.roll(4),octet)])
        info = feat[0]*.6 + feat[1]*.25 + feat[2]*.15
        info = info + self.rarity * sym.rsqrt()
        tag = (cls == 1).float() + self.letter * (cls == 2)
        near = (0.65*tag.roll(1)+0.35*tag.roll(-1))
        info = info * (.4 + .6 * torch.maximum(tag,near))
        boundary = tag * (1-tag.roll(-1))
        g = self.originality*info + self.spread*near*(1-.8*tag) + self.tail*boundary
        # Longer almost-identical scaffolds are less costly per kept row
        # because of conditional coding. Permit a continuous rate response.
        fraction = ((cls == 1).float().mean() * 4).clamp(0,1)
        return g,fraction
'''
def program(parent="asp_batch",raw=None):
    old=(SUB/parent/"compress.py").read_text() if raw is None else raw
    old=swap(old,"    postfit = True","    postfit = False")
    old=swap(old,"    def allocate(",METHODS+"    def allocate(")
    return swap(old,'        rank = share_budget(rank, groups, self.repeat_discount)','''        extra_rank, fraction = self.field_priority(ids, groups, cls)
        rows = max(1, int(rows * (1 + self.density * (float(fraction) - .36))))
        scale = extra_rank - extra_rank.mean()
        if self.head_bias:
            role = (scores[:,:,4:-4] * scale[4:-4]).mean(-1,True) / scores[:,:,4:-4].mean(-1,True).clamp_min(1e-8)
            scale = scale + self.head_bias * role.clamp(-.35,.35)
        if self.priority_mix:
            # Sparse high-impact roles receive a floor on per-symbol coverage.
            avg = rank.clamp_min(0).mean((0,1)).clamp_min(1.e-8)
            scale = scale + self.priority_mix * (avg.mean()/avg).log().clamp(-2,2)
        rank = rank * scale.clamp(-2.,2.).exp()
        rank = share_budget(rank, groups, self.repeat_discount + self.share * float(fraction))''')

def code_only(name,code,parent="asp_batch"):
    compile(code,"compress.py","exec")
    assert name.startswith("asp_")
    d=SUB/name
    d.mkdir(exist_ok=True)
    if not (d/"assets.pt").exists():
        os.link(SUB/parent/"assets.pt",d/"assets.pt")
    assert (d/"assets.pt").samefile(SUB/parent/"assets.pt")
    (d/"compress.py").write_text(code)
if __name__=="__main__":
    code_only("asp_field",program())
