"""Smooth residual policy for unknown future queries, in bytes per prefix token.

High-affinity probe constraints take precedence in the complete chat branch.
Only the encoder uses prefix statistics. No task label reaches the codec.
"""
import json
import sys
from build import SUB,swap
from field_build import code_only
from freeze import fixed

POLICY='''
    narrative_rate = 510.
    symbol_rate = 510.
    free_rate = 315.
    copy_rate = 120.
    regular_rate = 210.
    rare_knee = .16
    rare_width = .08
    digit_scale = .009
    coverage = 0.
    def prefix_rate(self, groups, cls, fitted):
        if fitted:
            return self.residual_budget
        # Use repetition at different orders to distinguish repeated symbols
        # in new combinations from predictable multiword runs.
        def repeats(g):
            return (torch.bincount(g,minlength=len(g))[g]>=3).float().mean()
        def unit(x):
            return x.clamp(0.,1.)
        mono,pair,seq=(repeats(groups[i]) for i in (0,1,3))
        digit=(cls==1).float().mean()
        # Prose with few literals can need any of several distant passages.
        # Protect unfamiliar strings of numbers even when unigrams repeat.
        varied=unit((1.-mono-self.rare_knee)/self.rare_width)
        template=unit((pair-.37)/.32)
        redundant=unit((seq-.045)/.25)
        numeric=unit((digit-.34)/.10)*unit((.99-pair)/.06)
        prose=unit(2.-digit/self.digit_scale)*(1.-unit((pair-.37)/.18))
        request=self.regular_rate+(self.free_rate-self.regular_rate)*varied
        price=request+(self.copy_rate-request)*template
        price=price+(self.copy_rate-price)*redundant
        price=price+(self.narrative_rate-price)*prose
        price=price+(self.symbol_rate-price)*numeric
        return float(price)
'''

def adapt(code):
    code=swap(code,"    def allocate(",POLICY+"    def allocate(")
    code=swap(code,"        rows = max(1, int((self.residual_budget*n-self.overhead-138*count)/self.price))",
              """        rate=self.prefix_rate(groups,cls,track is not None)
        rows = max(1, int((rate*n-self.overhead-138*count)/self.price))""")
    code=swap(code,"        scale = scale * (strength*self.field_gain)",
              """        strength=strength*(self.field_gain + self.coverage*max(0.,1.-rate/self.residual_budget))
        scale = scale * strength""")
    return code

def generate(spec):
    for name,item in spec.items():
        parent=item.get('parent','asp_passage')
        raw=(SUB/parent/"compress.py").read_text()
        code=fixed(adapt(raw),item["opts"])
        if (SUB/name/"compress.py").exists():assert (SUB/name/"compress.py").read_text()==code
        code_only(name,code,parent)

if __name__=="__main__":
    generate(json.loads(sys.argv[1]))
