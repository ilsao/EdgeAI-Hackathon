"""Guard baseline information on irregular passages. Discount predictable repetition."""
from build import swap,SUB
from field_build import code_only
from freeze import fixed
import json, sys

def edit(code):
    # Remove predictable units of a document before estimating the residual rate.
    code=swap(code,"    repeat_mix = 1.0","""    repeat_mix = 1.0
    copy_start = .18
    copy_span = .45
    copy_rebate = 235.
    residual_floor = 150.
    prior_rebate = 0.
    opaque_bonus = 0.
    degree_power = 1.
    min_lex = 0.
    def rate(self, groups, cls, scores):
        g=groups[3]
        repeated=(torch.bincount(g,minlength=len(g))[g]>=3).float().mean()
        x=((repeated-self.copy_start)/self.copy_span).clamp(0.,1.)
        cost=self.residual_budget-self.copy_rebate*x
        if self.prior_rebate or self.opaque_bonus:
            boost=torch.where(cls[4:-4]>0,2.,1.)
            p=(self.select(scores,.5)[:,:,4:-4]*boost).clamp_min(1.e-12)
            # Normalized effective number of relevant entries, the
            # exponentiated negative Renyi divergence of order 1/2.
            rel=p.sqrt().mean().square()/p.mean()
            digit=(cls==1).float().mean()
            lexical=(2.-digit/.009).clamp(0,1)*(1.-x)
            opaque=((digit-.32)/.16).clamp(0,1)*(1.-x)
            tail=(1.-((rel-.24)/.12).clamp(0,1)).pow(self.degree_power)
            tail=torch.maximum(tail,((digit-.01)/.05).clamp(0.,1.)*.6)
            reduced=tail*(1.-lexical*self.min_lex)
            cost=cost+(self.opaque_bonus*opaque-self.prior_rebate*reduced)*(1.-x)
        return max(self.residual_floor,float(cost))""")
    code=swap(code,"self.residual_budget*n-self.overhead","self.rate(groups,cls,scores)*n-self.overhead")
    return code

def coast(name,spec):
    parent=spec.get("parent","asp_sail")
    code=edit((SUB/parent/"compress.py").read_text())
    code=fixed(code,spec["opts"])
    if (SUB/name/"compress.py").exists():
        assert (SUB/name/"compress.py").read_text()==code
    code_only(name,code,parent)

if __name__=="__main__":
    for name,spec in json.loads(sys.argv[1]).items():
        coast(name,spec)
