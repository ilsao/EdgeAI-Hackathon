"""Control per-report rates using dispersion of the full replay signal."""
import json,sys
from build import SUB,swap
from freeze import fixed
from field_build import code_only
from guide_build import apply as guide
from adaptive_build import adaptive
from direct_build import apply_direct
from extended_build import apply_extended

DISPERSION = """    # The arithmetic/geometric ratio estimates how much of the document
    # can be described with a small set of high-impact refinement rows.
    log_low = -2.19
    log_high = -2.06
    lexical = .0
    lexical_knee = .02
    regular_rate = 0.
    prose_floor = 0.
    thin_factor = 0.
    cut_literal = .0
    dense_knee = .38
    dense_width = .09
    def complexity(self,ids,groups,scores):
        x=ids.flatten().cpu().clamp_max(len(self.tclass)-1)
        tag=self.tclass[x]
        digit=float((tag==1).float().mean())
        field,prose,redundancy,compact,pure,ambiguity=self.structure(ids,groups)
        raw=self.select(scores,.5)[:,:,4:-4]
        s=torch.where(tag.cuda()[None,None,4:-4]>0,raw*2,raw).clamp_min(1e-12)
        relative=float(s.log().mean()-s.mean().log())
        def ramp(t):
            return max(0.,min(1.,t))
        wide=ramp((relative-self.log_low)/(self.log_high-self.log_low))
        # An alternative indicator when very few digits and little repetition
        # suggest unstructured text even if replay is locally very confident.
        lexical=ramp(2.-digit/self.lexical_knee)*(1.-compact)
        wide=max(self.prose_floor,wide,lexical*self.lexical)
        pure=ramp((digit-self.dense_knee)/self.dense_width)*ramp((.6-redundancy)/.20)
        fragile=wide*(1.-self.cut_literal*ramp(digit/.08))
        protected=max(fragile,pure)
        return field,protected,redundancy,compact,pure,ambiguity
"""

def wave(raw):
    code=adaptive(guide(raw))
    code=swap(code,"    def structure(self,ids,groups):",DISPERSION+"\n    def structure(self,ids,groups):")
    a=code.index("        factors=self.structure(ids,groups)")
    b=code.index("        core = self.allocate(",a)
    code=code[:a]+"""        scores, side, residual = self.prepare(kv, queries, info)
        factors=self.complexity(ids,groups,scores)
        field,prose,redundancy,compact,pure,ambiguity=factors
        level=self.dynamic_gain+field*self.structure_change+prose*self.prose_change
"""+code[b:]
    code=swap(code,"        rate=max(self.min_rate,rate)","""        rate+=self.regular_rate*(1.-compact)*min(1.,field+.5*ambiguity)*(1.-prose)
        rate=max(self.min_rate,rate)
        if reserve<1.0:
            reserve=0.""")
    code=swap(code,"        gain=self.field_gain*((1-self.field_route)+self.field_route*field)","""        gain=self.field_gain*((1-self.field_route)+self.field_route*field)*(1.-prose)""")
    code=swap(code,"        rank = rank * boost\n","""        rank = rank * boost
        if self.thin_factor:
            rank = rank * (boost**(self.thin_factor*(1.-prose)))\n""")
    return code

def build(name,recipe):
    parent=recipe.get("parent","asp_dynamic")
    raw=(SUB/parent/"compress.py").read_text()
    raw=wave(raw)
    if recipe.get('direct',True):
        raw=apply_direct(raw)
        if recipe.get('extend',True):
            raw=apply_extended(raw)
            raw=swap(raw,"range(min(16, obj.direct_steps))","range(min(32, obj.direct_steps))")
    raw=fixed(raw,recipe['opts'])
    if (SUB/name/"compress.py").exists():
        assert (SUB/name/"compress.py").read_text()==raw
    code_only(name,raw,parent)

if __name__=="__main__":
    for name,recipe in json.loads(sys.argv[1]).items():
        build(name,recipe)
