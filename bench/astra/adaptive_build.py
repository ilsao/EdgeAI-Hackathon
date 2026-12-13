"""Build controlled and variable-budget candidates with the same prompt check."""
import json
import sys

from build import SUB,swap
from field_build import code_only
from freeze import fixed
from direct_build import apply_direct
from guide_build import apply as guide

def adaptive(code):
    code=swap(code,"    rate_limit = 2","""    rate_limit = 2
    opaqueness = 0.
    damp_digits = 24.
    redundancy_discount = .46
    dense_reserve = 0.
    min_rate = 160.
    mode = 0""")
    code=swap(code,"        return field,prose,redundancy","""        # The redundancy estimate is based on complete repeated 8-grams.
        # Reserve more capacity for low-redundancy prose and for opaque runs
        # of independent digits. Literal symbols also have a token prior.
        compact=ramp((redundancy-.04)/.54)
        pure=ramp((digit-.32)/.15)*ramp((.55-redundancy)/.22)
        regular=(1.-compact)*(1.-ramp((repetition-.35)/.28))
        if self.mode==1:
            prose=regular/(1.+self.damp_digits*digit)
        elif self.mode==2:
            prose=regular*np.exp(-self.damp_digits*digit).item()
        elif self.mode==3:
            prose=ramp((1.-self.damp_digits*digit)*2.)*regular
        # Cost of literals not predictable from shorter lexical histories.
        ambiguity=(1.-redundancy)*min(1.,4.*digit)
        return field,prose,redundancy,compact,pure,ambiguity""")
    code=code.replace("field,prose,redundancy=factors","field,prose,redundancy,compact,pure,ambiguity=factors")
    code=swap(code,"        rate=self.residual_budget+self.rate_rich*prose+self.rate_struct*redundancy","""        rate=self.residual_budget+self.rate_rich*prose+self.rate_struct*compact
        rate+=self.dense_reserve*pure+self.opaqueness*ambiguity
        rate=max(self.min_rate,rate)
        if self.redundancy_discount:
            reserve=reserve*(1-self.redundancy_discount*compact)""")
    code=swap(code,"    def compress(self,kv,queries,info):","    def compress(self, kv, queries, info):")
    return code

def build(name,spec):
    parent=spec["parent"]
    code=(SUB/parent/"compress.py").read_text()
    if spec.get("adaptive",True):
        code=adaptive(guide(code))
    if spec.get("direct",True):
        code=apply_direct(code)
    code=fixed(code,spec["opts"])
    if (SUB/name/"compress.py").exists():
        assert (SUB/name/"compress.py").read_text()==code
    code_only(name,code,parent)

if __name__=="__main__":
    for name,opts in json.loads(sys.argv[1]).items():
        build(name,opts)
