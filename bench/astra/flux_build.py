"""Rate, coverage and learned ranking as smooth functions of context statistics."""
from build import SUB,swap
from field_build import code_only
from wave_build import wave
from direct_build import apply_direct
from extended_build import apply_extended
from shore_build import stable,dual
from freeze import fixed
import json,sys

def flux(code):
    # The ratio of arithmetic and geometric means is large for peaked scores.
    # Low textual redundancy and rare codes are the two protections.
    code=swap(code,"    dense_width = .09","""    dense_width = .09
    rich_guard = .0
    min_complexity = .0
    literal_bonus = 0.
    power_broad = 1.
    pure_override = .0
    latent_ceiling = .0
    decay_exponent = .0
    rank_strength = .0""")
    code=swap(code,"        protected=max(fragile,pure)", """        high=ramp((relative-self.log_low+.16)/.09)
        # Shift bytes from repeated words to prose with infrequent literals,
        # while retaining an explicit floor for dense symbol sequences.
        varied=high*(1.-compact)*ramp((digit-.018)/.025)*ramp((.32-digit)/.12)
        if self.power_broad!=1:
            fragile=fragile**self.power_broad
        if self.pure_override:
            pure*=1.-self.pure_override*field
        protected=max(fragile,pure,varied*self.rich_guard,self.min_complexity)""")
    code=swap(code,"        rate=max(self.min_rate,rate)","""        rate+=self.literal_bonus*field*(1.-prose)
        if self.decay_exponent:
            rate*=min(1.14,max(.79,(8192./n)**self.decay_exponent))
        rate=max(self.min_rate,rate)
        if self.latent_ceiling>0:
            rate=min(self.latent_ceiling,rate)""")
    if "if self.bid_strength:" in code:
        code=swap(code,"        stat2 = sample_future(self,kv,ids) if reserve or self.bid_strength else stats","""        # Limit the response-trained prior in dense symbolic fields.
        semantic=max(0.,min(1.,1.5-10.*float((cls==1).float().mean())))*(1.-compact)
        strength_bid=(self.bid_strength+self.rank_strength*prose)*semantic
        stat2 = sample_future(self,kv,ids) if reserve or strength_bid>.001 else stats""")
        code=swap(code,"        if self.bid_strength:", "        if strength_bid>.001:")
        code=swap(code,"(adjust.view_as(rank)*self.bid_strength)", "(adjust.view_as(rank)*strength_bid)")
    return code

def build(name,parent,opts):
    code=wave((SUB/parent/"compress.py").read_text())
    code=flux(code)
    code=dual(stable(apply_extended(apply_direct(code))))
    code=fixed(code,opts)
    if (SUB/name/"compress.py").exists():assert (SUB/name/"compress.py").read_text()==code
    code_only(name,code,parent)

if __name__=='__main__':
    for name,spec in json.loads(sys.argv[1]).items():
        build(name,**spec)
