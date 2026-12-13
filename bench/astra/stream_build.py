"""Gate learned PQ rank corrections using content and coverage of the prefix."""
from build import swap,SUB
from field_build import code_only
from budget_build import adapt
from freeze import fixed
from release import release
import json

def program(raw):
    from bid_fit import program as bid
    code=bid(swap(adapt(raw),"    plain = 0\n","    plain = 0.0\n"))
    code=swap(code,"    def prefix_rate(self, groups, cls, fitted):","""    probe_gain = .07
    gate_width = .012
    gate_limit = .02
    floor_price = 115.
    rare_relief = 0.
    def prefix_rate(self, groups, cls, fitted):""")
    code=swap(code,"            return self.residual_budget\n","            return self.residual_budget, 0.\n")
    code=swap(code,"        return float(price)","""        # The auxiliary ranker was distilled on reading and synthetic
        # continuations. Avoid treating it as a generic retrieval prior.
        strength = unit((self.gate_limit-digit)/self.gate_width) * (1.-template) * (1.-redundant)
        relief = self.rare_relief * unit((.75 - mono) / .17) * (1.-prose) * (1.-numeric)
        return max(self.floor_price, float(price-relief)), float(strength)""")
    code=swap(code,"        rate=self.prefix_rate(groups,cls,track is not None)\n","")
    code=swap(code,"        stat2 = sample_future(self,kv,ids) if self.plain or self.bid_strength else stats",
              """        rate,confidence=self.prefix_rate(groups,cls,track is not None)
        strength_bid=confidence*self.bid_strength
        stat2 = sample_future(self,kv,ids) if self.plain or strength_bid>.001 else stats""")
    code=swap(code,"        if self.bid_strength:", "        if strength_bid>.001:")
    code=swap(code,"adjust.view_as(rank)*self.bid_strength","adjust.view_as(rank)*strength_bid")
    code=swap(code,"                return payload\n            rows -=","                return payload, confidence\n            rows -=")
    code=swap(code,"        core = self.allocate(","        core,confidence = self.allocate(")
    code=swap(code,"        return payload, coeff\n","        return payload, (coeff, self.dynamic_gain+self.probe_gain*confidence)\n")
    code=swap(code,"        wire, coeff = packet\n","        wire, (coeff, level) = packet\n")
    code=swap(code,"params=self.dynamic*weight*strength*self.dynamic_gain","params=self.dynamic*weight*strength*level")
    return code

def produce(spec):
    for name,item in spec.items():
        text=fixed(program((SUB/item["parent"]/"compress.py").read_text()),item["opts"])
        if (SUB/name/"compress.py").exists():assert (SUB/name/"compress.py").read_text()==text
        code_only(name,text,"asp_bid2")

def run(task,model,tok):
    from pathlib import Path
    import importlib
    import release as packer
    importlib.reload(packer)
    recipe=json.loads(Path(__file__).with_name("recipes.json").read_text())
    produce(recipe["stream"])
    for name,spec in recipe["release"].items():
        if spec["parent"] in recipe["stream"]:
            print(name,packer.release(name,**spec))
