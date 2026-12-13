"""Joint rate controls for the shared code, tail range and absolute INT4 slots."""
from build import SUB,swap
from compact_build import apply
from field_build import code_only,program as field_program

def program(batch=None,swift=None):
    src=field_program("asp_batch",batch)
    # Transfer only the document-level priority code to the accelerated encoder.
    raw=(SUB/"asp_swift"/"compress.py").read_text() if swift is None else swift
    i,j=raw.index("    def allocate("),raw.index("        while True:",raw.index("    def allocate("))
    raw=raw[:i]+src[src.index("    originality = "):src.index("        while True:",src.index("    def allocate("))]+raw[j:]
    raw=apply(raw)
    raw=swap(raw,"    adaptive = 0.","""    adaptive = 0.
    plain = 0.0
    field_gain = 1.
    field_floor = 0.
    detail_bias = 0.
    importance_detail = 0.
    knee = 0.33
    tilt = 0.
    max_extra = 0.
    extra_symbols = 1.""")
    raw=swap(raw,"        picked, extra = self.detail(kv, stats * boost, count)",'''        stat2 = sample_future(self,kv,ids) if self.plain else stats
        count = max(1,int(n*self.plain/148))
        priority = stat2 * boost
        if self.importance_detail:
            priority = priority.clamp_min(1e-8).pow(1-self.importance_detail)*stats.clamp_min(1e-8).pow(self.importance_detail)
        picked, extra = self.detail(kv, priority, count)''')
    raw=swap(raw,"        scale = extra_rank - extra_rank.mean()",'''        scale = extra_rank - extra_rank.mean()
        strength = self.field_floor + (1.-self.field_floor)*(fraction/self.knee).clamp(0,1)
        scale = scale * (strength*self.field_gain)''')
    raw=swap(raw,"        rank = rank * scale.clamp(-2.,2.).exp()",'''        rank = rank * scale.clamp(-2.,2.).exp()
        if self.tilt:
            rel = scores/scores[:,:,4:-4].mean(-1,True).clamp_min(1.e-9)
            diversity = rel.clamp(.03,16).sqrt().mean(-1,True)
            diversity = (diversity/diversity.mean()).clamp(.35,3.)
            rank = rank * diversity.pow(self.tilt)''')
    return raw

if __name__=="__main__":
    code_only("asp_bridge",program(),"asp_swift")
