"""Controlled experiments combining the three lower-rate dictionaries and interpolation."""
from build import HERE,SUB,materialize,swap
from nonlocal_build import program as nonlocal_program
import os

def section(s,left,right):
    a=s.index(left)
    return s[a:s.index(right,a)]

def mix(which):
    raw=nonlocal_program()
    prior=(SUB/"asp_trained/compress.py").read_text()
    raw=swap(raw,'    repeat_mix = 1.0','''    use_price = 1.0
    use_scale = 1.0
    lead_boost = 1.
    tail_boost = 1.
    freq_weight = 0.
    log_repeat = 0.
    window_boost = 0.
    repeat_mix = 1.0''')
    raw=swap(raw,'        self.model, self.tok = model, tokenizer\n',section(prior,'        self.model, self.tok = model, tokenizer','        asset = torch.load'))
    block=section(prior,'        if self.freq_weight or self.log_repeat:',"        rank[:, :, :4] = rank")
    raw=swap(raw,"        rank = rank * boost\n",'''        lead = (cls==0) & (cls.roll(-1)!=0)
        end = (cls==0) & (cls.roll(1)!=0)
        boost[lead] *= self.lead_boost
        boost[end] *= self.tail_boost
'''+block)
    raw=swap(raw,'        return self.affine(layers)\n',section(prior,'        layers = self.affine(layers)\n','\n    def unpack(self, payload):'))
    if which!="native":
        src=(SUB/("asp_code"+which)/"compress.py").read_text()
        for a,b in [('def wire185(', 'def standardize_bytes('),('def unpack_exact(', 'def nibble_model('),('    price = ','    power = ')]:
            raw=swap(raw,section(raw,a,b),section(src,a,b))
    return raw

def write(name,program,src):
    dst=SUB/name
    dst.mkdir(exist_ok=True)
    if not (dst/"assets.pt").is_file():
        os.link(src,dst/"assets.pt")
    materialize(name,program,src)

if __name__=="__main__":
    for mode in ("native","k","6","8s"):
        source=SUB/("asp_base" if mode=="native" else "asp_code"+mode)/"assets.pt"
        write("asp_mix"+mode,mix(mode),source)
