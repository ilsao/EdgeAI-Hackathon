"""Two probe horizons, preserving high-precision residuals when EOS is known."""
from build import SUB,swap
from freeze import fixed
from field_build import code_only
from accelerate_build import apply_accelerate
from polish_build import polish
import json,sys

def stable(code):
    # Avoid a floating-point atomic reduction across many positions. FP64
    # guards the final FP32 rounding at the group-bid threshold.
    code=swap(code,"        total = torch.zeros_like(score).scatter_add_(1, members, expected)",
              """        total = torch.zeros_like(score,dtype=torch.float64).scatter_add_(
            1, members, expected.double()).float()""")
    code=swap(code,"                return x.new_zeros(16, 3).scatter_add_(1, band, x)",
              """                return torch.stack([(x * (band==b)).sum(1) for b in range(3)],1)""")
    return code

def dual(code):
    code=swap(code,"    extended_rows = 24","""    extended_rows = 24
    transfer_steps = 16
    finished_growth = 0.
    finished_rank = 28""")
    code=code.replace("min(16, obj.direct_steps)","min(32, obj.direct_steps)")
    code=swap(code,"                            obs, mass, tokens, labels, goal = probe",
              "                            obs, mass, tokens, labels, goal, finished = probe")
    code=swap(code,"                            if goal is not None:", "                            if not finished:")
    code=swap(code,"info, (obs, tokens, goal))","info, (obs, tokens, goal, False))")
    code=swap(code,"                                    return packet\n        return self.bridge_compress(", """                                    return packet
                            if extend:
                                return self.bridge_compress(kv, queries, info, (obs, tokens, goal, True))
        return self.bridge_compress(""")
    code=swap(code,"    teacher = []\n    goal = None", "    teacher = []\n    finished = False")
    code=swap(code,"""            labels.append(token)
            if token.item() in stops:
                break""","""            labels.append(token)
            if token.item() in stops:
                finished = True
                break""")
    code=swap(code,"            goal = torch.stack(teacher).float().log_softmax(-1)", """            # Fit a shorter horizon and hold out its last few steps on open answers.
            tokens=tokens[:obj.transfer_steps]
            labels=labels[:obj.transfer_steps]
        goal=torch.stack(teacher[:len(tokens)]).float().log_softmax(-1) if extend else None""")
    code=code.replace("if goal is None:\n                mass.append", "if finished:\n                mass.append")
    code=swap(code,"torch.cat(labels, dim=1)[0], goal","torch.cat(labels, dim=1)[0], goal, finished")
    code=swap(code,"    obs, tokens, goal = probe", "    obs, tokens, goal, finished = probe")
    code=swap(code,"    cap = min(original, limit) if limit else original", """    allowed=int(original*(1+obj.finished_growth)) if finished else original
    cap=min(allowed,limit) if limit else allowed""")
    code=swap(code,"    split = width - min(max(0, obj.extended_holdout), width // 3)","""    split = width if finished else width - min(max(0,obj.extended_holdout),width//3)""")
    code=swap(code,"    count = min(obj.extended_rows, 4 * split, room // row_bytes)","""    count = min(obj.finished_rank if finished else obj.extended_rows,4*split,room//row_bytes)""")
    code=swap(code,"    target = min(int(n * obj.extended_budget), obj.extended_rows * row_bytes)", """    target = obj.finished_rank*row_bytes if finished else min(int(n*obj.extended_budget),obj.extended_rows*row_bytes)""")
    return code

def make(parent,opts,fast=True,robust=True,both=True,tidy=False):
    code=(SUB/parent/"compress.py").read_text()
    if fast:
        code=apply_accelerate(code)
    if robust:
        code=stable(code)
    if both:
        code=dual(code)
    code=fixed(code,opts)
    return polish(code) if tidy else code

if __name__=="__main__":
    for name,spec in json.loads(sys.argv[1]).items():
        raw=make(**spec)
        if (SUB/name/"compress.py").exists():assert (SUB/name/"compress.py").read_text()==raw
        code_only(name,raw,spec["parent"])
