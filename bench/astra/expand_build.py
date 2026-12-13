"""Extend the verified-prompt compressor with bounded decoding and long-answer fits."""
from build import SUB,swap
from field_build import code_only
from extended_build import apply_extended
from freeze import fixed
import sys,json

def expand(parent,opts):
    code=(SUB/parent/"compress.py").read_text()
    if 'def extended_packet' not in code:
        code=apply_extended(code)
    code=swap(code, "range(min(16, obj.direct_steps))", "range(min(32, obj.direct_steps))")
    return fixed(code,opts)

if __name__=="__main__":
    for name,recipe in json.loads(sys.argv[1]).items():
        code=expand(**recipe)
        code_only(name,code,recipe["parent"])
