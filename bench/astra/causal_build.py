"""Correct a masked int32 sort key in the fast PQ copy entropy coder."""
from build import swap, SUB
from field_build import code_only

def causal(code):
    # For n <= 16384, 14 bits identify an input position. Ordering a score
    # clamped to [-1,262142] first requires a bias of 131071, not 131072.
    # The old key for -1 wrapped into the top of the signed integer range.
    code=swap(code,"            rank = (y.int().clamp_min(-1) - 131072) * 16384 + idx.int()",
              """            # Map the masked score -1 to INT32_MIN before the 14-bit tie break.
            rank = (y.int().clamp(-1, 262142) - 131071) * 16384 + idx.int()""")
    code=swap(code,"((top.long() >> 14) + 131072)","((top.long() >> 14) + 131071)")
    return code

if __name__=="__main__":
    import sys,json
    for name,parent in json.loads(sys.argv[1]).items():
        code=causal((SUB/parent/"compress.py").read_text())
        if (SUB/name/"compress.py").exists():assert (SUB/name/"compress.py").read_text()==code
        code_only(name,code,parent)
