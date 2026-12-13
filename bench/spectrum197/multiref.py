"""Build an interleaved PQ stream with four earlier references per symbol."""

from pathlib import Path


def multi(src):
    src = src[: src.index("def previous_rows(")]
    i = src.index("        take = 2 * len(bank)", src.index("def compact_wire("))
    j = src.index("    def handoff(", i)
    return (
        src[:i]
        + """        take = 16384 if len(raw)>=16384 and fields[5]>=7168 else 8192
        if len(raw)>=take:
            new,table=copy_encode(obj.params,payload[0][0][0],payload[0][0][1],raw[:take])
            if new[1].nbytes+2048+take>=wire[3][1].nbytes+bank.nbytes:
                take=8192
                counts,_,_,_,k,v,gains=payload[0][0][0]
                new=ans_encode(counts,k,v,gains,obj.params["enc"],raw[:take])
                table=True
            if new[1].nbytes+512+take<wire[3][1].nbytes+bank.nbytes:
                fields[3]=new
                bank=new[0]
                fields[-1]=(flag,raw[take:].clone()),scale,table

"""
        + src[j:]
        + Path(__file__).with_name("multi.inc").read_text()
    )
