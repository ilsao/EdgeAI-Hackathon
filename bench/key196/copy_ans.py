"""Add a symbol for a copy from a previous row in the same head."""

from pathlib import Path

from seed_ans import seeded


def copied(src):
    src = seeded(src)
    match = '        k, v, g, prefix = ans_decode(counts, (bank, ans[1]), obj.params["dec"], len(offset)==3)'
    assert src.count(match) == 1
    src = src.replace(
        match,
        """        if len(offset)==3 and isinstance(offset[2],torch.Tensor):
            k,v,g,prefix=copy_decode(obj.params,counts,(side,step),sparse,(bank,ans[1]),offset[2])
        else:
    """
        + match,
    )
    start = src.index("            counts,_,_,_,k,v,gains = payload")
    stop = src.index("    def handoff(packet):", start)
    src = (
        src[:start]
        + """            new,table=copy_encode(obj.params,payload[0][0][0],payload[0][0][1],raw[:take])
            if new[1].nbytes + 768 >= wire[3][1].nbytes + take:
                counts,_,_,_,k,v,gains = payload[0][0][0]
                new = ans_encode(counts,k,v,gains,obj.params["enc"],raw[:take])
                table=True
            if new[1].nbytes + 512 < wire[3][1].nbytes + take:
                fields[3]=new
                bank=new[0]
                fields[-1]=(flag,raw[take:].clone()),scale,table

"""
        + src[stop:]
    )
    return src + "\n\n" + Path(__file__).with_name("copy.inc").read_text()
