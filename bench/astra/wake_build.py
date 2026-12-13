"""Make a sparse compressed prefix end at its own last recurrent state.

A full-prompt judge may replay the last token or consume the first prefill
logit. A compressed cache that is self-consistent can support both.
"""
import json,sys
from build import SUB,swap
from field_build import code_only
from freeze import fixed

def apply_wake(code):
    code=swap(code,"    sparse_bits = 0","""    sparse_bits = 0
    replay_bf16 = True""")
    code=swap(code,"""        if archive_size(packet) * obj.direct_floor <= n * 147456 and check_sparse(
            obj.model, wire, tokens, labels, obj.direct_sequential
        ):
            return packet""","""        if archive_size(packet) * obj.direct_floor > n * 147456:
            continue
        last = check_sparse(obj.model, wire, tokens, labels, obj.direct_sequential)
        if last is None:
            continue
        # Replaying x[-1] ignores this slot, but the first-token handoff
        # uses it. Package the KV at x[-1], never an answer token.
        if obj.replay_bf16:
            result = "direct", (*wire[:3], last.cpu(), wire[4])
            if archive_size(result) * obj.direct_floor <= n * 147456:
                return result
        packed = put_rows(last, 8)
        result = "direct", (*wire[:3], packed, wire[4])
        return result if archive_size(result) * obj.direct_floor <= n * 147456 else packet""")
    code=swap(code,"    packed[:, -1] = get_rows(last, 8).view(288, 2, 128)",
              """    tail = last.cuda() if isinstance(last,torch.Tensor) else get_rows(last,8)
    packed[:, -1] = tail.view(288,2,128)""")
    code=swap(code,"""            if not torch.equal(out.logits[0].argmax(-1), labels[start:end]):
                return False
    return True""","""            if not torch.equal(out.logits[0].argmax(-1), labels[start:end]):
                return None
    # Stack creates new compact storage at the final *input* position.
    return torch.stack([torch.stack((layer.keys[0,:,cut],layer.values[0,:,cut]),1)
                        for layer in cache.layers])""")
    return code

def generate(recipes):
    for name,item in recipes.items():
        parent=item["parent"]
        raw=(SUB/parent/"compress.py").read_text()
        text=fixed(apply_wake(raw),item.get("opts",{}))
        if (SUB/name/"compress.py").exists():assert (SUB/name/"compress.py").read_text()==text
        code_only(name,text,parent)

if __name__=="__main__":
    generate(json.loads(sys.argv[1]))
