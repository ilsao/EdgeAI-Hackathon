"""Replay optimization. Reuse the existing q_norm output and project larger blocks."""
from build import swap,SUB
from field_build import code_only

def apply(raw):
    start=raw.index("    def importance(self,")
    end=raw.index("    def select(self,",start)
    body=raw[start:end]
    body=swap(body,"            def score_hook(","""            current = []
            def remember_query(module,args,output):
                current.append(output)
            def score_hook(""")
    body=swap(body,"""                q = module.q_norm(module.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)""","""                q = current.pop().transpose(1, 2)""")
    body=swap(body,"""                for i in range(0, replay.size(1), 128):
                    qq = q[:, :, i : i + 128]""","""                for i in range(0, replay.size(1), self.block):
                    qq = q[:, :, i : i + self.block]""")
    body=swap(body,"""                    prob = logits.softmax(-1)[..., skip:end]
                    weighted = (
                        prob
                        * influence[:, :, None]
                        / residual_norm[i : i + qq.size(2)][None, None, :, None]
                    )
                    peak = torch.maximum(peak, weighted.amax((1, 2)))""","""                    prob = logits.softmax(-1)[..., skip:end]
                    del logits
                    prob.mul_(influence[:, :, None])
                    prob.div_(residual_norm[i : i + qq.size(2)][None, None, :, None])
                    peak = torch.maximum(peak, prob.amax((1, 2)))
                    del prob""")
    body=swap(body,"""                    handle = layer.self_attn.register_forward_hook(""","""                    stack.callback(layer.self_attn.q_norm.register_forward_hook(remember_query).remove)
                    handle = layer.self_attn.register_forward_hook(""")
    body=swap(body,"positions[i : i + 128, None]","positions[i : i + self.block, None]")
    body=swap(body,"            del score_hook, cache","            assert not current\n            del score_hook, cache")
    return (raw[:start]+body+raw[end:]).replace("    query_window = 32","    query_window = 32\n    block = 512",1)

if __name__=="__main__":
    code_only("asp_speed",apply((SUB/"asp_bridge"/"compress.py").read_text()),"asp_bridge")
