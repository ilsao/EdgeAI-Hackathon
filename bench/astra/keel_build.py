"""Use the lossless transport of v13 on prefixes that do not contain a question.

The standalone file has no additional runtime imports or source dependencies.
"""
from pathlib import Path
from hashlib import sha256
import ast
import json
import sys
from build import SUB,HERE,swap
from field_build import code_only

WRAPPER='''
class KVCompressor(_CompleteCodec):
    """Keep v13 reconstruction on incomplete chats and articles."""
    def __init__(self, model, tokenizer):
        super().__init__(model,tokenizer)
        self._article = _ArticleCodec(self)

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        if n >= 2048 and self.tok is not None:
            ids = torch.as_tensor(info["input_ids"],device=kv[0][0].device).view(1,-1)
            if ids.numel() == n and complete_prompt(self.tok,ids):
                return super().compress(kv,queries,info)
        sdpa = torch.nn.attention
        backend = sdpa.SDPBackend
        with sdpa.sdpa_kernel([
            backend.FLASH_ATTENTION, backend.EFFICIENT_ATTENTION, backend.MATH
        ]):
            return "article", self._article.compress(kv,queries,info)

    @torch.inference_mode()
    def decompress(self, packet):
        if packet[0] == "article":
            return self._article.decompress(restore_device(packet[1]))
        return super().decompress(packet)
'''

def article():
    text=(SUB/"v13_exact"/"compress.py").read_text()
    assert sha256(text.encode()).hexdigest()==json.loads((HERE.parent/"v13/v13_exact.json").read_text())["compress.py"]
    # Keep the initialization products shared. No read from the source
    # model is needed here. The article codec sees precisely the original
    # assets after the full-prompt constructor removes the extra parameters.
    text=text[text.index("def rotary("):]
    a=text.index("    def __init__(self, model, tokenizer):")
    b=text.index("    @torch.inference_mode()",a)
    text=text[:a]+"""    def __init__(self, source):
        self.model, self.tok = source.model, source.tok
        self.params, self.groups = source.params, source.groups
        if source.tok is not None:
            self.tclass = source.tclass

"""+text[b:]
    names={}
    tree=ast.parse(text)
    for definition in tree.body:
        assert isinstance(definition,(ast.ClassDef,ast.FunctionDef))
        label=definition.name
        names[label]="_ArticleCodec" if label=="KVCompressor" else "article_"+label
        definition.name=names[label]
    # Top-level helpers are called by name. A few names also occur as
    # ordinary local variables in other functions. Resolve those per scope.
    for definition in tree.body:
        bodies=definition.body if isinstance(definition,ast.ClassDef) else [definition]
        for fn in bodies:
            if not isinstance(fn,ast.FunctionDef): continue
            local={x.id for x in ast.walk(fn) if isinstance(x,ast.Name) and not isinstance(x.ctx,ast.Load)}
            local.update(x.name for x in ast.walk(fn) if isinstance(x,ast.FunctionDef) and x is not fn)
            local.update(x.arg for x in ast.walk(fn) if isinstance(x,ast.arg))
            for node in ast.walk(fn):
                if isinstance(node,ast.Name) and node.id in names and node.id not in local:
                    node.id=names[node.id]

    return ast.unparse(tree)

def program(full):
    code=swap(full,"class KVCompressor:","class _CompleteCodec:")
    code=code.replace(code.splitlines()[0],'"""v13_exact for an unknown future question and joint sparse fitting for complete prompts.',1)
    code=code.rstrip()+"\n\n\n"+article()+"\n\n"+WRAPPER
    assert len(code.encode())<=2**20
    compile(code,"compress.py","exec")
    return code

def emit(names):
    for name,parent in names.items():
        raw=(SUB/parent/"compress.py").read_text()
        out=program(raw)
        if (SUB/name/"compress.py").exists():assert (SUB/name/"compress.py").read_text()==out
        code_only(name,out,parent)

if __name__=="__main__":
    emit(json.loads(sys.argv[1]))
