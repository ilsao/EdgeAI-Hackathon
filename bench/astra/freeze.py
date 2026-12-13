"""Create a self-contained two-file submission from a single frozen variant."""
import ast
import hashlib
import json
from pathlib import Path
from build import SUB,swap
from field_build import code_only

def fixed(code,opts):
    tree=ast.parse(code)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="KVCompressor")
    existing={n.targets[0].id:n for n in cls.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    lines=code.splitlines()
    for attr,value in opts.items():
        entry=existing[attr]
        assert entry.lineno==entry.end_lineno
        lines[entry.lineno-1]="    "+attr+" = "+repr(value)
    return "\n".join(lines)+"\n"

def freeze(name,parent,opts):
    code=fixed((SUB/parent/"compress.py").read_text(),opts)
    if (SUB/name/"compress.py").exists():
        assert (SUB/name/"compress.py").read_text()==code
    else:code_only(name,code,parent)
    return {key:hashlib.sha256((SUB/name/key).read_bytes()).hexdigest() for key in ("compress.py","assets.pt")}

if __name__=="__main__":
    import sys
    jobs=json.loads(sys.argv[1]) if sys.argv[1].startswith("{") else json.loads(Path(sys.argv[1]).read_bytes())
    print(json.dumps({name:freeze(name,**recipe) for name,recipe in jobs.items()},indent=2))
