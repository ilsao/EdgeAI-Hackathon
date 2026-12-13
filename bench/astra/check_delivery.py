"""Check the exact candidate pairs without importing the model or a submission."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ALLOWED={"torch","triton","transformers","tokenizers","safetensors","accelerate",
         "huggingface_hub","numpy"}
EXPECTED={"compress.py":2**20,"assets.pt":100*2**20}

def check(value,message):
    if not value:
        raise ValueError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def inspect_source(path):
    import sys
    tree=ast.parse(path.read_text(encoding="utf-8"))
    compile(tree,str(path),"exec")
    classes=[c for c in tree.body if isinstance(c,ast.ClassDef) and c.name=="KVCompressor"]
    check(len(classes)==1,str(path)+" class")
    methods={m.name for m in classes[0].body if isinstance(m,ast.FunctionDef)}
    check({"__init__","compress","decompress"}<=methods,str(path)+" interface")
    modules=set()
    for n in ast.walk(tree):
        if isinstance(n,ast.ImportFrom):
            check(n.level==0 and n.module,str(path)+" relative import")
            modules.add(n.module.split(".")[0])
        elif isinstance(n,ast.Import):
            modules.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n,ast.Name):
            check(n.id not in {"__import__","exec","eval","importlib"},str(path)+" dynamic code")
    extra=modules-ALLOWED-sys.stdlib_module_names
    check(not extra,str(path)+" additional dependencies "+str(extra))
    return sorted(modules)

def validate(locks,root):
    result={}
    check(locks.get("v13_r180")==json.loads((HERE.parent/"v13/v13_r180.json").read_text()),"baseline")
    for name,files in locks.items():
        check(name.isidentifier() and files.keys()==EXPECTED.keys(),name)
        folder=root/name
        check({p.name for p in folder.iterdir()}==files.keys(),str(folder)+" extra or missing files")
        data={}
        for fname,limit in EXPECTED.items():
            path=folder/fname
            check(path.is_file() and 0<path.stat().st_size<=limit,str(path)+" length")
            checksum=sha(path)
            check(checksum==files[fname],str(path)+" SHA-256")
            data[fname]=dict(bytes=path.stat().st_size,sha256=checksum)
        result[name]=dict(files=data,imports=inspect_source(folder/"compress.py"))
    return result

if __name__=="__main__":
    locks=json.loads((HERE/"blind-lock.json").read_text())
    print(json.dumps(validate(locks,HERE.parents[1]/"highrate/submissions"),indent=2))
