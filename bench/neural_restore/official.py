"""Diagnostic-only adapter for pinned author's KVPress scoring and eviction functions."""
import ast
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half

def get_query_states(module,h,emb):
    q=module.q_norm(module.q_proj(h).reshape(1,-1,32,128)).transpose(1,2)
    co,si=emb
    return q*co[:,None]+rotate_half(q)*si[:,None]

def upstream_class(source):
    data=Path(source).read_bytes()
    expected=(Path(__file__).with_name("upstream.sha256")).read_text().split()[0]
    assert hashlib.sha256(data).hexdigest()==expected
    tree=ast.parse(data)
    methods={"_chunk_fn","prepare","_make_mask","_mask_causal","_compute_cross_attention",
             "_compute_value_output_norm","score_kvzip","compress_post"}
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="KVzipPress")
    cls.bases=[];cls.decorator_list=[]
    cls.body=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in methods]
    assert len(cls.body)==len(methods)
    tree.body=[cls]
    space=dict(math=math,torch=torch,nn=nn,get_query_states=get_query_states)
    import __future__ as future
    exec(compile(tree,str(source),"exec",flags=future.annotations.compiler_flag),space)
    return space["KVzipPress"]

def evaluate(engine,kv,ids,source):
    press=upstream_class(source)()
    model,tok=engine.model,engine.tok
    dummy="dummy context"; sep="\n"+"#"*len(dummy)
    chat=tok.apply_chat_template([{"role":"user","content":dummy+sep}],add_generation_prompt=True,
                                 tokenize=False,enable_thinking=False)
    prefix,suffix=chat.split(sep)
    press.prefix_length=len(tok.encode(prefix.split(dummy)[0],add_special_tokens=False))
    press._suffix_ids=tok.encode(suffix,return_tensors="pt",add_special_tokens=False)
    press.context_length=ids.size(1);press._context_ids=ids
    press.n_sink=4;press.kvzip_plus_normalization=True;press.chunk_size=2048
    press.layerwise=False;press.causal_mask_score=None
    from contextlib import ExitStack
    chunks=press.prepare(model,tok)
    press.start_idx=press.prefix_length
    for original,replay in chunks:
        press.end_idx=press.start_idx+original.size(1)
        cache=DynamicCache.from_legacy_cache(kv)
        def hook(module,args,kwargs,output):
            layer=cache.layers[module.layer_idx]
            press.score_kvzip(module,kwargs["hidden_states"],layer.keys,layer.values,None,kwargs)
        with ExitStack() as hooks:
            for layer in model.model.layers:
                hooks.callback(layer.self_attn.register_forward_hook(hook,with_kwargs=True).remove)
            model.model(input_ids=replay.cuda(),past_key_values=cache,use_cache=True)
        press.start_idx=press.end_idx
    return press

def choose(press,keep,enabled):
    press.compression_ratio=1-keep+(8/press.context_length if enabled else 0)
    layers=[SimpleNamespace(self_attn=SimpleNamespace(layer_idx=i,config=SimpleNamespace(_attn_implementation="sdpa"))) for i in range(36)]
    press.compress_post(SimpleNamespace(model=SimpleNamespace(layers=layers)))
    mask=torch.ones_like(press.score_val[:,0],dtype=torch.bool)
    for i,layer in enumerate(layers):
        _,head,seq=layer.self_attn.masked_key_indices
        mask[i,head.to(mask.device),seq.to(mask.device)]=False
    return mask
