"""Benchmark lossless coders on uncompressed guarded fields and verify each article."""
import ctypes as ct
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from common import WORK, load_model, prefill, tokenizer
from d2o_check import load
from prompt_audit import complete, make_input
from evaluate import codec as load_codec, score, seconds

MODES = ("zstd", "field_zstd", "field_ans")


class Library:
    def __init__(self):
        self.z = ct.CDLL("libzstd.so.1")
        self.a = ct.CDLL(str(WORK/"libguard_rans.so"))
        size, ptr = ct.c_size_t, ct.c_void_p
        for func, args, ret in (
            (self.z.ZSTD_compressBound,[size],size),
            (self.z.ZSTD_compress,[ptr,size,ptr,size,ct.c_int],size),
            (self.z.ZSTD_decompress,[ptr,size,ptr,size],size),
            (self.z.ZSTD_isError,[size],ct.c_uint),
            (self.a.encode,[ptr,size,ptr],size),
            (self.a.decode,[ptr,size,ptr,size],ct.c_int)):
            func.argtypes,func.restype = args,ret

    def pack(self, data, ans):
        n = len(data)
        cap = 2*n+516 if ans else self.z.ZSTD_compressBound(n)
        out = ct.create_string_buffer(cap)
        if ans:
            size = self.a.encode(data,n,out)
        else:
            size = self.z.ZSTD_compress(out,cap,data,n,1)
            assert not self.z.ZSTD_isError(size)
        raw = size >= n
        stored = data if raw else out[:size]
        return n,raw,torch.frombuffer(bytearray(stored),dtype=torch.uint8)

    def unpack(self, packet, ans):
        n,raw,payload = packet
        data = payload.numpy().tobytes()
        if raw:
            assert len(data)==n
            return data
        out = ct.create_string_buffer(n)
        if ans:
            assert self.a.decode(data,len(data),out,n)
        else:
            assert self.z.ZSTD_decompress(out,n,data,len(data))==n
        return out.raw


def field_layout(lengths, packets):
    # Every entry specifies its original shape, type width and semantic field.
    layout, fields = [], {}
    for n, streams in packets:
        layers = []
        for kind, stream in enumerate(streams):
            items = []
            for field,t in enumerate(stream):
                width = t.element_size()
                if width==1:
                    width = t.shape[-1]
                key = (kind,field,width)
                fields.setdefault(key,[]).append(t.contiguous().view(torch.uint8).numpy().reshape(-1,width))
                items.append((key,tuple(t.shape),t.element_size()))
            layers.append(items)
        layout.append((n,layers))
    return (lengths,layout), {k:np.concatenate(parts) for k,parts in fields.items()}


def pack(lib, mode, layout, fields, pool):
    if mode=="zstd":
        keys=list(fields)
        chunks=[a.tobytes() for a in fields.values()]
        return layout,(keys,list(map(len,chunks)),lib.pack(b"".join(chunks),False))
    def encode(item):
        key,a = item
        # Model independently the affine parameters, code-byte offsets, bf16 byte planes,
        # and ranks of the channel permutation. Record the cost of every header.
        return key,[lib.pack(col.tobytes(),mode=="field_ans") for col in a.T]
    return layout,dict(pool.map(encode,fields.items()))


def unpack(lib, mode, payload, pool):
    layout, data = payload
    if mode=="zstd":
        keys,sizes,packet=data
        raw=memoryview(lib.unpack(packet,False))
        offset=0
        fields={}
        for key,size in zip(keys,sizes,strict=True):
            fields[key]=raw[offset:offset+size]
            offset+=size
        assert offset==len(raw)
    else:
        def decode(item):
            k,cols=item
            return k,memoryview(np.stack([np.frombuffer(lib.unpack(c,mode=="field_ans"),dtype=np.uint8)
                                          for c in cols],axis=1)).cast("B")
        fields=dict(pool.map(decode,data.items()))
    return layout,fields


def digest(layout, fields):
    # Check each original tensor in original packet order, including boundaries and dtype.
    h=hashlib.sha256(repr(layout).encode())
    offsets=dict.fromkeys(fields,0)
    for _, streams in layout[1]:
        for stream in streams:
            for key,shape,size in stream:
                length=int(np.prod(shape))*size
                start=offsets[key]
                raw=memoryview(fields[key]).cast("B")[start:start+length]
                assert len(raw)==length
                h.update(raw)
                offsets[key]+=length
    assert all(offsets[k]==memoryview(v).nbytes for k,v in fields.items())
    return h.hexdigest()


def restore_fields(layout, fields):
    lengths, layouts = layout
    offsets = dict.fromkeys(fields, 0)
    packets = []
    for n, streams in layouts:
        parts = []
        for stream in streams:
            tensors = []
            for key, shape, size in stream:
                start = offsets[key]
                stop = start + int(np.prod(shape))*size
                dtype = torch.bfloat16 if size == 2 else torch.uint8
                tensors.append(torch.frombuffer(bytearray(fields[key][start:stop]), dtype=dtype).reshape(shape))
                offsets[key] = stop
            parts.append(tensors)
        packets.append((n,parts))
    return lengths,packets


@torch.inference_mode()
def main():
    import sys
    phase=sys.argv[1]
    lib=Library()
    job=os.environ["SLURM_ARRAY_JOB_ID"]
    shard=int(os.environ["SLURM_ARRAY_TASK_ID"])
    scratch=Path(os.environ["AUDIT_TMP"])
    rows=json.loads((WORK/"manifest.json").read_text())[shard::16]
    dest=WORK/"guard_entropy"/job/"original_delayed"
    dest.mkdir(parents=True,exist_ok=True)
    model,tok=load_model(),tokenizer()
    module=load("razor_guarded")
    codec=module.KVCompressor(model,tok)
    module.unseal=lambda t,dtype,pool:t.to(device="cuda",dtype=dtype)
    if phase=="encode":
        # Replace only the final DEFLATE stage. Numeric factor bytes stay identical.
        module.seal=lambda t,pool:t.contiguous().cpu()

    readers = {mode:load_codec(Path(__file__).resolve().parents[1]/"research_submissions"/("guard_"+mode)/"compress.py", 1, model, tok)
               for mode in MODES[:2]} if phase=="decode" else {}
    results=[]
    with ThreadPoolExecutor(6) as pool:
        for row in rows:
            key=row["id"]
            meta=scratch/(key+".json")
            source=next(s for line in (WORK/"data"/(row["task"]+".jsonl")).open()
                            if (s:=json.loads(line))["_id"]==key)
            ids,cut=make_input(tok,row,source,"original_delayed")
            tokens=torch.tensor([ids],device="cuda")
            if phase=="encode":
                begin=seconds()
                _,kv,q=prefill(model,tokens[:,:cut],window=32)
                pref_s=seconds()-begin
                begin=seconds()
                lengths,packets=codec.compress(kv,q,{})
                layout,fields=field_layout(lengths,packets)
                common_s=seconds()-begin
                record=dict(pref_s=pref_s, common_s=common_s, id=key,cut=cut,raw=sum(t.nbytes for pair in kv for t in pair),
                            checksum=digest(layout,fields))
                for mode in MODES:
                    start=perf_counter()
                    packet=pack(lib,mode,layout,fields,pool)
                    record[mode]={"pack_s":perf_counter()-start}
                    path=scratch/(key+"."+mode)
                    start=perf_counter()
                    torch.save(packet,path)
                    record[mode]["save_s"]=perf_counter()-start
                    record[mode]["bytes"]=path.stat().st_size
                    del packet
                del kv,q,fields,packets
                meta.write_text(json.dumps(record))
            else:
                record=json.loads(meta.read_text())
                for mode in MODES:
                    path=scratch/(key+"."+mode)
                    start=perf_counter()
                    obj=torch.load(path,weights_only=True)
                    load_s=perf_counter()-start
                    start=perf_counter()
                    layout,fields=unpack(lib,mode,obj,pool)
                    record[mode]["unpack_s"]=perf_counter()-start
                    assert digest(layout,fields)==record["checksum"]
                    start=seconds()
                    if mode in readers:
                        restored=readers[mode].decompress(obj)
                    else:
                        restored=codec.decompress(restore_fields(layout,fields))
                    decode_s=seconds()-start
                    start=seconds()
                    prediction=complete(model,tok,restored,tokens,cut,row["limit"])
                    gen_s=seconds()-start
                    item=record[mode]
                    item.update(prediction=prediction,score=score(row,prediction),
                                total_s=record["pref_s"]+record["common_s"]+item["pack_s"]+item["save_s"]+
                                        load_s+(0 if mode in readers else item["unpack_s"])+decode_s+gen_s)
                    del restored
                    path.unlink()
                    del obj,fields
                assert len({record[m]["prediction"] for m in MODES})==1
                results.append(record)
            print(phase,key,flush=True)
    if phase=="decode":
        (dest/f"{shard}.json").write_text(json.dumps(results))


if __name__=="__main__":
    main()
