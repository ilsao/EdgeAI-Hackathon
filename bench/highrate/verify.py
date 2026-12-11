"""Stress the frozen submission through its public API at 16K, in separate processes."""
import json,os,sys,time
from pathlib import Path
from paths import codec_directory
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import WORK,load_model,tokenizer,prefill
from evaluate import codec,seconds
from razor_stack_masks import complete_masked
from screen import article

@torch.inference_mode()
def main():
    phase=sys.argv[1]
    out=WORK/'highrate_v1'
    arms=json.loads((out/os.environ.get('HIGHRATE_STRESS_RUN','final.json')).read_text())['arms']
    scratch=Path(os.environ['AUDIT_TMP'])
    torch.cuda.set_per_process_memory_fraction(min(1.,30*2**30/torch.cuda.get_device_properties(0).total_memory))
    tok=tokenizer();model=load_model()
    ids=tok(article(52)*8,return_tensors='pt').input_ids[:,:16384].cuda()
    assert ids.shape[1]==16384
    if phase=='encode':
        start=seconds()
        _,kv,qs=prefill(model,ids,window=32)
        pref_s=seconds()-start
        record={}
    else:
        suffix=tok.encode('\nReturn the name of one city mentioned in these records.',return_tensors='pt',add_special_tokens=False).cuda()
        record=json.loads((scratch/'audit.json').read_text())
    def hooks():
        return sum(len(m._forward_hooks)+len(m._forward_pre_hooks) for m in model.modules())
    for name in arms:
        d=codec_directory(name)
        # Any decoder dependence on the model/tokenizer will fail here.
        obj=codec(d/'compress.py',1.,model if phase=='encode' else None,tok if phase=='encode' else None)
        before=hooks()
        wire=scratch/(name+'.pt')
        torch.cuda.reset_peak_memory_stats()
        start=seconds()
        if phase=='encode':
            packet=obj.compress(kv,qs,{'input_ids':ids,'context_length':len(ids[0])})
            torch.save(packet,wire)
            record[name]=dict(bytes=wire.stat().st_size,encode_prefill_s=pref_s+seconds()-start,
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
        else:
            packet=torch.load(wire,map_location='cpu',weights_only=True)
            restored=obj.decompress(packet)
            assert len(restored)==36
            for layer in restored:
                k,v=layer[:2]
                assert k.dtype==v.dtype==torch.bfloat16 and k.shape==v.shape and k.shape[:2]==(1,8)
                assert k.shape[-1]==128 and 1<=k.shape[2]<=16384 and k.isfinite().all() and v.isfinite().all()
                if len(layer)==3:
                    assert layer[2].dtype==torch.bool and layer[2].shape==k.shape[:3] and layer[2].any(-1).all()
            result=complete_masked(model,tok,restored,torch.cat((ids,suffix),1),16384,64)
            r=record[name]
            r.update(total_s=r['encode_prefill_s']+seconds()-start,answer=result,
                     peak_allocated=max(r['peak_allocated'],torch.cuda.max_memory_allocated()),
                     peak_reserved=max(r['peak_reserved'],torch.cuda.max_memory_reserved()))
            del restored
        assert hooks()==before
        del packet,obj
        print(name,phase,record[name],flush=True)
    (scratch/'audit.json' if phase=='encode' else out/os.environ.get('HIGHRATE_STRESS_OUT','stress.json')).write_text(json.dumps(record,indent=2))
if __name__=='__main__':main()
