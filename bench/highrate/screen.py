"""Independent rate-distortion screen using future continuation queries only as a diagnostic."""
import io,json,os,random,sys
from pathlib import Path
from paths import VARIANTS
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import WORK,load_model,prefill,tokenizer
from evaluate import codec,seconds

OUT=WORK/'highrate_v1'
def article(i):
    r=random.Random(721663+i)
    cities=['Albany','Dover','Vigo','Oslo','Lima','Seoul','Perth','Basel']
    sections=[]
    for j in range(220):
        city=r.choice(cities); a,b,c=r.sample(range(100,900),3)
        forms=[f'{city} archive entry {j}: There were {a} entries on arrival, {b} after the review, and {c} in transit.',
               f'[{j:04d}] def update_{city.lower()}(v): return (v * {a} + {b}) % {c}',
               f'第{j}期調查：{city} 的檔案包含 {a} 筆紀錄，其中 {b} 筆待審。下一次抽查的批號為 {c}。',
               f'Meeting {j}. Coordinator: Can {city} deliver {a} sets? Manager: We approved {b}; code {c}.']
        sections.append(forms[(i+j//23)%4])
    return '\n'.join(sections)

def metrics(kv,restored,mask,q):
    sums=torch.zeros(8,device='cuda',dtype=torch.float64)
    for l,((k,v),layer) in enumerate(zip(kv,restored,strict=True)):
        # Evenly spaced layers and all GQA heads, independent of their scores.
        if l%4: continue
        a,b=layer[:2]
        for h in range(8):
            pos=mask[l,h]
            x,y=k[0,h].float(),v[0,h].float()
            kh,vh=a[0,h,:int(pos.sum())].float(),b[0,h,:int(pos.sum())].float()
            query=q[l][0,h*4:h*4+4].reshape(-1,128).float()
            z=query@x.T/128**.5
            zh=query@kh.T/128**.5
            out=z.softmax(-1)@y
            rec=zh.softmax(-1)@vh
            for j,(u,w) in enumerate(((x[pos],kh),(y[pos],vh),(z[:,pos],zh),(out,rec))):
                sums[2*j]+=(u-w).square().sum()
                sums[2*j+1]+=u.square().sum()
    return sums.tolist()

@torch.inference_mode()
def main():
    i=int(os.environ['SLURM_ARRAY_TASK_ID'])
    tok,model=tokenizer(),load_model()
    ids=tok(article(i),return_tensors='pt').input_ids.cuda()[:,:4096+i*768+16]
    _,_,future=prefill(model,ids,window=16)
    ids=ids[:,:-16]
    _,kv,q=prefill(model,ids,window=32)
    labels=('q4_240','q4_150','q4_100','q4_70','q4_55','q4_1000','q2_220','q2_140',
            'pq4_300','pq4_180','pq8_350','pq8_220','pq8_1000','tc2_250','tc1_350',
            'tc1_1000','tc0.5_500','tail15','post15')
    names=[VARIANTS / name for name in sorted(labels)]
    results={}; scores={}
    for d in names:
        obj=codec(d/'compress.py',1,model,tok)
        mode=obj.cfg['select']
        if mode not in scores: scores[mode]=obj.importance(kv,q,{'input_ids':ids})
        mask=obj.choose(scores[mode])
        start=seconds()
        packet=obj.encode(kv,mask)
        buf=io.BytesIO()
        torch.save(packet,buf)
        nbytes=buf.tell()
        buf.seek(0)
        restored=obj.decompress(torch.load(buf,weights_only=True))
        sec=seconds()-start
        results[d.name]=dict(bytes=nbytes,raw=sum(t.nbytes for pair in kv for t in pair),
                             energy=metrics(kv,restored,mask,future),codec_s=sec)
        print(d.name,nbytes,flush=True)
        del restored,packet,obj,buf
    (OUT/f'screen{i}.json').write_text(json.dumps(results))
if __name__=='__main__':main()
