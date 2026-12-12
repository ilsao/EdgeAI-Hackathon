    steps = 16
    recenter = 1.0
    reclaimed = 24
    error = 0.35
    # Parameters locked during development. All rate control uses real archive bytes.
    reserve = 16
    smooth = 0.5

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        ids=torch.as_tensor(info["input_ids"],device=kv[0][0].device).reshape(1,-1)
        peaks, observations, width=measure(self,kv,ids)
        # Interpolate between proximal continuation and diverse future context.
        body=peaks[:,:,4:-4]
        near=(body[:,:,-64:].sum()/body.sum().clamp_min(1e-8)).item()
        proximity=max(near,1-width/self.steps)
        weight=min(1.,max(0.,(proximity-.35)*4))
        n=ids.numel()
        budget=self.reserve+(min(96,max(32,(body>.035).sum().item()*148/n))-self.reserve)*weight
        if weight<1:
            broad=sample_future(self,kv,ids)
            peaks=peaks*weight+broad*(1-weight)
            del broad
        state=self.prepare(kv,queries,info)
        core=self.allocate(kv,*state,peaks,budget)
        del state,peaks
        payload=self.finalize(kv,core,observations,weight)
        buf=io.BytesIO()
        torch.save(payload,buf)
        assert buf.tell()*175 <= 147456*n
        return payload

    def finalize(self,kv,core,observations,weight):
        layers=self.unpack(core)
        offsets=torch.stack([v[0,:,4:-4].float().mean(1)-item[1][0,:,4:-4].float().mean(1)
            for (_,v),item in zip(kv,layers)])*self.smooth
        if weight>0:
            for (_,v,_),offset in zip(layers,offsets):
                v[0,:,4:-4]=(v[0,:,4:-4].float()+offset[:,None]).bfloat16()
            work=self.affine(layers)
            # Fit the attention residual in the span of the seven boundary rows
            # and one shared value offset. Re-use existing INT8 fields.
            correction=solve(fit(work,observations),.001)*weight
            offsets+=correction[:,:,4]
            fields=core[0][0]
            codes,step=fields[1:3]
            v=codes[:,1].cuda().float()*step[:,1].cuda()
            v[:,:,:4]+=correction[:,:,:4]
            v[:,:,4:7]+=correction[:,:,5:]
            s=(v.abs().amax(-1,True).clamp_min(1e-5)/127).half()
            codes[:,1]=(v/s).round().clamp(-127,127).to(torch.int8).cpu()
            step[:,1]=s.cpu()
        scale=(offsets.abs().amax(-1,True).clamp_min(1e-4)/127).half()
        shift=(offsets/scale).round().clamp(-127,127).to(torch.int8)
        return core,(shift.cpu(),scale.cpu())

    def affine(self,layers):
        return calibrate(layers,stats(layers),self.params["affine"])

