"""Encode omitted cross-layer residuals on a second, conditional latent."""
from build import swap,SUB
METHODS='''
    innov_k=96
    innov_v=0
    innov_mix=0.8
    innov_fit=0.0
    innov_charge=1.14
    innov_known=0.
    innov_bits=2

    def innovation_cost(self):
        return self.innov_charge * (self.innov_k+self.innov_v)*self.innov_bits/8

    def innovation_code(self,kv,layers,mask,scores):
        n=mask.size(-1)
        pos=torch.arange(n,device="cuda")
        result=[]
        for j,size in enumerate((self.innov_k,self.innov_v)):
            if not size:
                result.append(None)
                continue
            matrix,w=self.innovations[j]
            matrix=matrix[:,:,:,:size]
            a=torch.zeros(n,size,device="cuda")
            denom=torch.zeros_like(a)
            for i,(old,new) in enumerate(zip(kv,layers)):
                e=old[j][0].float()-new[j][0].float()
                if not j:e=rotary(e,pos,True)
                sl=slice(8*j,8*j+8)
                e=(e @ self.params["basis"][i,sl].float())/self.params["rms"][i,sl,None]
                weight=scores[i]/scores[i,:,4:-4].mean(1,True).clamp_min(1e-9)
                weight=weight.clamp(.125,8).pow(self.innov_fit)*(~mask[i])
                p=matrix[i].flatten(0,1)
                a+=(((e*weight[:,:,None]*w[i]).transpose(0,1).reshape(n,1024).bfloat16())@p).float()
                denom+=weight.T@matrix[i].float().square().sum(1)
            a/=denom.clamp_min(.5)
            # Calibrate one symmetric scalar quantizer per direction.
            scale=a.std(0).clamp_min(.001)
            if self.innov_bits==2:
                levels=a.new_tensor([-1.510,-.453,.453,1.510])
                q=torch.bucketize(a/scale,(levels[:-1]+levels[1:])*.5).byte()
                packed=q[:,::4]+4*q[:,1::4]+16*q[:,2::4]+64*q[:,3::4]
            else:
                assert self.innov_bits==4
                scale=scale*.355
                q=((a/scale).round().clamp(-7,8)+7).byte()
                packed=q[:,::2]+16*q[:,1::2]
            result.append((packed.cpu(),scale.half().cpu()))
        return tuple(result)

    def add_innovation(self,layers,mask,data):
        pos=torch.arange(mask.size(-1),device="cuda")
        for j,item in enumerate(data):
            if item is None:continue
            packed,scale=item
            p=packed.cuda()
            if self.innov_bits==2:
                ix=torch.stack([p%4,p//4%4,p//16%4,p//64],2).flatten(1)
                a=scale.cuda().float().new_tensor([-1.510,-.453,.453,1.510])[ix.long()]
            else:
                a=torch.stack([p%16,p//16],2).flatten(1).float()-7.
            a=(a*scale.cuda()).bfloat16()
            matrix,w=self.innovations[j]
            sl=slice(8*j,8*j+8)
            for i,pair in enumerate(layers):
                q=matrix[i,:,:,:len(scale)]
                e=(a@q.flatten(0,1).T).float().view(-1,8,128).transpose(0,1)
                e=(e/w[i]*self.params["rms"][i,sl,None])@self.params["inverse"][i,sl].float()
                if not j:e=rotary(e,pos)
                gain=1.+(self.innov_known-1.)*mask[i].float()
                y=pair[j][0,:,4:-4]
                y.copy_((y.float()+self.innov_mix*gain[:,4:-4,None]*e[:,4:-4]).bfloat16())

'''

def program(parent="asp_swift"):
    raw=(SUB/parent/"compress.py").read_text()
    raw=swap(raw,'        center = asset.pop("center")','''        self.innovations=[]
        for net in asset.pop("innovation"):
            basis=(net["q"].cuda().float()*net["scale"].cuda()).bfloat16().view(36,8,128,-1)
            importance=net["importance"].cuda().float().view(36,8,1,1)
            self.innovations.append((basis,importance))
        if "packed_books" in asset:
            for key,(q,scale) in asset.pop("packed_books").items():
                asset[key]=(q.float()*scale).half()
        center = asset.pop("center")''')
    raw=swap(raw,"    postfit = False",METHODS+"    postfit = False")
    raw=swap(raw,"self.residual_budget*n-self.overhead","(self.residual_budget-self.innovation_cost())*n-self.overhead")
    raw=swap(raw,"        payload, coeff = self.encode_packet","        payload, coeff, innovation = self.encode_packet")
    raw=swap(raw,"        return wire, coeff","        return wire, coeff, innovation")
    raw=swap(raw,"        return payload, coeff",'''        if self.innov_k or self.innov_v:
            del layers
            actual=self.decompress((payload,coeff,None))
            innovations=self.innovation_code(kv,actual,coded_mask(payload),scores)
        else:
            innovations=None
        return payload, coeff, innovations''')
    raw=swap(raw,"        wire, coeff = packet","        wire, coeff, innovation = packet")
    return swap(raw,"        return layers\n\n    @torch.inference_mode()\n    def repack(",'''        if innovation:
            self.add_innovation(layers,coded_mask(payload),innovation)
        return layers

    @torch.inference_mode()
    def repack(''')
