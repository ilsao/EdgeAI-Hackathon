"""Maximize fidelity of a shared latent to query-visible errors, with no side bits."""
from build import swap,SUB
from field_build import code_only

GRAD = '''

def query_frame(obj,kv,queries,ids):
    if obj.frame_source=="probe":
        seq = future_queries(obj,kv,ids)
        return [q[:,::max(1,q.size(1)//128)].contiguous() for q,_ in seq]
    return [q.reshape(8,-1,128) for q in queries]

def local_loss(obj,truth,delta,q):
    # Sensitivity to a change of key, after rotation. Clip the local
    # approximation outside the part of the logit range that can be trusted.
    e=(q@delta.bfloat16().transpose(1,2)).float()*128**-.5
    a=(q@truth.transpose(1,2)).float()*128**-.5
    mass=(a-a.logsumexp(-1,True)+a.new_tensor(a.size(-1)).log()).clamp(-5,6)
    w=(mass*obj.frame_power).exp()
    g=e.clamp(-4,4)*w
    norm=(e*g).clamp_min(0).mean(1).sqrt()
    return norm,g

def projected_shift(obj,i,pos,q,k,delta,reference):
    # J = map * rms * basis^-1 followed by rotary. Multiply by J^T,
    # normalizing each head's projected gradient in a diagonal approximation.
    mag,g=local_loss(obj,k,delta,q)
    val=(g.bfloat16()@q if False else g.transpose(1,2).bfloat16()@q).float()
    direction=deproject(val,pos)
    inv=obj.params["inverse"][i,:8].float()
    dx=(direction@inv.transpose(1,2))*obj.params["rms"][i,:8,None]
    norm=dx.square().mean(-1,True).sqrt().clamp_min(1e-6)
    rms=reference.square().mean(-1,True).sqrt()
    # Mix direction and magnitude. Heads with a tiny response get
    # suppressed, large individual row contributions are clipped.
    rel=(mag/mag[:,4:-4].mean(1,True).clamp_min(1e-7)).clamp(.1,4.)
    return dx*(rms/norm)*rel[:,:,None].pow(.5)
'''.replace("g.bfloat16()@q if False else ","")

def apply(code):
    code=swap(code,"    imp_w = 0.0","""    imp_w = 0.0
    frame_gain = 0.
    frame_priority = 0.
    frame_power = .38
    frame_source = "tail"
    key_mass = 1.""")
    code=swap(code,"        core = self.allocate(","""        frame=query_frame(self,kv,queries,ids) if self.frame_gain or self.frame_priority else None
        core = self.allocate(""")
    code=swap(code,"tight, ids, groups\n","tight, ids, groups,frame\n")
    code=swap(code,"tight, ids, groups):","tight, ids, groups,frame):")
    code=swap(code,"            rank[i] *= (","""            if self.frame_priority:
                strength,_=local_loss(self,kv[i][0][0],k[0],frame[i])
                rel=strength/strength[:,4:-4].mean(1,True).clamp_min(1e-7)
                rank[i]*=rel.clamp(.2,5.).pow(self.frame_priority)
            rank[i] *= (""")
    code=swap(code,"directions(self, kv, layers, scores)","directions(self, kv, layers, scores, frame)")
    code=swap(code,"def directions(obj, kv, restored, scores):","def directions(obj, kv, restored, scores,frame):")
    code=swap(code,"        mag = err.square().mean(-1).sqrt().clamp_min(1.0e-4)","""        if obj.frame_gain:
            dx=projected_shift(obj,i,pos,frame[i],k[0],k[0]-kh[0],err[:8])
            err[:8].lerp_(dx,obj.frame_gain)
        mag = err.square().mean(-1).sqrt().clamp_min(1.0e-4)""")
    code=swap(code,"        w = torch.cat([w, 1.0 * w])","        w = torch.cat([w*obj.key_mass, w])")
    return code+GRAD

if __name__=="__main__":
    name="asp_dynamic"
    code_only("asp_frame",apply((SUB/name/"compress.py").read_text()),name)
