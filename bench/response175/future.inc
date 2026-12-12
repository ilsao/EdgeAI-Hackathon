def sample_future(obj,kv,ids):
    scores=[]
    for (k,v),(q,z) in zip(kv,queries(obj,kv,ids)):
        logits=(q@k[0].transpose(1,2)).float()/128**.5
        total=logits.logsumexp(-1)
        prob=(logits-total[:,:,None]).exp()
        peak=(prob*(total-z).sigmoid()[:,:,None]).amax(1)
        strength=v[0].float().norm(dim=-1)
        scores.append(peak*strength/strength.mean().clamp_min(1e-6))
    return torch.stack(scores)
