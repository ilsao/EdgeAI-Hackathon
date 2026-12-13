"""Code generator for joint K-only, V-only, paired and zero refinement."""
from build import SUB,swap
from bid_fit import program as bid
from duet_fit import two_prices
import inspect

COSTS="""
    paired_gain = .5
    split_gain = 1.
    split_offset = .0
    split_norm = .0
    split_charge = 1.026

"""
DECISIONS="""        if self.bid_strength or self.split_gain:
            norms=torch.stack(norms)
            features=bid_features(scores,rank,stat2,cls,groups,norms)
            adj=torch.stack([bid_adjust(features,q,self.bid_shared,self.bid_local) for q in self.duet])
            adj=adj+(self.bid_head-1.)*self.duet[:,:,0,None]
            common=adj.mean(0)
            contrast=(adj[0]-adj[1])*.5
            if self.split_norm:
                k,v=norms.unbind(1)
                contrast=contrast+self.split_norm*(k.log()-v.log()).flatten(0,1).clamp(-2,2)
            pair=rank.clamp_min(1.e-14).log().flatten(0,1)+self.paired_gain*common
            margin=(self.split_gain*contrast+self.split_offset).clamp(-2,2)
            prices=torch.stack([pair+margin,pair-margin])
        else:
            prices=rank.clamp_min(1.e-14).log().flatten(0,1).expand(2,-1,-1)
        while True:
            purchased=two_prices(prices,rows/self.split_charge,8.6,6.4)[0].bool()
            union=purchased.any(0).view_as(rank)
            count=int(union.sum())
            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual,union.float(),count)
            active=purchased[:,union.flatten(0,1)].cpu()
            kc[~active[0]]=0
            vc[~active[1]]=0
            kg[~active[0]]=88
            vg[~active[1]]=88
            flags=standardize_bytes(zlib.compress(np.packbits(active.numpy()),1))
            vc=(vc,flags)
"""
HELPERS="""
def split_flags(flags,count):
    a=np.unpackbits(np.frombuffer(zlib.decompress(flags.numpy()),np.uint8),count=count*2)
    return torch.from_numpy(a.reshape(2,count)).cuda().bool()

def split_skip(flags,count,rows,pad):
    k,v=split_flags(flags,count)
    enabled=torch.cat([k[:,None].expand(-1,8),v[:,None].expand(-1,6),torch.ones_like(k[:,None])],1)
    return ~torch.nn.functional.pad(enabled.flatten(),(0,pad)).reshape_as(rows)
"""
def program(raw):
    raw=bid(raw)
    raw=swap(raw,'self.bid=asset.pop("bid")','self.duet=asset.pop("duet")')
    raw=swap(raw,'    bid_strength = 1.',COSTS+'    bid_strength = 1.')
    a=raw.index("        if self.bid_strength:\n")
    b=raw.index("\n            def shrink(g):",a)
    raw=raw[:a]+DECISIONS+raw[b:]
    # Full-width row mask and a small stream selector. rANS skips absent symbols.
    a=raw.index("def copy_encode(")
    b=raw.index("def latent_parents(",a)
    section=raw[a:b]
    section=swap(section,"    parent, cls = previous_rows(side, mask)\n    lanes =", """    v,flags=v
    parent, cls = previous_rows(side, mask)
    lanes =""")
    section=swap(section,"    available = torch.ones_like(symbols, dtype=torch.bool)","""    skip=split_skip(flags,_total,rows,pad)
    available = ~skip.flatten()[:symbols.numel()].reshape_as(symbols)""")
    section=swap(section,"    freq = (end - start).long()", """    freq = (end - start).long()
    start.masked_fill_(skip,0)
    freq.masked_fill_(skip,16384)""")
    section=swap(section,"words.cpu()), table","words.cpu()), (table,flags)")
    section=swap(section,"    seed, words = packed","""    table,flags=table
    seed, words = packed""")
    section=swap(section,"    borders = intervals(table.cuda(), cls, pad, len(seed))","""    borders = intervals(table.cuda(), cls, pad, len(seed))
    skip=split_skip(flags,total,rows,pad)""")
    section=swap(section,"        u = (state >> 14) * freq + m - start","""        u = (state >> 14) * freq + m - start
        u=torch.where(skip[j],state,u)
        decoded[j].masked_fill_(skip[j],0)""")
    section=swap(section,"    return k.contiguous(), v.contiguous(), gain,", "    return k.contiguous(), (v.contiguous(),flags), gain,")
    raw=raw[:a]+section+raw[b:]
    raw=raw.replace("len(offset) == 3 and isinstance(offset[2], torch.Tensor)","len(offset) == 3 and isinstance(offset[2], tuple)")
    # Use the correct low/high calibration for each stream at every position.
    raw=swap(raw,"        plan = pq_plan(counts, index.device)", """        vc,flags=vc
        pieces_mask=split_flags(flags,len(kc))
        plan = pq_plan(counts, index.device)""")
    raw=swap(raw,"        return edges, active, pieces","""        marks=active[None].repeat(2,1,1,1)
        marks.reshape(2,-1)[:,index]=pieces_mask
        return edges, marks, pieces""")
    raw=swap(raw,"                x[h, t] = (high.float() + low[h, t]).bfloat16()", """                valid=mask[j,i,h,t,None]
                x[h, t] = torch.where(valid,(high.float()+low[h,t]).bfloat16(),x[h,t])""")
    raw=swap(raw,"            positions[:, :, :4] = positions[:, :, -4:] = True",
             "            positions[..., :4] = positions[..., -4:] = True")
    raw=swap(raw,"                mask[i, :, 4:-4], scale[i, j, 1, :, None], scale[i, j, 0, :, None]",
             "                mask[j, i, :, 4:-4], scale[i, j, 1, :, None], scale[i, j, 0, :, None]")
    raw=swap(raw,"            parts = components(self, (fields, side), layers)","            parts = components(self, (fields, side), layers,mask)")
    raw=swap(raw,"def components(obj, packet, layers):","def components(obj, packet, layers,streams):")
    raw=swap(raw,"        sel = masks[i].repeat(2, 1)","        sel = streams[:,i].flatten(0,1)")
    raw=swap(raw,"            features = decode_features(parts, mask)","            features = decode_features(parts, mask.any(0))")
    raw=swap(raw,"        yield x.bfloat16(), z.bfloat16(), std, mask[i].repeat(2, 1)",
             "        yield x.bfloat16(), z.bfloat16(), std, mask[:,i].flatten(0,1)")
    a=raw.index("def channel_parts(")
    b=raw.index("def measure(",a)
    raw=raw[:a]+raw[a:b].replace("mask.size(2)","mask.size(-1)")+raw[b:]
    raw+=HELPERS+"\n"+inspect.getsource(two_prices)
    compile(raw,"compress.py","exec")
    return raw
