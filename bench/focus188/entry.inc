    @torch.inference_mode()
    def compress(self,kv,queries,info):
        ids=torch.as_tensor(info["input_ids"],device=kv[0][0].device).reshape(1,-1)
        n=ids.numel()
        weight=min(1.,max(0.,(demand(kv,queries,self.params["demand"])-.45)/.27))
        direct=weight>=.5
        peaks,obs,full,tokens=measure(self,kv,ids,direct)
        probes=None
        if weight<1:
            probes=future_queries(self,kv,ids)
            peaks=peaks*weight+sample_queries(kv,probes)*(1-weight)
        state=self.prepare(kv,queries,info)
        budget=self.reserve+(96-self.reserve)*weight
        for tight in (0,1,2):
            core=self.allocate(kv,*state,peaks,budget,weight,tight)
            payload=self.finalize(kv,core,obs,weight)
            if not direct:
                codes=normalized(self,payload[0][0][1])
                dz=directions(self,kv,self.recover(payload),state[0])
                payload=replace(payload,lloyd(codes+.35*dz))
            wire=pack_exact(self,payload,None)[0]
            bound=1474560*n//(1910 if direct else 1854)
            room=bound-archive_size((wire,None))-4864
            if room>=0:
                break
        del state,core
        block=None
        if direct:
            if room>=288*74:
                cap=min(48,room//(288*74),max(12,6*tokens[0].shape[1]))
                restored=self.recover(payload)
                teacher=estimate_teacher(self.model,kv,tokens,local_logits)
                ops=(local_logits,add_delta,continuation_fit)
                correction,_=choose_direct(self.model,restored,full,obs,tokens,teacher,cap,ops)
                block=block_pack(correction)
        elif room>2560:
            restored=self.recover(payload)
            cov=collect(restored,kv,probes)
            block=lowrank(cov,room,2.)
        packet=wire,block,direct
        assert archive_size(packet)*1851<=n*1474560
        return packet

    def inner_packet(self,packet):
        return unpack_exact(self,(packet[0],None))[0]

    @torch.inference_mode()
    def decompress(self,packet):
        layers=self.recover(self.inner_packet(packet))
        if packet[1] is None:
            return layers
        if packet[2]:
            return add_delta(layers,block_unpack(packet[1]))
        return apply(layers,packet[1],0.4)


