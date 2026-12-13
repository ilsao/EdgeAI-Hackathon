    @torch.inference_mode()
    def compress(self, kv, queries, info):
        ids = torch.as_tensor(info["input_ids"],device=kv[0][0].device).reshape(1,-1)
        n = ids.numel()
        weight = min(1.0,max(0.0,(demand(kv,queries,self.params["demand"])-0.45)/0.27))
        direct = weight>=0.5
        peaks,obs,full,tokens = measure(self,kv,ids,direct)
        if weight<1:
            peaks=peaks*weight + sample_future(self,kv,ids)*(1-weight)
        state=self.prepare(kv,queries,info)
        budget=self.reserve+(96-self.reserve)*weight
        for tight in (0,1,2):
            core=self.allocate(kv,*state,peaks,budget,weight,tight)
            payload=self.finalize(kv,core,obs,weight)
            if not direct:
                codes=normalized(self,payload[0][0][1])
                dz=directions(self,kv,self.recover(payload),state[0])
                payload=replace(payload,lloyd(codes+0.35*dz))
            wire=wire185(self,payload)
            bound=1474560*n//1852
            room=bound-archive_size(wire)-3072
            if room>=0 and (direct or tight or room>=3*288*74):
                break
        del state,core
        block=None
        if direct and room>=288*74:
            count=min(48,room//(288*74))
            restored=self.recover(payload)
            teacher=estimate_teacher(self.model,kv,tokens,local_logits)
            ops=(local_logits,encode_delta,add_delta,continuation_fit)
            block,_=choose_direct(self.model,restored,full,obs,tokens,teacher,count,ops)
        elif not direct and room>=288*74:
            count=min(40,room//(288*74))
            restored=self.recover(payload)
            probes=future_queries(self,kv,ids)
            block=select_delayed(self,kv,ids,restored,count,probes)
        packet=wire,block,direct
        assert archive_size(packet)*1851<=n*1474560
        return packet

    def inner_packet(self,packet):
        return unwire185(self,packet[0])

    @torch.inference_mode()
    def decompress(self,packet):
        inner=self.inner_packet(packet)
        layers=self.recover(inner)
        if packet[2]:
            return add_delta(layers,packet[1])
        if packet[1] is not None:
            return restore_delayed(layers,packet[1])
        return layers


