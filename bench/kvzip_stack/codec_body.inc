class KVCompressor:
    query_window = 32

    def __init__(self, model, tokenizer):
        a = torch.load(Path(__file__).with_name("assets.pt"), weights_only=True, map_location="cpu")
        self.model, self.tok = model, tokenizer
        self.retrieval = a["retrieval"].tolist()
        self.weights = a["weights"].tolist()
        self.scoring_heads = a["heads"].tolist()
        self.cfg = a["stack"]
        self.retention = self.cfg["keep"]
        self.lib = WireLibrary()

    def legacy_scores(self, kv, queries):
        return torch.stack([legacy_rank(k, q[:, :, -32:], self.scoring_heads[l])
                            for l, ((k, _), q) in enumerate(zip(kv, queries, strict=True))])

    def score(self, kv, queries, info):
        if self.cfg["selector"] == "legacy":
            return self.legacy_scores(kv, queries)
        return self.importance(kv, queries, info)

    def layout(self, n):
        if self.cfg["stage"] == "sequential":
            counts = self.budgets(n, len(self.weights))
            return [[self.sequential_count(count, head) for head in row]
                    for count, row in zip(counts, self.retrieval, strict=True)]
        middle = max(0, n - max(4000, n // 5) - 4)
        repeat = [middle if self.cfg["razor"] and not retrieval else 0
                  for row in self.retrieval for retrieval in row]
        capacity = [n - max(0, m-1) for m in repeat]
        counts = [min(cap, min(12, n) + int(m>0)) for cap,m in zip(capacity, repeat)]
        target = min(sum(capacity), max(sum(counts), round(len(counts)*n*self.retention)))
        remaining = target - sum(counts)
        active = [i for i in range(len(counts)) if counts[i]<capacity[i]]
        while remaining:
            mass = sum(self.weights[i//8] for i in active)
            shares = {i:remaining*self.weights[i//8]/mass for i in active}
            full = [i for i in active if shares[i]>=capacity[i]-counts[i]]
            if full:
                for i in full:
                    remaining -= capacity[i]-counts[i]
                    counts[i] = capacity[i]
                active = [i for i in active if counts[i]<capacity[i]]
            else:
                for i in active:
                    counts[i] += int(shares[i])
                for i in sorted(active, key=lambda i: shares[i]%1, reverse=True)[:target-sum(counts)]:
                    counts[i] += 1
                break
        return [list(zip(counts[i:i+8],repeat[i:i+8])) for i in range(0,len(counts),8)]

    @staticmethod
    def sequential_count(count, retrieval):
        middle = 0 if retrieval else max(0, count-max(4000,count//5)-4)
        return count-max(0,middle-1),middle

    def groups(self, rows):
        for retrieval in (False,True):
            buckets = {}
            for l,row in enumerate(rows):
                for h,(width,repeat) in enumerate(row):
                    if self.retrieval[l][h] == retrieval:
                        buckets.setdefault(width,[]).append((l,h,width,repeat))
            for members in buckets.values():
                for i in range(0,len(members),8):
                    yield members[i:i+8]

    @staticmethod
    def positions(score, start, count, tail):
        n = len(score)
        if count == n-start:
            return torch.arange(start,n,device=score.device)
        last = torch.arange(n-tail,n,device=score.device)
        if count<=tail:
            return last[-count:] if count else last[:0]
        body = score[start:n-tail].topk(count-tail, sorted=False).indices.sort().values + start
        return torch.cat((body,last))

    def indices(self, score, width, repeat):
        n = len(score)
        if self.cfg["stage"] == "sequential":
            count = width+max(0,repeat-1)
            return self.positions(score,0,count,min(n,8))
        if n<=12:
            return torch.arange(n,device=score.device)
        start = 4+repeat
        return torch.cat((torch.arange(4,device=score.device),
                          self.positions(score,start,width-4-int(repeat>0),8)))

    def head_pair(self, kv, scores, l, h, width, repeat):
        ix = self.indices(scores[l,h],width,repeat)
        pair = []
        for source in kv[l]:
            x = source[0,h]
            kept = x[ix]
            if repeat:
                if self.cfg["stage"] == "sequential":
                    background, tail = kept[4:4+repeat], kept[4+repeat:]
                else:
                    background, tail = x[4:4+repeat], kept[4:]
                kept = torch.cat((kept[:4],background.mean(0,keepdim=True,dtype=torch.float32).bfloat16(),tail))
            pair.append(kept)
        return pair

    def raw(self, kv, queries, scores):
        n = kv[0][0].size(2)
        rows = self.layout(n)
        packets = []
        for members in self.groups(rows):
            pairs = [self.head_pair(kv,scores,*member) for member in members]
            qs = [queries[l][0,4*h:4*h+4,-32:] for l,h,_,_ in members]
            # Fixed eight-lane geometry matches the historical factor codec.
            pairs.extend([[torch.zeros_like(t) for t in pairs[0]] for _ in range(8-len(pairs))])
            qs.extend([torch.zeros_like(qs[0]) for _ in range(8-len(qs))])
            pair = [torch.stack(stream)[None] for stream in zip(*pairs)]
            query = torch.cat(qs)[None]
            if self.cfg["pages"]:
                packet = encode_factors(pair,query,self.cfg["precision"],None)
            else:
                packet = encode_dense_pages(pair,query)
            packets.append(packet)
        return field_layout((n,rows),packets)

    def pack_fields(self, layout, fields):
        with ThreadPoolExecutor(6) as pool:
            return pack_wire(self.lib,self.cfg["wire"],layout,fields,pool)

    def unpack_fields(self, packet):
        with ThreadPoolExecutor(6) as pool:
            return unpack_wire(self.lib,self.cfg["wire"],packet,pool)

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        return self.pack_fields(*self.raw(kv,queries,self.score(kv,queries,info)))

    @torch.inference_mode()
    def decompress(self, compressed):
        (n,rows),packets = restore_fields(*self.unpack_fields(compressed))
        result = []
        for row in rows:
            sizes = [w+max(0,r-1) for w,r in row]
            width = max(sizes)
            assert 0 < width <= n
            k = torch.zeros(1,8,width,128,device="cuda",dtype=torch.bfloat16)
            v = torch.zeros_like(k)
            if min(sizes)==width:
                result.append((k,v))
            else:
                mask = torch.arange(width,device="cuda")[None,:]<torch.tensor(sizes,device="cuda")[:,None]
                result.append((k,v,mask[None]))
        for members,packet in zip(self.groups(rows),packets,strict=True):
            pair = (decode_factors(packet,self.cfg["precision"],None) if self.cfg["pages"]
                    else decode_dense_pages(packet))
            for lane,(l,h,width,repeat) in enumerate(members):
                for dest,stream in zip(result[l][:2],pair,strict=True):
                    x = stream[0,lane]
                    if repeat:
                        dest[0,h,:4] = x[:4]
                        dest[0,h,4:4+repeat] = x[4]
                        dest[0,h,4+repeat:width+repeat-1] = x[5:]
                    else:
                        dest[0,h,:width] = x
        return result


def encode_dense_pages(pair, query):
    n = pair[0].size(2)
    first = min(n,32)
    end = max(first,(n//32-1)*32)
    streams = []
    for kind,x in enumerate(pair):
        fields = [seal(torch.cat((x[:,:,:first],x[:,:,end:]),2),None)]
        if end>first:
            pages = x[0,:,first:end].reshape(-1,32,128)
            order = None
            if kind==0:
                means = query.float().abs().reshape(8,4,-1,128).mean((1,2))
                ranges = pages.float().amax(1)-pages.float().amin(1)
                order = (means.repeat_interleave((end-first)//32,0)*(ranges/3)).argsort(dim=-1,descending=True,stable=True)
                fields.append(seal(order.byte(),None))
            fields.extend(seal(t,None) for t in right_streams(pages,kind,"factor_mix",order))
        streams.append(fields)
    return n,streams


def decode_dense_pages(packet):
    n,streams=packet
    pair=[]
    for kind,stream in enumerate(streams):
        edge=unseal(stream[0],torch.bfloat16,None)
        if len(stream)==1:
            pair.append(edge)
            continue
        if kind==0:
            order=stream[1].cuda().long()
            x=restore_right([t.cuda() for t in stream[2:]],0,"factor_mix",order)
        else:
            x=restore_rows(stream[1].cuda(),2).reshape(-1,32,128)
        body=x.reshape(1,8,-1,128)
        pair.append(torch.cat((edge[:,:,:32],body,edge[:,:,32:]),2))
    return pair
