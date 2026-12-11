"""Full-position Qwen3-8B transform codec. The fixed allocation is stored in assets.pt."""
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


def rotate(x, trig, inverse=False):
    c, s = trig
    a, b = x.float().chunk(2, -1)
    if inverse:
        return torch.cat((a*c + b*s, b*c - a*s), -1)
    return torch.cat((a*c - b*s, b*c + a*s), -1)


def pack(x, bits):
    x = x.flatten().byte()
    per = 8 // bits
    pad = (-x.numel()) % per
    if pad:
        x = torch.cat((x, x.new_zeros(pad)))
    lanes = x.reshape(-1, per)
    out = lanes[:, 0].clone()
    for i in range(1, per):
        out |= lanes[:, i] << (i*bits)
    return out


def as_bytes(x):
    return x.contiguous().view(torch.uint8).flatten()


def quantize(x, bits):
    x = x.float()
    lo = x.amin(-1, keepdim=True).half()
    scale = ((x.amax(-1, keepdim=True) - lo.float()) / ((1 << bits)-1)).half()
    code = ((x-lo.float()) / scale.float().clamp_min(1e-10)).round().clamp_(0,(1 << bits)-1)
    return [as_bytes(lo), as_bytes(scale), pack(code, bits)]


class Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, count, dtype=torch.uint8):
        size = count * torch.empty((), dtype=dtype).element_size()
        data = self.data.narrow(0, self.pos, size)
        self.pos += size
        if dtype != torch.uint8:
            data = data.clone().view(dtype)
        return data

    def quant(self, rows, width, bits):
        lo = self.take(rows, torch.float16).float()[:,None]
        scale = self.take(rows, torch.float16).float()[:,None]
        count = rows * width
        packed = self.take((count*bits+7)//8)
        mask = (1 << bits)-1
        lanes = [(packed >> shift) & mask for shift in range(0,8,bits)]
        code = torch.stack(lanes, -1).flatten()[:count].reshape(rows,width)
        return code.float()*scale+lo


def deflate(data, pool):
    view = memoryview(data.cpu().numpy())
    chunk = 1 << 20
    parts = list(pool.map(lambda x: zlib.compress(x, 1),
                          (view[i:i+chunk] for i in range(0,len(view),chunk))))
    header = struct.pack(f"<I{len(parts)}I", len(parts), *(len(p) for p in parts))
    return torch.frombuffer(bytearray(b"".join([header, *parts])), dtype=torch.uint8)


def inflate(data, pool, device):
    view = memoryview(data.cpu().numpy())
    chunks, = struct.unpack_from("<I", view)
    offset = 4 + 4*chunks
    parts = []
    for size in struct.unpack_from(f"<{chunks}I", view, 4):
        parts.append(view[offset:offset+size])
        offset += size
    assert offset == len(view)
    raw = bytearray(b"".join(pool.map(zlib.decompress, parts)))
    return torch.frombuffer(raw, dtype=torch.uint8).to(device)


class KVCompressor:
    query_window = 32

    def __init__(self, model, tokenizer):
        assets = torch.load(Path(__file__).with_name("assets.pt"), weights_only=True, map_location="cpu")
        self.method = assets["method"]
        self.device = torch.device("cuda")
        self.basis = assets["basis"].to(self.device, torch.float32)
        self.mean = assets["mean"].to(self.device, torch.float32).unsqueeze(2)
        self.inv_freq = assets["inv_freq"].to(self.device)
        self.groups = []
        for layer in assets.get("layout", []):
            grouped = {}
            for head, layout in enumerate(layer):
                for start, width, bits in layout:
                    if bits:
                        grouped.setdefault((width,bits), []).append((head,start))
            entries = []
            for (width,bits), indices in sorted(grouped.items()):
                heads, start = torch.tensor(indices, device=self.device).T
                channels = start[:,None]+torch.arange(width, device=self.device)
                entries.append((width,bits,heads[:,None],channels))
            self.groups.append(entries)

    def trig(self, start, end):
        freq = torch.arange(start,end, device=self.device, dtype=torch.float32)[:,None]*self.inv_freq
        return freq.cos(), freq.sin()

    def encode_hybrid(self, z, query):
        k, v = z[:8], z[8:]
        n = k.size(1)
        pad = (-n) % 64
        if pad:
            k = torch.cat((k,k[:,-1:].expand(-1,pad,-1)),1)
        page = k.reshape(8,-1,64,128).transpose(2,3)
        if self.method == "kitty":
            score = page.abs().mean(-1)
            if pad:
                score[:,-1] = page[:,-1,:,:64-pad].abs().mean(-1)
        else:
            score = (page.amax(-1)-page.amin(-1))*query[:,None]
        order = score.argsort(dim=2, descending=True, stable=True)
        ranked = page.gather(2,order.unsqueeze(-1).expand_as(page))
        out = [as_bytes(order.byte())]
        bf, four = (0,16) if self.method == "kitty" else (6,38)
        if bf:
            out.append(as_bytes(ranked[:,:,:bf].bfloat16()))
        out.extend(quantize(ranked[:,:,bf:bf+four],4))
        out.extend(quantize(ranked[:,:,bf+four:],2))
        out.extend(quantize(v.reshape(-1,64),2))
        return out

    def decode_hybrid(self, reader, n):
        pages = (n+63)//64
        order = reader.take(8*pages*128).reshape(8,pages,128).long()
        bf, four = (0,16) if self.method == "kitty" else (6,38)
        pieces = []
        if bf:
            pieces.append(reader.take(8*pages*bf*64,torch.bfloat16).reshape(8,pages,bf,64).float())
        for width,bits in ((four,4),(128-bf-four,2)):
            pieces.append(reader.quant(8*pages*width,64,bits).reshape(8,pages,width,64))
        ranked = torch.cat(pieces,2)
        keys = torch.empty_like(ranked).scatter_(2,order.unsqueeze(-1).expand_as(ranked),ranked)
        k = keys.transpose(2,3).reshape(8,-1,128)[:,:n]
        v = reader.quant(8*n*2,64,2).reshape(8,n,128)
        return torch.cat((k,v))

    @torch.no_grad()
    def compress(self, kv, queries, info):
        length = kv[0][0].shape[2]
        start = min(4,length)
        end = max(start,length-128)
        trig = self.trig(start,end)
        blocks = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for l, ((key,val),q) in enumerate(zip(kv,queries,strict=True)):
                x = torch.cat((key[0], val[0]))
                edge = torch.cat((x[:,:start],x[:,end:]),1)
                parts = [as_bytes(edge)]
                if end > start:
                    middle = torch.cat((rotate(x[:8,start:end],trig,True), x[8:,start:end].float()))
                    z = (middle-self.mean[l]) @ self.basis[l]
                    if self.method == "dp":
                        by_channel = z.transpose(1,2)
                        for width,bits,h,c in self.groups[l]:
                            parts.extend(quantize(by_channel[h,c].transpose(1,2),bits))
                    else:
                        query = None
                        if self.method == "mix":
                            q = q[0,:,-32:]
                            q0 = rotate(q, self.trig(length-q.size(1),length),True)
                            projected = q0.reshape(8,-1,128) @ self.basis[l,:8]
                            query = projected.abs().mean(1)
                        parts.extend(self.encode_hybrid(z,query))
                blocks.append(deflate(torch.cat(parts),pool))
        return length, blocks

    @torch.no_grad()
    def decompress(self, compressed):
        length, blocks = compressed
        start = min(4,length)
        end = max(start,length-128)
        n = end-start
        trig = self.trig(start,end)
        result = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for l, block in enumerate(blocks):
                reader = Reader(inflate(block,pool,self.device))
                edge = reader.take(16*(length-n)*128,torch.bfloat16).reshape(16,length-n,128)
                if n:
                    if self.method == "dp":
                        z = torch.zeros(16,128,n,device=self.device)
                        for width,bits,h,c in self.groups[l]:
                            vals = reader.quant(h.numel()*n,width,bits)
                            z[h,c] = vals.reshape(-1,n,width).transpose(1,2)
                        z = z.transpose(1,2)
                    else:
                        z = self.decode_hybrid(reader,n)
                    x = z @ self.basis[l].transpose(1,2) + self.mean[l]
                    x[:8] = rotate(x[:8],trig)
                    x = torch.cat((edge[:,:start],x.bfloat16(),edge[:,start:]),1)
                else:
                    x = edge
                assert reader.pos == reader.data.numel()
                result.append((x[:8].unsqueeze(0),x[8:].unsqueeze(0)))
        return result
