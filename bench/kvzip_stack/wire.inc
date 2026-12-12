class DeflateLibrary:
    def pack(self,data,unused):
        compressed=zlib.compress(data,1)
        raw=len(compressed)>=len(data)
        return len(data),raw,torch.frombuffer(bytearray(data if raw else compressed),dtype=torch.uint8)

    def unpack(self,packet,unused):
        length,raw,payload=packet
        data=payload.numpy().tobytes()
        restored=data if raw else zlib.decompress(data)
        assert len(restored)==length
        return restored


def pack_wire(lib,mode,layout,fields,pool):
    if mode=="zstd":
        keys=list(fields)
        chunks=[fields[k].tobytes() for k in keys]
        return layout,(keys,list(map(len,chunks)),lib.pack(b"".join(chunks),False))
    def encode(item):
        k,values=item
        return k,[lib.pack(col.tobytes(),False) for col in values.T]
    return layout,dict(pool.map(encode,fields.items()))


def unpack_wire(lib,mode,payload,pool):
    layout,data=payload
    if mode=="zstd":
        keys,sizes,packet=data
        raw=memoryview(lib.unpack(packet,False))
        offset=0
        fields={}
        for k,size in zip(keys,sizes,strict=True):
            fields[k]=raw[offset:offset+size]
            offset+=size
        assert offset==len(raw)
    else:
        def decode(item):
            key,cols=item
            values=[np.frombuffer(lib.unpack(c,False),dtype=np.uint8) for c in cols]
            return key,memoryview(np.stack(values,axis=1)).cast("B")
        fields=dict(pool.map(decode,data.items()))
    return layout,fields
