class KVCompressor:
    def __init__(self, model, tokenizer):
        pass

    def compress(self, kv, queries, info):
        return [(k.clone(), v.clone()) for k, v in kv]

    def decompress(self, compressed):
        return compressed
