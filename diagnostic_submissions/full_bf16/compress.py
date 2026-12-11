class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        pass

    def compress(self, kv, queries, info):
        # Compact copies avoid serializing any larger backing storage of a view.
        return [(k.contiguous().clone(), v.contiguous().clone()) for k, v in kv]

    def decompress(self, compressed):
        return list(compressed)
