import torch


class KVCompressor:
    query_window = 64
    group_size = 32
    bits = 4  # Supported: 2, 4, 8

    def __init__(self, model, tokenizer):
        pass

    @staticmethod
    def _pack(q, bits):
        n = 8 // bits
        q = q.reshape(*q.shape[:-1], -1, n)
        packed = q[..., 0].clone()
        for i in range(1, n):
            packed.bitwise_or_(q[..., i] << (i * bits))
        return packed.contiguous()

    @staticmethod
    def _unpack(packed, bits):
        mask = (1 << bits) - 1
        return torch.stack(
            [(packed >> i) & mask for i in range(0, 8, bits)],
            dim=-1,
        ).flatten(-2)

    @classmethod
    def _quantize(cls, x, group_size, bits):
        length = x.shape[-1]
        pad = (-length) % group_size
        if pad:
            # Repeat the last element to avoid changing group extrema.
            x = torch.cat((x, x[..., -1:].expand(*x.shape[:-1], pad)), dim=-1)
        groups = x.reshape(*x.shape[:-1], -1, group_size).float()
        lo = groups.amin(dim=-1, keepdim=True).to(torch.bfloat16)
        hi = groups.amax(dim=-1, keepdim=True)
        scale = ((hi - lo.float()) / ((1 << bits) - 1)).clamp_min(1e-30).to(torch.bfloat16)
        q = ((groups - lo.float()) / scale.float()).round_().clamp_(0, (1 << bits) - 1).to(torch.uint8)
        return cls._pack(q, bits), scale.contiguous(), lo.contiguous(), length

    @classmethod
    def _dequantize(cls, data, bits):
        packed, scale, lo, length = data
        q = cls._unpack(packed, bits).float()
        x = (q * scale.float() + lo.float()).to(torch.bfloat16)
        return x.flatten(-2)[..., :length].contiguous()

    @torch.no_grad()
    def compress(self, kv, queries, info):
        bits = self.bits
        group_size = self.group_size
        if bits not in (2, 4, 8) or group_size <= 0 or group_size % (8 // bits):
            raise ValueError('Invalid quantization configuration')
        layers = []
        for key, value in kv:
            # K: group along token dimension, independently per channel.
            k = self._quantize(key.transpose(-1, -2), group_size, bits)
            # V: group along channel dimension, independently per token.
            v = self._quantize(value, group_size, bits)
            layers.append((k, v))
        return {'bits': bits, 'layers': layers}

    @torch.no_grad()
    def decompress(self, compressed):
        bits = compressed['bits']
        result = []
        for k, v in compressed['layers']:
            key = self._dequantize(k, bits).transpose(-1, -2).contiguous()
            value = self._dequantize(v, bits)
            result.append((key, value))
        return result
