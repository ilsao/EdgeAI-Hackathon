"""Build asp_repeat with contextual sharing of residual codewords."""
import hashlib
from pathlib import Path

from build import base, materialize, swap


HERE = Path(__file__).resolve().parent
BASE_SHA256 = "70108dd9a5caaf4059792501ea46a8e73daeeda860fca6cab5bbec9d7d484c6f"


METHODS = '''
    repeat_mix = 1.0
    repeat_discount = 0.9

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        if n < 2048:
            return ("raw", [(k.clone(), v.clone()) for k, v in kv])
        wire, labels, coeff = self.encode_packet(kv, queries, info, False)
        return self.repack(wire), labels, coeff

    def encode_packet(self, kv, queries, info, tight):
        ids = torch.as_tensor(info["input_ids"], device=kv[0][0].device).reshape(1, -1)
        labels = lexical_rows(ids)
        groups = gram_groups(labels)
        scores, side, residual = self.prepare(kv, queries, info)
        # Delay all decisions involving the unknown downstream question.
        # Allocate the non-sketch budget to PQ rather than absolute INT4.
        priority = scores.clone()
        core = self.allocate(
            kv, scores, side, residual, priority, 0, 0, tight, ids, groups
        )
        del residual, priority
        payload = self.finalize(kv, core, None, 0)
        for _ in range(self.iters):
            codes = normalized(self, payload[0][0][1])
            dz = directions(self, kv, self.recover(payload), scores)
            payload = replace(payload, lloyd(codes + self.dz_step * dz))
        support = coded_mask(payload)
        coeff = transfer_rows(
            self, self.recover(payload), payload[0][0][1], support, groups, kv=kv, score=scores
        )
        return (pack_wire(payload), None), labels, coeff

    @torch.inference_mode()
    def decompress(self, packet):
        if packet[0] == "raw":
            return [
                (k, v, torch.ones(k.shape[:3], dtype=torch.bool, device=k.device))
                for k, v in packet[1]
            ]
        wire, labels, coeff = packet
        payload = self.inner_packet(wire)
        layers = self.recover(payload)
        if self.repeat_mix:
            transfer_rows(
                self, layers, payload[0][0][1], coded_mask(payload),
                gram_groups(labels), scale=coeff
            )
        return layers
'''

HELPERS = '''

def coded_mask(payload):
    ((fields, _), detail), _ = payload
    raw = np.frombuffer(zlib.decompress(fields[3].numpy()), dtype=np.uint8)
    core = torch.from_numpy(np.unpackbits(raw).reshape(36, 8, -1)).cuda().bool()
    core[:, :, :4] = core[:, :, -4:] = True
    core.view(-1)[detail[0].cuda().long()] = True
    return core
'''


def program():
    raw = base()
    if hashlib.sha256(raw.encode()).hexdigest() != BASE_SHA256:
        raise ValueError("asp_base changed. Check the generator source.")
    start = raw.index("    @torch.inference_mode()\n    def compress(")
    repack = raw.index("    @torch.inference_mode()\n    def repack(", start)
    packet = raw.index("    def encode_packet(", repack)
    inner = raw.index("    def inner_packet(", packet)
    decode = raw.index("    @torch.inference_mode()\n    def decompress(", inner)
    rest = raw.index("    def finalize(", decode)
    code = raw[:start] + METHODS + "\n" + raw[repack:packet] + raw[inner:decode] + raw[rest:]
    code = swap(code, '"""Rate-constrained shared sketch.', '"""Contextual sharing of residual codewords.')
    code = swap(code, "    reserve = 24\n", "")
    code = swap(code, "    residual_budget = 239", "    residual_budget = 294")
    code = swap(code, "stats, budget, weight, tight, ids):", "stats, budget, weight, tight, ids, groups):")
    code = swap(code, "        rank.view(-1)[picked] = -1", """        rank.view(-1)[picked] = -1
        rank = share_budget(rank, groups, self.repeat_discount)""")
    return code + HELPERS + (HERE / "sparse/repeat.inc").read_text()


if __name__ == "__main__":
    materialize("asp_repeat", program())

