"""Assemble one portable Python file with no external dependency beyond the contest API."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate" / "submissions"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build():
    def read(name):
        path = SUB / name
        lock = json.loads((HERE.parent / name / (name + ".json")).read_bytes())
        assert all(digest(path / k) == v for k, v in lock.items())
        return (path / "compress.py").read_text()

    def span(s, left, right):
        return s[s.index(left) : s.index(right, s.index(left) + 1)]

    raw = read("sentry192")
    cfg = json.loads((HERE / "release.json").read_text())

    def src(path):
        return (HERE / (path + ".py")).read_text()

    raw += "\n" + src("binary").split("import torch", 1)[1] + "\n"
    raw = raw.replace(
        "    fields = list(wire)\n",
        """    fields = list(wire)
    # Use the token counts across KV heads as a second marginal of the sparse mask.
    candidate = encode_bitmap(fields[0],fields[5],payload[0][0][0][3])
    if archive_size(candidate)<archive_size(fields[2]):
        fields[2]=candidate
""",
    )
    raw = raw.replace(
        "def mask_decode(counts, n, mask):\n",
        """def mask_decode(counts, n, mask):
    if isinstance(mask,tuple) and len(mask)==4:
        return decode_bitmap(counts,n,mask)
""",
    )
    assert "return decode_bitmap(" in raw and "candidate = encode_bitmap(" in raw
    if cfg["boundary"]:
        raw += "\n" + "def edge_laws(" + src("boundary").split("def edge_laws(", 1)[1]
        raw = raw.replace(
            "compact_wire(wire, payload), block",
            "compact_wire(self,wire,payload), block",
        )
        raw = raw.replace(
            "def compact_wire(wire, payload):", "def compact_wire(obj,wire,payload):"
        )
        raw = raw.replace(
            "    fields = list(wire)\n",
            """    fields = list(wire)
    edge, step = payload[0][0][0][1:3]
    est = boundary_prediction(obj.params["predictor"],fields[5],step)
    encoded = edge_encode(edge,est,edge_laws())
    bundle = fields[1][0], fields[1][3], encoded
    if archive_size(bundle) < archive_size(fields[1]):
        fields[1]=bundle
""",
        )
        raw = raw.replace(
            "    p[:, :, :, :3] = center\n",
            """    if len(chunks)==3:
        p[:,:,:,3:]=edge_decode(chunks[2],p,edge_laws(),ans_tables)
        for j,(use,blob) in enumerate(chunks[:2]):
            codes=plain_bytes(blob,torch.int8,(36,8,3,128))
            p[:,j,:,:3] = codes + center[:,j] if use else codes
        return p
    p[:, :, :, :3] = center
""",
        )
        assert (
            "edge_decode(chunks" in raw
            and "compact_wire(self," in raw
            and "edge_encode(edge," in raw
        )
    assert cfg["direct"] == "rescue"
    raw += "\n" + span(src("../factor193/rescue"), "def weighted(", "def install(")
    raw = raw.replace(
        "    return result, best\n",
        "    return recover_prefix(model,rec,full,tokens,labels,result,best,count,goal)\n",
    )
    assert "return recover_prefix(" in raw
    if cfg["contrast"]:
        raw += "\n" + span(src("contrast_dev"), "def contrast(", "def compare_packets(")
        raw = raw.replace(
            "self.model, restored, full, obs, tokens, teacher, cap, ops\n",
            "self.model, restored, full, obs, tokens, teacher, cap, ops, contrast(self.model,kv,ids,teacher[1])\n",
        )
        raw = raw.replace(
            "def choose_direct(model, rec, full, obs, pair, teacher, count, ops):",
            "def choose_direct(model, rec, full, obs, pair, teacher, count, ops, alternative):",
        )
        raw = raw.replace(
            "ranked.append((float(rank), block))",
            "ranked.append((float(rank),block, int(first_y.argmax()) if alternative is not None else None))",
        )
        raw = raw.replace(
            "    for _loss, block in ranked:",
            """    if alternative is not None:
        for _,block,index in ranked:
            if index==alternative:
                return block,0
    for _loss, block, _ in ranked:""",
        )
        assert (
            "contrast(self.model," in raw
            and "return block,0" in raw
            and "int(first_y.argmax())" in raw
        )
    chosen = cfg["delayed"]
    if chosen in ("span", "union", "fixed"):
        raw += "\n" + span(src("cloze_dev"), "def hidden_spans(", "def variants(")
        inc = {"span": "a+c", "union": "a+b+c", "fixed": "a+.5*(b+c)"}[chosen]
        calc = "a=collect(restored,kv,probes)\n"
        if chosen != "span":
            calc += "            b=collect(restored,kv,readbacks(self,kv,ids))\n"
        calc += (
            "            c=collect(restored,kv,cloze(self,kv,ids))\n            cov="
            + inc
            + "\n"
        )
        raw = raw.replace(
            span(
                raw,
                "cov = collect(restored, kv, probes)",
                "            heads, off, (code, scales) = lowrank",
            ),
            calc,
        )
        assert "cloze(self,kv,ids)" in raw
    elif chosen in ("stagger", "weighted", "both"):
        z = src("lattice_dev")
        raw = raw.replace(
            span(raw, "def predicted(", "def adjust("),
            span(z, "def projected(", "def shared("),
        )
        raw = raw.replace(
            span(raw, "def shared(", "def components("),
            span(z, "def shared(", "def variants("),
        )
        raw = raw.replace(span(raw, "def lloyd(", "def deproject("), "")
        raw = raw.replace(
            "lloyd(codes + 0.35 * dz)",
            f'lattice(codes+0.35*dz,self.params["sigma"],{chosen != "weighted"},{int(chosen != "stagger")})',
        )
        assert "lattice(codes" in raw
    else:
        assert chosen == "equal"
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    assert name == "detail194"
    dst = SUB / name
    dst.mkdir(exist_ok=True)
    assert not (HERE / "locked.json").exists()
    if len(sys.argv) == 2:
        (dst / "compress.py").write_text(build())
        shutil.copyfile(SUB / "sentry192/assets.pt", dst / "assets.pt")
    else:
        lock = {k: digest(dst / k) for k in ("compress.py", "assets.pt")}
        print(lock)
        (HERE / (name + ".json")).write_text(json.dumps(lock, indent=2) + "\n")
