"""Build the standalone sparse probe-calibrated codec from locked v13 sources."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate/submissions"
BASE = SUB / "v13_exact"
DEFAULT = "asp_sparse"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def program(raw, options):
    def section(start, stop):
        i = raw.index(start)
        return raw[i:raw.index(stop, i + len(start))]

    def edit(txt, old, new):
        if txt.count(old) != 1:
            raise ValueError(f"Unexpected v13 source around {old!r}")
        return txt.replace(old, new)

    # Retain calibrated priors, KVZip replay, PQ kernels and decoder refinements.
    pre = section("import io\n", "    @torch.inference_mode()\n    def prepare(")
    pre = edit(pre, '        freq = asset.pop("freq")', '        asset.pop("freq")')
    pre = edit(pre, '        self.params["enc"], self.params["dec"] = ans_tables(freq)\n', '')
    body = (HERE / "sparse/codec.inc").read_text()
    header, methods, helpers = body.split("# >>>\n")
    defaults = dict(budget=372, detail=20, latent=3, correction=0.8, policies=3)
    for name, value in {**defaults, **options}.items():
        methods = edit(methods, "{" + name + "}", repr(value))
    detail = section("    def affine(", "    def allocate(")
    decode = section("    def unpack(", "\n\ndef features(")
    # Edge data is decoded from its own fields before calling unpack().
    decode = edit(decode, "        edges = []\n", "")
    decode = edit(decode, section("            edges.append(", "            for h, count"), "")
    decode = edit(decode, section("        edges = torch.stack(edges)", "        bits = np.packbits(mask."), "")
    decode = edit(decode, "            codes.cpu(),\n            step.cpu(),", "            None,\n            None,")
    decode = edit(decode, "        edges = (codes.cuda().float() * step.cuda()).bfloat16()", "        edges = codes")
    utils = section("\ndef features(", "\ndef measure(")
    utils = edit(utils, section("    step = (proj.abs()", "\n\ndef predicted("),
                 "    return proj.flatten(1)\n")
    probes = section("\ndef future_queries(", "\ndef sample_future(")
    probes = edit(probes, "                parts[i].append((q, logits.logsumexp(-1)))",
                 "                v = cache.layers[i].values[0, :, n:]\n"
                 "                tail_y = logits.softmax(-1).bfloat16() @ v\n"
                 "                parts[i].append((q, logits.logsumexp(-1), tail_y))")
    probes = edit(probes, "(torch.cat(u, 1), torch.cat(z, 1)) for u, z in",
                  "(torch.cat(u, 1), torch.cat(z, 1), torch.cat(v, 1)) for u, z, v in")
    text = "".join([
        header, pre, methods, detail, decode, utils, probes, 
        section("\ndef stats(", "\ndef signature("),
        section("\ndef deproject(", "\ndef replace("),
        section("\ndef directions(", "\ndef pack_bytes("),
        section("\ndef standardize_bytes(", "\ndef boundary_prediction("), helpers,
    ])
    compile(text, "compress.py", "exec")
    return text.encode()


def build(name=DEFAULT, **options):
    if not name.startswith("asp_sparse") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    files = {file: (BASE / file).read_bytes() for file in ("compress.py", "assets.pt")}
    hashes = {file: digest(data) for file, data in files.items()}
    if hashes != json.loads((HERE.parent / "v13/v13_exact.json").read_bytes()):
        raise ValueError("Unrecognized v13_exact input")
    files["compress.py"] = program(files["compress.py"].decode(), options)
    if len(files["compress.py"]) > 2**20 or len(files["assets.pt"]) > 100 * 2**20:
        raise ValueError("Submission too large")
    hashes["compress.py"] = digest(files["compress.py"])
    dest = SUB / name
    if dest.exists():
        if any(digest((dest / k).read_bytes()) != value for k, value in hashes.items()):
            raise FileExistsError(f"Different submission in {dest}. Choose a new suffix.")
    else:
        with TemporaryDirectory(dir=SUB) as temp:
            for file, data in files.items():
                (Path(temp) / file).write_bytes(data)
            Path(temp).rename(dest)
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=DEFAULT)
    parser.add_argument("--budget", type=int, default=372, choices=range(310, 505), metavar="B/T")
    parser.add_argument("--detail", type=int, default=20)
    parser.add_argument("--latent", type=int, choices=(3, 4), default=3)
    parser.add_argument("--correction", type=float, default=0.8)
    parser.add_argument("--policies", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    print(json.dumps(build(**vars(args)), indent=2))

