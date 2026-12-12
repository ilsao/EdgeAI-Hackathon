"""Independent experimental codec factory."""


def make(p, key, model, tok):
    if key.startswith("mix"):
        import blend
        import distinct

        scale, alpha, *rate = map(float, key[3:].split("x"))
        obj = make(p, "broad", model, tok)
        if scale:
            blend.attach(obj, scale)
        if alpha:
            distinct.attach(obj, alpha)
        if rate:
            obj.ratio = rate[0]
        return obj
    if key in ("broad", "broad100", "blend", "blend100"):
        import hashlib
        import json

        directory = p.ROOT / "highrate/submissions" / key
        lock = json.loads((p.ROOT / "bench" / key / "freeze.json").read_text())
        assert all(
            hashlib.sha256((directory / k).read_bytes()).hexdigest() == v
            for k, v in lock.items()
        )
        return p.codec(directory / "compress.py", 1, model, tok)
    source = (
        "latent" if not (key == "spectral" or key.startswith("rate")) else "spectral"
    )
    obj = p.codec(
        p.ROOT / "highrate/submissions" / source / "compress.py", 1, model, tok
    )
    if key.startswith("bias"):
        import center
        import wide

        wide.setup(obj, "0x256")
        blocks, strength = key[4:].split("x")
        center.attach(obj, int(blocks), float(strength))
    elif key.startswith("fill"):
        import wide

        wide.setup(obj, "0x256")
        obj.fill = float(key[4:])
    elif key.startswith("pq"):
        import books

        books.use(obj, key[2:])
    elif key.startswith("weighted"):
        import weighted

        weighted.attach(obj, float(key[8:]))
    elif key.startswith("gain"):
        obj.gain = tuple(map(float, key[4:].split("x")))
    elif key.startswith("wide"):
        import wide

        wide.setup(obj, key[4:])
    elif key.startswith("match"):
        import correct

        correct.attach(obj, *map(float, key[5:].split("b")))
    elif key.startswith(("init", "rate")):
        obj.ratio = float(key[4:])
    elif key not in ("latent", "spectral"):
        raise ValueError(key)
    return obj
