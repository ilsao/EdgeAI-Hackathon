"""Synthetic harness for variants of the frozen shared-projection codec."""

import copy
from types import MethodType

import torch


def make(obj, name):
    if name == "standalone":
        if not hasattr(obj, "standalone"):
            from common import ROOT
            from evaluate import codec

            obj.standalone = codec(
                ROOT / "highrate/submissions/spectral/compress.py",
                1,
                obj.model,
                obj.tok,
            )
        return obj.standalone
    if name == "latent":
        return obj
    if not hasattr(obj, "methods"):
        obj.methods = {}
    if name in obj.methods:
        return obj.methods[name]
    trial = copy.copy(obj)
    trial.params = dict(obj.params)
    if name.startswith("narrow"):
        from posterior import narrow

        trial = copy.copy(make(obj, "joint1"))
        narrow(trial, name[6:])
    elif name.startswith("extra"):
        from posterior import attach

        trial = copy.copy(make(obj, "joint1"))
        attach(trial, name[5:])
    elif name.startswith("vote"):
        from means import attach

        trial = copy.copy(make(obj, "joint1"))
        attach(trial, name[4:])
    elif name.startswith("power"):
        import os

        from precision import configure

        trial = copy.copy(make(obj, os.environ["VARIANT"]))
        trial.params = dict(trial.params)
        trial.gain = tuple(map(float, name[5:].split("x")))
        configure(trial, "1")
    elif name.startswith("joint"):
        import os

        from precision import configure

        trial = copy.copy(make(obj, os.getenv("VARIANT", "dim384x8")))
        trial.params = dict(trial.params)
        configure(trial, name[5:])
    elif name.startswith("compact"):
        from rates import compact

        compact(trial, name[7:])
    elif name.startswith("dim"):
        from rates import configure

        configure(trial, name[3:])
    elif name.startswith("ratio"):
        trial.ratio = float(name[5:])
    elif name == "all":

        def select(self, scores, ratio):
            m = torch.ones_like(scores, dtype=torch.bool)
            m[:, :, :4] = m[:, :, -4:] = False
            return m

        trial.select = MethodType(select, trial)
    else:
        raise ValueError(name)
    obj.methods[name] = trial
    return trial
