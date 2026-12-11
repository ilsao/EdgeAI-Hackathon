"""Build standalone variants with identical code and fixed method-specific assets."""
from pathlib import Path
from shutil import copyfile

import torch

ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS = ROOT / "diagnostic_submissions"
ARMS = {
    "razor_puzzle_int4": ("factor_int4", 1.0),
    "razor_puzzle_mix": ("factor_mix", 1.0),
    "compress90_razor_mix": ("dense_mix", 0.9),
    "compress90_razor_puzzle_mix": ("factor_mix", 0.9),
}


def main():
    retrieval = torch.load(SUBMISSIONS/"razor/assets.pt", weights_only=True, map_location="cpu")["retrieval"]
    selector = torch.load(ROOT/"calibration_variants/D_mixkvq/assets.pt", weights_only=True, map_location="cpu")
    source = SUBMISSIONS/"razor_puzzle_int4/compress.py"
    for name, (method, retention) in ARMS.items():
        dest = SUBMISSIONS/name
        dest.mkdir(exist_ok=True)
        if dest/"compress.py" != source:
            copyfile(source, dest/"compress.py")
        params = dict(retrieval=retrieval, method=method, retention=retention)
        if retention < 1:
            params.update(heads=selector["heads"], weights=selector["weights"])
        torch.save(params, dest/"assets.pt")


if __name__ == "__main__":
    main()
