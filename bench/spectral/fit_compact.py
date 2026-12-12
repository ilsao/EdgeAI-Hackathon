"""Fixed-width compact residual training, identical to fit_rates with SMALL=1."""

import os

from fit_rates import run

if __name__ == "__main__":
    os.environ["SMALL"] = "1"
    run(256)
