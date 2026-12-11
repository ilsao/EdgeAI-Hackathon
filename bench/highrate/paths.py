"""Filesystem locations of the standalone codecs used by the high-rate benchmarks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "highrate" / "variants"


def codec_directory(name):
    if name == "razor_guarded":
        return ROOT / "diagnostic_submissions" / name
    return VARIANTS / name
