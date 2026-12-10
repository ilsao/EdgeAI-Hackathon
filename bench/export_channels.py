"""Export a locked channel recipe in the competition's two-file format."""
import argparse
import json
from pathlib import Path
from shutil import copyfile


def main():
    root = Path(__file__).resolve().parents[1]
    recipes = json.loads((root / "bench/channel-recipes.json").read_text())["recipes"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=sorted(recipes))
    parser.add_argument("destination", type=Path, help="new submission directory")
    args = parser.parse_args()
    source = root / "calibration_variants/D_channels"
    text = (source / "compress.py").read_text()
    default = '    recipe = ("kitty", 0, 16, 2)'
    assert text.count(default) == 1
    exported = text.replace(default, f"    recipe = {tuple(recipes[args.arm])!r}")
    compile(exported, "compress.py", "exec")
    args.destination.mkdir(parents=True, exist_ok=False)
    (args.destination / "compress.py").write_text(exported, encoding="utf-8")
    copyfile(source / "assets.pt", args.destination / "assets.pt")


if __name__ == "__main__":
    main()
