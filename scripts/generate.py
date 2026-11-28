"""Generate episodes as JSONL.

    python scripts/generate.py --map map_a --n 1000 --seed 0 --out data/map_a.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cluedo.core.transforms import TRANSFORMS  # noqa: E402
from cluedo.dataset import generate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="map_a")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--randomize-map", action="store_true", help="apply random rotations/reflections (off for now)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    transforms = TRANSFORMS if a.randomize_map else ("id",)
    eps = generate(a.map, a.n, a.seed, transforms=transforms)
    out = a.out or f"data/{a.map}.jsonl"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    print(f"wrote {len(eps)} episodes to {out}")


if __name__ == "__main__":
    main()
