"""Build the topological memory over world-model embeddings of recorded frames.

    uv run python scripts/build_topo.py --ckpt runs/jepa_v1/latest.pt --radius 1.0
"""

from __future__ import annotations

import argparse
import json
import time

from gb_nav_jepa.topo import TopoMemory
from gb_nav_jepa.wm import load_world_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/jepa_v1/latest.pt")
    ap.add_argument("--data", default="data/nav_v1")
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--max_eps", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    wm = load_world_model(args.ckpt)
    mem = TopoMemory.build(wm, args.data, r=args.radius, max_eps=args.max_eps)
    out = args.out or args.ckpt.replace("latest.pt", f"topo_r{args.radius:g}.pt")
    mem.save(out)
    print(json.dumps(mem.info), f"{time.time() - t0:.0f}s ->", out)


if __name__ == "__main__":
    main()
