"""Build the topological memory over world-model embeddings of recorded frames.

    uv run python scripts/build_topo.py --ckpt runs/jepa_v1/latest.pt --radius 1.0
"""

from __future__ import annotations

import argparse
import json
import time

from gb_nav_jepa.eye import VJepaEye
from gb_nav_jepa.topo import TopoMemory
from gb_nav_jepa.wm import load_world_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/jepa_v1/latest.pt")
    ap.add_argument("--data", default="data/nav_v1")
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--max_eps", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pixel_edges", action="store_true", help="edges from pixels only (connects buildings; see TopoMemory.build)")
    ap.add_argument("--doors", default=None, metavar="PROBE",
                    help="door-context memory (TopoMemory.build_doors) with this indoor probe, e.g. runs/jepa_v7/indoor_probe.pt")
    ap.add_argument("--pix_w", type=float, default=0.0,
                    help="doors only: key = [latent, pix_w * 8x8 thumbnail], splits screens the encoder merges")
    ap.add_argument("--z_w", type=float, default=1.0, help="doors + pix_w: weight of the latent in the key")
    ap.add_argument("--eye", type=float, default=0.0, metavar="EYE_W",
                    help="doors: recognise places with a frozen V-JEPA 2 (this weight) instead of the JEPA latent")
    args = ap.parse_args()
    t0 = time.time()
    wm = load_world_model(args.ckpt)
    if args.doors:
        mem = TopoMemory.build_doors(wm, args.data, args.doors, r=args.radius, max_eps=args.max_eps, pix_w=args.pix_w, z_w=args.z_w,
                                     eye=VJepaEye() if args.eye else None, eye_w=args.eye)
    else:
        mem = TopoMemory.build(wm, args.data, r=args.radius, max_eps=args.max_eps, pixel_edges=args.pixel_edges)
    out = args.out or args.ckpt.replace("latest.pt", f"topo_r{args.radius:g}{'_doors' if args.doors else ''}{f'_pix{args.pix_w:g}' if args.pix_w else ''}{f'_z{args.z_w:g}' if args.z_w != 1 else ''}{f'_eye{args.eye:g}' if args.eye else ''}.pt")
    mem.save(out)
    print(json.dumps(mem.info), f"{time.time() - t0:.0f}s ->", out)


if __name__ == "__main__":
    main()
