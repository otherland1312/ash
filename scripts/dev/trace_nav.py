"""Debug trace of a topo navigator: per step the true tile (RAM, for reading only), the node the
planner believes it is at, its distance to the goal, and the button.

    uv run python scripts/dev/trace_nav.py free_forest_7 --goal pewter_city_south --steps 300 --every 10 \
        --topo runs/jepa_v8/topo_r1_doors_pix0.5.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nav import make_navs  # noqa: E402

from gb_nav_jepa.agent import Places  # noqa: E402
from gb_nav_jepa.emu import GameBoy  # noqa: E402
from gb_nav_jepa.planner import global_pos  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start")
    ap.add_argument("--goal", default="pewter_city_south")
    ap.add_argument("--nav", default="topodr-k5+jepa-latent-n2-b")
    ap.add_argument("--ckpt", default="runs/jepa_v8/latest.pt")
    ap.add_argument("--topo", default=None)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--rom", default="roms/red.gb")
    args = ap.parse_args()
    nav = make_navs([args.nav], args.ckpt, 4, topo=args.topo)[0]
    gb = GameBoy(args.rom)
    gb.load_file(f"states/{args.start}.state")
    place = Places.load().goal(args.goal)
    goal = Places.load().goal(args.goal)
    nav.reset()
    nav.forget()
    m = gb.pyboy.memory
    for t in range(args.steps):
        if global_pos(gb) == (place.gx, place.gy):
            print(f"{t:4d} arrived")
            return
        m[0xD0DB] = 0xFF
        a = "b" if gb.state().text_open else nav.act(gb, goal)
        if t % args.every == 0:
            here = getattr(nav, "_last_here", None)
            d = nav._dist[here] if here is not None and getattr(nav, "_dist", None) is not None else None
            print(f"{t:4d} map {m[0xD35E]:#04x} ({m[0xD362]:2d},{m[0xD361]:2d}) inside {nav.inside} "
                  f"here {here} dist {d} -> {a}", flush=True)
        gb.step(a)
        nav.observe(gb.frame(), gb.last_fade)
    print("budget")


if __name__ == "__main__":
    main()
