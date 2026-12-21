"""Cross-building navigation test: go_to a place that is only reachable through doors / gate buildings.

Scored from RAM (arrival = the place's tile), the same for every navigator. Uses the harness's text-box
handling (press b) and stops on battles (start states keep a repel active).
    uv run python scripts/eval_cross.py --navs oracle topo-k5+jepa-latent-n2-b --ckpt runs/jepa_v7/latest.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_nav import make_navs  # noqa: E402

from gb_nav_jepa.agent import Places  # noqa: E402
from gb_nav_jepa.emu import GameBoy  # noqa: E402
from gb_nav_jepa.planner import global_pos  # noqa: E402

STARTS = ["story_viridian_north", "story_road_2", "free_route_2_south", "free_forest_south",
          "free_forest_3", "free_forest_7", "free_forest_11", "free_forest_exit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--navs", nargs="+", default=["oracle"])
    ap.add_argument("--ckpt", default="runs/jepa_v7/latest.pt")
    ap.add_argument("--goal", default="pewter_city_south")
    ap.add_argument("--starts", nargs="+", default=STARTS)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--out", default="runs/eval_cross")
    ap.add_argument("--topo", default=None, help="memory file for topo* navigators (default: next to the ckpt)")
    args = ap.parse_args()
    goal_place = Places.load().goal(args.goal)
    gb = GameBoy(args.rom)
    rows = []
    for nav in make_navs(args.navs, args.ckpt, 4, topo=args.topo):
        ok = 0
        for st in args.starts:
            gb.load_file(f"states/{st}.state")
            nav.reset()
            if hasattr(nav, "forget"):
                nav.forget()
            goal = Places.load().goal(args.goal)  # fresh Goal (planners cache embeddings on it)
            res, t = "budget", args.budget
            maps = set()
            for i in range(args.budget):
                if global_pos(gb) == (goal_place.gx, goal_place.gy):
                    res, t = "arrived", i
                    break
                if gb.pyboy.memory[0xD057]:
                    res, t = "battle", i
                    break
                gb.pyboy.memory[0xD0DB] = 0xFF  # keep the repel active, as the Claude harness does
                gb.step("b" if gb.state().text_open else nav.act(gb, goal))
                if hasattr(nav, "observe"):
                    nav.observe(gb.frame(), gb.last_fade)
                maps.add(gb.state().map_id)
            ok += res == "arrived"
            rows.append(dict(nav=nav.name, start=st, result=res, steps=t, maps=sorted(maps)))
            print(f"{nav.name:28s} {st:22s} {res:8s} {t:5d} steps  maps {[hex(m) for m in sorted(maps)]}", flush=True)
        print(f"== {nav.name}: {ok}/{len(args.starts)} arrived at {args.goal}", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
