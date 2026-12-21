"""Debug trace of one test-set pair: true position, believed node, dist, and whether the eye rule fired.

    GBNAV_LAT_CAP=1.0 uv run python scripts/dev/trace_pair.py states/testset_r22.npz 16 57
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nav import make_navs  # noqa: E402

from gb_nav_jepa import topo  # noqa: E402
from gb_nav_jepa.emu import GameBoy  # noqa: E402
from gb_nav_jepa.planner import Goal, global_pos  # noqa: E402

ts, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 60
r = np.load(ts, allow_pickle=True)
frames, pos, states = r["frames"], r["pos"], [np.asarray(s, dtype=np.uint8).tobytes() for s in r["states"]]
nav = make_navs(["topodr-k5+jepa-latent-n2-b"], "runs/jepa_v8/latest.pt", 4, topo="runs/jepa_v8/topo_r1_doors_pix0.5.pt")[0]
gb = GameBoy("roms/red.gb")
gb.load(states[a]); gb.pyboy.tick(1, True, False)
goal = Goal(frame=frames[b], gx=int(pos[b][0]), gy=int(pos[b][1]))
nav.reset(); nav.forget()
print("goal", goal.gx, goal.gy)
for t in range(steps):
    if global_pos(gb) == (goal.gx, goal.gy):
        print(t, "arrived"); break
    gb.pyboy.memory[0xD0DB] = 0xFF
    a_ = "b" if gb.state().text_open else nav.act(gb, goal)
    h = topo.thumb(gb.frame()[None])[0]
    gs = topo.goal_shift(h, topo.thumb(goal.frame[None])[0])
    here = nav._last_here
    print(t, global_pos(gb), "here", here, "dist", None if here is None or nav._dist is None else nav._dist[here],
          "eye", tuple(round(x, 2) if isinstance(x, float) else x for x in gs), "blocked", sorted(nav._blocked_here), "->", a_)
    gb.step(a_); nav.observe(gb.frame(), gb.last_fade)
