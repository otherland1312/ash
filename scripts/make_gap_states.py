"""Start states in and around the 1-tile gap on Route 22 (x = -17), for targeted recordings.

The random-walk data passed through the gap only 12 times (see README, Route 22), so the
model barely learned it is passable. Episodes started here fill that hole.

    uv run python scripts/make_gap_states.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_nav import run_leg  # noqa: E402

from gb_nav_jepa.emu import GameBoy  # noqa: E402
from gb_nav_jepa.planner import BfsNavigator, Goal, global_pos  # noqa: E402

TARGETS = {"gap_below": (-17, -14), "gap_inside": (-17, -17), "gap_north": (-19, -21), "gap_northwest": (-25, -24)}

gb = GameBoy("roms/red.gb")
for name, tile in TARGETS.items():
    gb.load(Path("states/free_r22_west.state").read_bytes())
    gb.pyboy.tick(1, True, False)
    r = run_leg(gb, BfsNavigator(), Goal(None, *tile), 400, 0)
    print(f"{name:14s} target {tile} reached {r['success']} at {global_pos(gb)} in {r['steps']} steps")
    if r["success"]:
        gb.save_file(f"states/{name}.state")
gb.close()
