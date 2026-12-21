"""Extra start states in parts of Viridian City the first dataset barely covers.

The BFS baseline walks from free_viridian_south.state to each target (global
tile coordinates) and saves a state where it ends up. Targets are chosen away
from the evaluation test positions.

    uv run python scripts/make_explore_states.py
"""

from __future__ import annotations

from gb_nav_jepa.emu import GameBoy
from gb_nav_jepa.planner import BfsNavigator, Goal, global_pos

TARGETS = {"viridian_north": (8, -22), "viridian_northeast": (22, -18),
           "viridian_west": (-4, -14), "viridian_east": (24, -6)}


def main():
    gb = GameBoy("roms/red.gb")
    for name, (gx, gy) in TARGETS.items():
        gb.load_file("states/free_viridian_south.state")
        nav = BfsNavigator()
        goal = Goal(frame=None, gx=gx, gy=gy)
        best = None
        for t in range(300):
            gb.pyboy.memory[0xD0DB] = 0xFF
            if gb.state().text_open:
                gb.step("b")
                continue
            p = global_pos(gb)
            if p is not None:
                d = abs(p[0] - gx) + abs(p[1] - gy)
                best = d if best is None else min(best, d)
                if d <= 1:
                    break
            gb.step(nav.act(gb, goal))
        p = global_pos(gb)
        gb.save_file(f"states/free_{name}.state")
        print(f"{name:20s} target ({gx},{gy}) reached {p} after {t} steps (best dist {best})")
    gb.close()


if __name__ == "__main__":
    main()
