"""Record waypoints along the Pallet Town -> Viridian City route for evaluation.

The BFS baseline walks north from states/free_pallet_town.state; every
--every steps a waypoint is saved: emulator state, screenshot, global position.
Evaluation legs go waypoint i -> i+gap (north) and i+gap -> i (south).

    uv run python scripts/make_route.py --rom roms/red.gb
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gb_nav_jepa.emu import GameBoy
from gb_nav_jepa.planner import BfsNavigator, Goal, global_pos

VIRIDIAN = 0x01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--start", default="states/free_pallet_town.state")
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--extra", type=int, default=12, help="steps to continue into Viridian")
    ap.add_argument("--out", default="states/route_north.npz")
    args = ap.parse_args()

    gb = GameBoy(args.rom)
    gb.load_file(args.start)
    gb.pyboy.tick(1, True, False)
    states, frames, pos = [gb.save()], [gb.frame()], [global_pos(gb)]
    steps_in_viridian = 0

    nav = BfsNavigator()
    target = Goal(frame=None, gx=11, gy=-14)  # a few tiles into Viridian City
    for _ in range(400):
        gb.pyboy.memory[0xD0DB] = 0xFF  # repel
        if gb.state().text_open:
            gb.step("b")
            continue
        gb.step(nav.act(gb, target))
        p = global_pos(gb)
        if p is None:
            continue
        if gb.state().map_id == VIRIDIAN:
            steps_in_viridian += 1
        if abs(p[0] - pos[-1][0]) + abs(p[1] - pos[-1][1]) >= args.every:
            states.append(gb.save()), frames.append(gb.frame()), pos.append(p)
        if steps_in_viridian >= args.extra:
            break
    gb.close()
    np.savez_compressed(args.out, frames=np.stack(frames), pos=np.array(pos, np.int32),
                        states=np.array([np.frombuffer(s, np.uint8) for s in states], dtype=object))
    print(f"{len(pos)} waypoints -> {args.out}")
    print("positions:", pos)


if __name__ == "__main__":
    main()
