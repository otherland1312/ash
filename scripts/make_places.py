"""Named places for the Claude harness: name -> goal screenshot (+ position, state).

Claude picks a place by name with the go_to tool; the navigator gets the
screenshot as its goal. Built once with the privileged BFS walker (setup only).
Door places are the tile in front of the door; pressing "up" there enters.

    uv run python scripts/make_places.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_nav import run_leg  # noqa: E402

from gb_nav_jepa.emu import GameBoy  # noqa: E402
from gb_nav_jepa.planner import BfsNavigator, Goal, global_pos  # noqa: E402

# name, description for Claude, start state, target global tile (None = the state's own position)
PLACES = [
    ("pallet_town", "Pallet Town, outside the player's house", "free_pallet_town", None),
    ("route_1_south", "Route 1, southern part, just north of Pallet Town", "free_route_1_south", None),
    ("route_1_middle", "Route 1, middle part", "free_route_1_mid", None),
    ("viridian_city_south", "Viridian City, southern entrance from Route 1", "free_viridian_south", None),
    ("viridian_pokecenter_door", "In front of the Viridian City Pokemon Center door (press up to enter)",
     "free_viridian_south", (13, -10)),
    ("viridian_mart_door", "In front of the Viridian City Poke Mart door (press up to enter)",
     "free_viridian_south", (19, -16)),
    ("viridian_city_west", "Viridian City, western exit towards Route 22", "free_viridian_west", None),
    ("route_22_west", "Route 22, western part of the narrow lower corridor", "free_r22_west", None),
    ("route_22_north", "Route 22, upper part: the wide sandy path at the foot of the big cliff",
     "free_r22_mid", None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--out", default="states/places.npz")
    args = ap.parse_args()
    gb = GameBoy(args.rom)
    names, descs, frames, pos, states = [], [], [], [], []
    for name, desc, start, tile in PLACES:
        gb.load(Path(f"states/{start}.state").read_bytes())
        gb.pyboy.tick(1, True, False)
        if tile is not None:
            r = run_leg(gb, BfsNavigator(), Goal(None, *tile), 300, 0)
            assert r["success"], f"{name}: BFS did not reach {tile}"
        p = global_pos(gb)
        assert p is not None and not gb.state().text_open, name
        gb.pyboy.tick(1, True, False)
        names.append(name), descs.append(desc), frames.append(gb.frame()), pos.append(p)
        states.append(np.frombuffer(gb.save(), np.uint8))
        print(f"{name:26s} {p}")
    gb.close()
    np.savez_compressed(args.out, names=np.array(names), descs=np.array(descs), frames=np.stack(frames),
                        pos=np.array(pos, np.int32), states=np.stack(states))
    print(f"{len(names)} places -> {args.out}")


if __name__ == "__main__":
    main()
