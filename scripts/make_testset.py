"""Random test positions for navigation evaluation (start/goal pairs).

From a random route waypoint, do a sticky random walk of 5-40 steps (repel on)
and save the state, screenshot and global position. Indoor positions are skipped.

    uv run python scripts/make_testset.py --n 80
"""

from __future__ import annotations

import argparse
import random

import numpy as np

from gb_nav_jepa.emu import MOVE_ACTIONS, GameBoy
from gb_nav_jepa.planner import global_pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--route", default="states/route_north.npz")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="states/testset.npz")
    ap.add_argument("--starts", nargs="*", default=None, help="start state files instead of route waypoints")
    ap.add_argument("--min_x", type=int, default=None, help="keep only positions with global x <= this")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    r = np.load(args.route, allow_pickle=True)
    route = [np.asarray(s, dtype=np.uint8).tobytes() for s in r["states"]]
    if args.starts:
        route = [open(p, "rb").read() for p in args.starts]
    gb = GameBoy(args.rom)
    states, frames, pos = [], [], []
    while len(pos) < args.n:
        gb.load(rng.choice(route))
        last = rng.choice(MOVE_ACTIONS)
        for _ in range(rng.randint(5, 40)):
            gb.pyboy.memory[0xD0DB] = 0xFF
            if gb.state().text_open:
                gb.step("b")
                continue
            if rng.random() > 0.7:
                last = rng.choice(MOVE_ACTIONS)
            gb.step(last)
        for _ in range(3):  # close any dialogue, settle
            if gb.state().text_open:
                gb.step("b")
        p = global_pos(gb)
        if p is None or gb.state().text_open:
            continue
        if args.min_x is not None and p[0] > args.min_x:
            continue
        gb.pyboy.tick(1, True, False)
        states.append(np.frombuffer(gb.save(), np.uint8)), frames.append(gb.frame()), pos.append(p)
    gb.close()
    np.savez_compressed(args.out, frames=np.stack(frames), pos=np.array(pos, np.int32),
                        states=np.stack(states))
    print(f"{len(pos)} test positions -> {args.out}; y range {min(p[1] for p in pos)}..{max(p[1] for p in pos)}")


if __name__ == "__main__":
    main()
