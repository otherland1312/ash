"""Record (frame, action, next frame, RAM state) episodes for world-model training.

Each episode starts from a saved state, then runs a "sticky" random policy:
repeat the last move with probability --sticky, else pick a new action
(mostly directions, rarely A/B so signs and dialogue also appear in the data).
If a text box opens, B is pressed until it closes and those steps are kept,
flagged by `text_open`, so the model can learn to detect them.

One compressed .npz per episode in --out:
  frames   uint8 (T+1, 144, 160)   frames[t] is the screen before action t
  actions  uint8 (T,)              index into ACTIONS
  ram      int32 (T+1, F)          RamState fields, order in meta.json
  walkable uint8 (T+1, 9, 10)      walkable grid around the player
  ticks    int16 (T,)              emulator frames each action took
  fade     bool  (T,)              a black / fading screen was shown during that step (a door)

    uv run python scripts/record.py --rom roms/red.gb --episodes 200 --len 128
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from tqdm import trange

from gb_nav_jepa.emu import ACTIONS, MOVE_ACTIONS, GameBoy, rom_info
from gb_nav_jepa.nav import REPEL_STEPS
from gb_nav_jepa.ram import STATE_FIELDS


def pick_action(rng: random.Random, last: str | None, sticky: float, p_button: float) -> str:
    if last in MOVE_ACTIONS and rng.random() < sticky:
        return last
    if rng.random() < p_button:
        return rng.choice(("a", "b"))
    return rng.choice(MOVE_ACTIONS)


def snapshot(gb: GameBoy):
    s = gb.state().as_dict()
    return gb.frame(), [s[k] for k in STATE_FIELDS], gb.walkable()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--states", nargs="+", default=sorted(str(p) for p in Path("states").glob("free_*.state")))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--len", type=int, default=128)
    ap.add_argument("--sticky", type=float, default=0.7)
    ap.add_argument("--p_button", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repel", action="store_true", help="keep a repel active (no wild battles)")
    ap.add_argument("--out", default="data/random_v1")
    ap.add_argument("--ep_offset", type=int, default=0, help="first episode number (to extend a dataset)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    title, sha = rom_info(args.rom)
    starts = [Path(p).read_bytes() for p in args.states]
    rng = random.Random(args.seed)
    gb = GameBoy(args.rom)

    meta = dict(rom_title=title, rom_sha1=sha, actions=list(ACTIONS), ram_fields=STATE_FIELDS,
                start_states=args.states, **{k: v for k, v in vars(args).items() if k not in ("rom", "states")})
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    t0 = time.time()
    total_steps = 0
    maps_seen: dict[int, int] = {}
    for ep in trange(args.episodes, desc="episodes"):
        gb.load(starts[ep % len(starts)])
        gb.pyboy.tick(1, True, False)
        frames, rams, walks, acts, ticks, fades = [], [], [], [], [], []
        f, r, w = snapshot(gb)
        frames.append(f), rams.append(r), walks.append(w)
        last = None
        for _ in range(args.len):
            if args.repel:
                gb.pyboy.memory[REPEL_STEPS] = 0xFF
            if gb.state().text_open:
                a = "b"
            else:
                a = pick_action(rng, last, args.sticky, args.p_button)
            ticks.append(gb.step(a))
            fades.append(gb.last_fade)
            acts.append(ACTIONS.index(a))
            last = a
            f, r, w = snapshot(gb)
            frames.append(f), rams.append(r), walks.append(w)
            maps_seen[r[0]] = maps_seen.get(r[0], 0) + 1
        np.savez_compressed(
            out / f"ep_{ep + args.ep_offset:05d}.npz",
            frames=np.stack(frames),
            actions=np.array(acts, np.uint8),
            ram=np.array(rams, np.int32),
            walkable=np.stack(walks).astype(np.uint8),
            ticks=np.array(ticks, np.int16),
            fade=np.array(fades, bool),
        )
        total_steps += len(acts)
    gb.close()
    dt = time.time() - t0
    print(f"{total_steps} steps in {dt:.0f}s ({total_steps / dt:.0f} steps/s) -> {out}")
    print("steps per map id:", dict(sorted(maps_seen.items())))


if __name__ == "__main__":
    main()
