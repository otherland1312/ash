"""Milestone 1 check: are the RAM addresses for position, map and UI right?

Runs headless from a fresh game and asserts things the game must do:
  1. after the intro we are in Red's room (map 0x26), not in battle, no party
  2. every direction press moves exactly 0 or 1 tile along the expected axis
  3. "moved or blocked" matches the walkability grid in front of the player
  4. the facing byte follows the pressed direction
  5. START opens a menu (text flag = 1), B closes it (text flag = 0)
  6. warping to Pallet Town sets map 0x00 and its size (10 x 9 blocks)
Saves states/start_redroom.state and states/pallet_town.state for the recorder.

    uv run python scripts/verify_ram.py --rom roms/red.gb
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image

from gb_nav_jepa.emu import DELTA, MOVE_ACTIONS, GameBoy, rom_info
from gb_nav_jepa.ram import FACING_NAMES

FACING_OF = {"down": 0, "up": 4, "left": 8, "right": 12}
PLAYER = (4, 4)  # player's cell in the 9x10 walkable grid


class Check:
    def __init__(self):
        self.failed = 0
        self.passed = 0

    def __call__(self, ok: bool, msg: str):
        print(("  PASS " if ok else "  FAIL ") + msg)
        if ok:
            self.passed += 1
        else:
            self.failed += 1


def walk_test(gb: GameBoy, check: Check, n: int, rng: random.Random, label: str):
    moved = blocked = mismatched = facing_bad = axis_bad = 0
    for _ in range(n):
        a = rng.choice(MOVE_ACTIONS)
        before = gb.state()
        grid = gb.walkable()
        dx, dy = DELTA[a]
        r, c = PLAYER[0] + dy, PLAYER[1] + dx
        predicted_free = bool(grid[r, c])
        gb.step(a)
        after = gb.state()
        if after.map_id != before.map_id or after.text_open or after.in_battle:
            # door / warp / sign / encounter: not a plain step, skip it
            if after.text_open:
                gb.step("b"), gb.step("b")
            continue
        ddx, ddy = after.x - before.x, after.y - before.y
        if (ddx, ddy) == (dx, dy):
            moved += 1
            actual_free = True
        elif (ddx, ddy) == (0, 0):
            blocked += 1
            actual_free = False
        else:
            axis_bad += 1
            print(f"    odd move {a}: ({before.x},{before.y}) -> ({after.x},{after.y})")
            continue
        if after.facing != FACING_OF[a]:
            facing_bad += 1
        if predicted_free != actual_free:
            # NPCs block walkable tiles, so a few "free but blocked" are expected
            mismatched += 1
    total = moved + blocked
    print(f"  [{label}] {total} plain steps: {moved} moved, {blocked} blocked, "
          f"{mismatched} grid mismatches, {facing_bad} facing errors, {axis_bad} odd moves")
    check(total > 0 and axis_bad == 0, f"[{label}] moves are exactly one tile on the pressed axis")
    check(moved > 0, f"[{label}] the player actually moved")
    check(facing_bad == 0, f"[{label}] facing byte follows the pressed direction")
    check(total > 0 and mismatched / total <= 0.1,
          f"[{label}] walkability grid predicts moved/blocked ({mismatched}/{total} mismatches, NPCs allowed)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="states")
    args = ap.parse_args()

    if not Path(args.rom).exists():
        sys.exit(f"ROM not found: {args.rom} (see roms/README.md)")
    title, sha = rom_info(args.rom)
    print(f"ROM title={title!r} sha1={sha}")

    check = Check()
    rng = random.Random(args.seed)
    gb = GameBoy(args.rom)
    out = Path(args.out)
    shots = Path("runs/verify")
    shots.mkdir(parents=True, exist_ok=True)

    print("1. new game")
    gb.start_new_game()
    s = gb.state()
    print(f"  state: {s}")
    check(s.map_id == 0x26, f"map is reds_house_2f (0x26), got {s.map_id:#04x}")
    check(s.in_battle == 0 and s.party_count == 0, "not in battle, empty party")
    check(s.map_w > 0 and s.map_h > 0, f"map size readable ({s.map_w} x {s.map_h} blocks)")
    gb.save_file(out / "start_redroom.state")
    Image.fromarray(gb.frame_rgb()).save(shots / "redroom.png")

    print("2-4. random walk in Red's room")
    walk_test(gb, check, args.steps // 3, rng, "red room")

    print("5. menu flag")
    gb.step("start")
    gb.pyboy.tick(20, True, False)
    opened = gb.state().text_open
    Image.fromarray(gb.frame_rgb()).save(shots / "menu.png")
    gb.step("b")
    gb.pyboy.tick(20, True, False)
    closed = gb.state().text_open
    check(opened == 1, f"START menu sets text flag (got {opened})")
    check(closed == 0, f"B closes menu, text flag cleared (got {closed})")

    print("6. warp to Pallet Town")
    gb.warp("pallet_town")
    s = gb.state()
    print(f"  state: {s}  facing={FACING_NAMES.get(s.facing, s.facing)}")
    check(s.map_id == 0x00, f"map is pallet_town (0x00), got {s.map_id:#04x}")
    check((s.map_w, s.map_h) == (10, 9), f"Pallet Town is 10 x 9 blocks, got {s.map_w} x {s.map_h}")
    gb.save_file(out / "pallet_town.state")
    Image.fromarray(gb.frame_rgb()).save(shots / "pallet.png")

    print("2-4 again. random walk outdoors")
    walk_test(gb, check, args.steps, rng, "pallet town")

    gb.close()
    print(f"\n{check.passed} passed, {check.failed} failed. Screens in {shots}/, states in {out}/")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
