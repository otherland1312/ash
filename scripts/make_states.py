"""Build start states for navigation data by walking, not warping.

Fresh game + event flag `followed_oak_into_lab` (Oak no longer stops you at the
grass) + one Pokémon (level 8, so the repel blocks all Route 1 encounters).
Then the BFS baseline walks north and a state is saved at each waypoint:

  free_pallet_town      in front of Red's house (warp #0 of Pallet Town)
  free_route_1_south    first tile of Route 1
  free_route_1_mid      halfway up Route 1
  free_viridian_south   first tile of Viridian City

Warping straight to Route 1 / Viridian is unreliable (maps without a usable
warp #0 leave stale coordinates), so we only warp to Pallet Town.

    uv run python scripts/make_states.py --rom roms/red.gb
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from gb_nav_jepa.emu import GameBoy
from gb_nav_jepa.nav import walk

PALLET, ROUTE1, VIRIDIAN = 0x00, 0x0C, 0x01


def north(map_id: int, x: int, y: int) -> float:
    return float(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--out", default="states")
    args = ap.parse_args()
    out, shots = Path(args.out), Path("runs/states")
    shots.mkdir(parents=True, exist_ok=True)

    gb = GameBoy(args.rom)
    gb.start_new_game()
    gb.wrapper.set_event_flag("followed_oak_into_lab")
    gb.wrapper.add_pokemon("SQUIRTLE", level=8)
    gb.warp("pallet_town")

    def save(name: str):
        s = gb.state()
        print(f"  {name:22s} map={s.map_id:#04x} pos=({s.x},{s.y}) size={s.map_w}x{s.map_h}")
        gb.save_file(out / f"{name}.state")
        Image.fromarray(gb.frame_rgb()).save(shots / f"{name}.png")

    save("free_pallet_town")
    legs = [
        ("free_route_1_south", lambda g: g.state().map_id == ROUTE1),
        ("free_route_1_mid", lambda g: g.state().map_id == ROUTE1 and g.state().y <= 18),
        ("free_viridian_south", lambda g: g.state().map_id == VIRIDIAN),
    ]
    total = 0
    for name, done in legs:
        ok, steps = walk(gb, north, done, max_steps=400)
        total += steps
        print(f"walk -> {name}: {'ok' if ok else 'FAILED'} in {steps} steps")
        if not ok:
            Image.fromarray(gb.frame_rgb()).save(shots / "stuck.png")
            sys.exit(f"stuck at {gb.state()} (screenshot runs/states/stuck.png)")
        save(name)
    gb.close()
    print(f"PASS: Pallet Town -> Viridian City on foot in {total} steps")


if __name__ == "__main__":
    main()
