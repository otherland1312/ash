"""Play or watch in a window; on close, save a state you can record from.

Keys (PyBoy defaults): arrows, A = a, B = s, START = Enter, SELECT = Backspace.

    uv run python scripts/play.py --rom roms/red.gb --load states/pallet_town.state \
        --save states/my_start.state
"""

from __future__ import annotations

import argparse

from gb_nav_jepa.emu import GameBoy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--load", default=None, help="state to start from")
    ap.add_argument("--save", default=None, help="state to write when the window closes")
    ap.add_argument("--new", action="store_true", help="skip the intro to a fresh game")
    args = ap.parse_args()

    gb = GameBoy(args.rom, window="SDL2", speed=1, sound=True)
    if args.new:
        gb.start_new_game()
    elif args.load:
        gb.load_file(args.load)
    while gb.pyboy.tick():
        pass
    if args.save:
        gb.save_file(args.save)
        print("state:", gb.state(), "->", args.save)
    gb.close()


if __name__ == "__main__":
    main()
