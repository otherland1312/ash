"""Start states deep in Route 22 (west of Viridian), an area the datasets barely cover.

    uv run python scripts/make_route22_states.py
"""

from gb_nav_jepa.emu import GameBoy
from gb_nav_jepa.planner import BfsNavigator, Goal, global_pos

TARGETS = {"r22_mid": (-30, -24), "r22_west": (-42, -22), "r22_far": (-46, -26)}


def main():
    gb = GameBoy("roms/red.gb")
    for name, (gx, gy) in TARGETS.items():
        gb.load_file("states/free_viridian_west.state" if name == "r22_mid" else "states/free_r22_mid.state")
        nav, goal = BfsNavigator(), Goal(frame=None, gx=gx, gy=gy)
        for t in range(400):
            gb.pyboy.memory[0xD0DB] = 0xFF
            if gb.state().text_open:
                gb.step("b")
                continue
            p = global_pos(gb)
            if p and abs(p[0] - gx) + abs(p[1] - gy) <= 1:
                break
            gb.step(nav.act(gb, goal))
        gb.save_file(f"states/free_{name}.state")
        print(f"{name}: target ({gx},{gy}) -> {global_pos(gb)} map {gb.state().map_id:#04x} after {t} steps")
    gb.close()


if __name__ == "__main__":
    main()
