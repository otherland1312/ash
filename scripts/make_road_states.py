"""Start states on the old man's road north of Viridian (story flags set, so the road is open).

The v4 recordings show the old man lying across this road (blocked); after the story flags he is gone.
Recording from these states teaches the world model the changed passage.
    uv run python scripts/make_road_states.py
"""
from gb_nav_jepa.emu import GameBoy
from gb_nav_jepa.planner import global_pos

gb = GameBoy("roms/red.gb")
gb.load_file("states/story_viridian_north.state")
saved = []
for k, moves in enumerate([[], ["up"] * 3, ["up"] * 3, ["up"] * 3, ["up"] * 3, ["up"] * 3]):
    for a in moves:
        gb.step(a)
    if k:
        gb.save_file(f"states/story_road_{k}.state")
        saved.append((k, global_pos(gb)))
print(saved)
gb.close()
