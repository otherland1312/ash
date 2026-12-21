"""Start states along the narrow Route 2 corridor (Viridian side -> forest gate) and inside the south
forest gate, for targeted recording (setup only: walks with the privileged OracleNavigator).

Random walks rarely follow the 1-tile corridor at x = 7 and the bends to the gate door, so the
learned legs got lost there (same pattern as the Route 22 gap, see README).
    uv run python scripts/make_route2_states.py
"""
from gb_nav_jepa.agent import Places
from gb_nav_jepa.emu import GameBoy
from gb_nav_jepa.planner import OracleNavigator, global_pos

gb = GameBoy("roms/red.gb")
o = OracleNavigator()
g = Places.load().goal("viridian_forest_gate_door")
gb.load_file("states/free_route_2_south.state")
saved, t = [], 0
for i in range(80):
    if i in (8, 14, 20, 26, 32):
        gb.save_file(f"states/free_route_2_corridor_{len(saved)}.state")
        saved.append(global_pos(gb))
    if global_pos(gb) == (g.gx, g.gy):
        break
    gb.step(o.act(gb, g))
gb.save_file("states/free_route_2_gate_door.state")
saved.append(global_pos(gb))
gb.step("up")  # into the south gate building
s = gb.state()
gb.save_file("states/free_forest_gate_south_in.state")
saved.append((hex(s.map_id), s.x, s.y))
for _ in range(3):
    gb.step("up")
s = gb.state()
gb.save_file("states/free_forest_gate_south_mid.state")
saved.append((hex(s.map_id), s.x, s.y))
print(saved)
gb.close()
