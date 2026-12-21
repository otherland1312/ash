"""Start states for the next area: Route 2 -> Viridian Forest -> Pewter City (option A).

Story flags as after delivering Oak's parcel (Pokedex received, so the old man in
northern Viridian no longer blocks the road) and the three forest trainers marked
as beaten (random recordings would otherwise get stuck in trainer battles). Walks
north with the greedy screen-BFS walker and logs every map change (for the global
offsets in data.MAP_OFFSETS) and saves states along the way.

    uv run python scripts/make_forest_states.py
"""

from __future__ import annotations

from pathlib import Path

from gb_nav_jepa.emu import GameBoy
from gb_nav_jepa.nav import explore, walk

FLAGS = ["got_oaks_parcel", "oak_got_parcel", "got_pokedex", "got_pokeballs_from_oak", "battled_rival_in_oaks_lab",
         "beat_viridian_forest_trainer_0", "beat_viridian_forest_trainer_1", "beat_viridian_forest_trainer_2"]
ROUTE2, FOREST_S_GATE, FOREST, FOREST_N_GATE, PEWTER = 0x0D, 0x32, 0x33, 0x2F, 0x02


def main():
    gb = GameBoy("roms/red.gb")
    gb.load_file("states/free_viridian_north.state")
    for f in FLAGS:
        gb.wrapper.set_event_flag(f)
    gb.pyboy.tick(1, True, False)
    gb.save_file("states/story_viridian_north.state")  # same spot, flags set
    log = []
    last = gb.state().pos

    def track(g):
        nonlocal last
        p = g.state().pos
        if p[0] != last[0]:
            log.append((last, p))
            print(f"  map change {last} -> {p}")
        last = p
        return False

    saved = set()

    def stage(name, score, done, steps=600, save_every=None):
        n0 = len(saved)
        t = 0

        def d(g):
            nonlocal t
            track(g)
            t += 1
            if save_every and g.state().map_id == FOREST and t % save_every == 0:
                k = f"free_forest_{len(saved) - n0}"
                g.save_file(f"states/{k}.state")
                saved.add(k)
            return done(g)

        ok, n = (explore if steps > 600 else walk)(gb, score, d, max_steps=steps)
        s = gb.state()
        print(f"{name}: reached {ok} after {n} steps at {s.pos}")
        return ok

    north = lambda m, x, y: float(y)  # noqa: E731 (local y: smaller = further north)
    assert stage("to route 2", north, lambda g: g.state().map_id == ROUTE2)
    gb.save_file("states/free_route_2_south.state")
    assert stage("to forest gate", north, lambda g: g.state().map_id == FOREST_S_GATE)
    assert stage("through gate", north, lambda g: g.state().map_id == FOREST)
    gb.save_file("states/free_forest_south.state")
    exit_nw = lambda m, x, y: float(abs(x - 2) + y)  # noqa: E731 (forest exit: top-left corner)
    if not stage("through forest", exit_nw, lambda g: g.state().map_id == FOREST_N_GATE, steps=3000):
        for _ in range(4):  # the exit is a door at the top edge: walk into it
            gb.step("up")
            gb.pyboy.tick(30, True, False)
    assert gb.state().map_id == FOREST_N_GATE, gb.state().pos
    assert stage("through north gate", north, lambda g: g.state().map_id == ROUTE2)
    gb.save_file("states/free_route_2_north.state")
    ok = stage("to pewter", north, lambda g: g.state().map_id == PEWTER)
    if ok:
        gb.save_file("states/free_pewter_south.state")
    # coverage pass: explore the whole forest from its entrance, save a state every 20 new tiles
    for f in Path("states").glob("free_forest_[0-9]*.state"):
        f.unlink()
    gb.load_file("states/free_forest_south.state")
    seen, k = set(), 0

    def cover(g):
        nonlocal k
        s = g.state()
        if s.map_id == FOREST and s.pos not in seen and not g.pyboy.memory[0xD730] & 0x20:
            seen.add(s.pos)
            if len(seen) % 20 == 0:
                g.save_file(f"states/free_forest_{k}.state")
                k += 1
        return False

    explore(gb, None, cover, max_steps=4000)
    print(f"coverage: {len(seen)} forest tiles visited, {k} start states")
    print("forest states:", sorted(saved))
    print("map changes:", log)
    gb.close()


if __name__ == "__main__":
    main()
