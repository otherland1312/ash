"""Milestone 3 evaluation: navigators on the same route legs.

Legs: waypoint i -> i+gap, northwards and southwards (start from the saved
state of one waypoint, goal = screenshot + position of the other).
Success: within --tol tiles (Manhattan) of the goal within the step budget.
Stuck: budget used up without reaching it.
Also a full chain run: Pallet Town -> Viridian City through all waypoints.

    uv run python scripts/eval_nav.py --navs bfs random jepa-latent jepa-probe
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gb_nav_jepa.emu import GameBoy
from gb_nav_jepa.planner import BfsNavigator, Goal, JepaPlanner, RandomNavigator, global_pos

REPEL = 0xD0DB


def run_leg(gb: GameBoy, nav, goal: Goal, budget: int, tol: int) -> dict:
    nav.reset()
    start = global_pos(gb)
    best = None
    path = [start]
    for t in range(budget + 1):
        p = global_pos(gb)
        if p is not None:
            d = abs(p[0] - goal.gx) + abs(p[1] - goal.gy)
            best = d if best is None else min(best, d)
            if d <= tol:
                return dict(success=True, steps=t, final_dist=d, best_dist=best, path=path)
        if t == budget:
            break
        gb.pyboy.memory[REPEL] = 0xFF
        if gb.state().text_open:  # dialogue would be Claude's job; close it
            gb.step("b")
            continue
        gb.step(nav.act(gb, goal))
        path.append(global_pos(gb))
    p = global_pos(gb)
    d = abs(p[0] - goal.gx) + abs(p[1] - goal.gy) if p else 999
    return dict(success=False, steps=budget, final_dist=d, best_dist=best, path=path)


def explore(gb: GameBoy, starts: list[str], steps: int, seed: int) -> list[list[np.ndarray]]:
    """Sticky random exploration (repel on); returns one frame list per start state."""
    rng = np.random.default_rng(seed + 991)
    moves = ["up", "down", "left", "right"]
    trajs = []
    for p in starts:
        gb.load(Path(p).read_bytes())
        gb.pyboy.tick(1, True, False)
        frames, last = [gb.frame()], rng.integers(4)
        for _ in range(steps):
            gb.pyboy.memory[REPEL] = 0xFF
            if gb.state().text_open:
                gb.step("b")
                continue
            if rng.random() > 0.8:
                last = rng.integers(4)
            gb.step(moves[last])
            frames.append(gb.frame())
        trajs.append(frames)
    return trajs


def make_navs(names: list[str], ckpt: str, horizon: int, topo: str | None = None):
    wm = None
    navs = []
    for n in names:
        if n.split("-k")[0] in ("topo", "topod", "topodr"):  # topo[d[r]]-k<hops>+<local jepa spec>
            from gb_nav_jepa.topo import TopoMemory, TopoPlanner

            head, local = n.split("+", 1)
            loc = make_navs([local], ckpt, horizon)[0]
            doors = head.startswith("topod")  # door-context memory (TopoMemory.build_doors)
            replay = head.startswith("topodr")  # + replay recorded buttons outdoors too
            mem = TopoMemory.load(topo or ckpt.replace("latest.pt", "topo_r1_doors.pt" if doors else "topo_r1.pt"))
            pos = head.endswith("p")  # topo-k5p: sub-goals as probe positions instead of latents
            k = int(head.split("-k")[1].rstrip("p"))
            navs.append(TopoPlanner(loc.wm, mem, loc, lookahead=k, pos_subgoals=pos,
                                    indoor_probe=ckpt.replace("latest.pt", "indoor_probe.pt") if doors else None,
                                    replay=replay))
            continue
        if n == "oracle":
            from gb_nav_jepa.planner import OracleNavigator

            navs.append(OracleNavigator())
        elif n == "bfs":
            navs.append(BfsNavigator())
        elif n == "random":
            navs.append(RandomNavigator())
        elif n.startswith("jepa"):
            if wm is None:
                from gb_nav_jepa.wm import load_world_model

                wm = load_world_model(ckpt)
            # jepa-<latent|probe>[-n<novelty>][-s<sigma>][-b]   e.g. jepa-latent-n2-b
            parts = n.split("-")
            nov = next((float(p[1:]) for p in parts[2:] if p.startswith("n")), 0.0)
            sig = next((float(p[1:]) for p in parts[2:] if p.startswith("s")), 1.5)
            nav = JepaPlanner(wm, horizon=horizon, cost=parts[1], novelty=nov, blocked="b" in parts[2:], sigma=sig)
            if sig != 1.5:
                nav.name += f"-s{sig:g}"
            navs.append(nav)
    return navs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--route", default="states/route_north.npz")
    ap.add_argument("--ckpt", default="runs/jepa_v1/latest.pt")
    ap.add_argument("--navs", nargs="+", default=["bfs", "random", "jepa-latent", "jepa-probe"])
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--topo", default=None, help="topological memory file (default: next to ckpt)")
    ap.add_argument("--gap", type=int, default=1)
    ap.add_argument("--budget_per_tile", type=float, default=4.0)
    ap.add_argument("--tol", type=int, default=1)
    ap.add_argument("--chain", action="store_true", help="also run the full Pallet -> Viridian chain")
    ap.add_argument("--testset", default=None, help="random positions file: evaluate random start/goal pairs")
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--explore", type=int, default=0,
                    help="online memory: random-explore this many steps from each --explore_starts state first")
    ap.add_argument("--explore_starts", nargs="*", default=[])
    ap.add_argument("--out", default="runs/eval_nav")
    args = ap.parse_args()

    r = np.load(args.route, allow_pickle=True)
    frames, pos, states = r["frames"], r["pos"], [np.asarray(s, dtype=np.uint8).tobytes() for s in r["states"]]
    geo = None
    n = len(pos)
    legs = []
    if args.testset:  # random pairs, grouped by distance instead of direction
        r = np.load(args.testset, allow_pickle=True)
        frames, pos, states = r["frames"], r["pos"], [np.asarray(s, dtype=np.uint8).tobytes() for s in r["states"]]
        geo_path = Path(args.testset.replace(".npz", "_geo.npy"))
        geo = np.load(geo_path) if geo_path.exists() else None
        rng = np.random.default_rng(args.seed)
        while len(legs) < args.pairs:
            a, b = rng.choice(len(pos), 2, replace=False)
            d = int(abs(pos[a] - pos[b]).sum())
            if d < 3:
                continue
            if geo is not None:
                if geo[a, b] < 0:  # not connected over outdoor tiles (e.g. only through a gate building)
                    continue
                d = int(geo[a, b])  # group by walking distance
            legs.append(("short" if d < 10 else "mid" if d < 25 else "long", int(a), int(b)))
        args.chain = False
    else:
        geo_path = Path(args.route.replace(".npz", "_geo.npy"))
        geo = np.load(geo_path) if geo_path.exists() else None
        for i in range(n - args.gap):
            legs.append(("north", i, i + args.gap))
            legs.append(("south", i + args.gap, i))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gb = GameBoy(args.rom)
    navs = make_navs(args.navs, args.ckpt, args.horizon, args.topo)
    if args.explore:
        trajs = explore(gb, args.explore_starts, args.explore, args.seed)
        for nav in navs:
            if hasattr(nav, "mem"):
                added = sum(nav.mem.extend(nav.wm.encode(t)) for t in trajs)
                nav.name += f"+explore{args.explore}x{len(trajs)}"
                print(f"{nav.name}: online memory +{added} nodes from {sum(map(len, trajs))} explored frames")
    results = {}
    for nav in navs:
        t0 = time.time()
        rows = []
        for direction, a, b in legs:
            dist = int(abs(pos[a] - pos[b]).sum())
            gdist = int(geo[a, b]) if geo is not None and geo[a, b] >= 0 else None
            if gdist is not None:  # budget from the true walking distance (detours around ledges/fences)
                budget = int(max(12, 2.5 * gdist + 10))
            else:
                budget = int(max(12, args.budget_per_tile * dist))
            gb.load(states[a])
            gb.pyboy.tick(1, True, False)
            goal = Goal(frame=frames[b], gx=int(pos[b][0]), gy=int(pos[b][1]))
            res = run_leg(gb, nav, goal, budget, args.tol)
            res.update(direction=direction, start=a, goal=b, dist=dist, geo=gdist, budget=budget)
            rows.append(res)
        chain = None
        if args.chain:
            gb.load(states[0])
            gb.pyboy.tick(1, True, False)
            total, reached = 0, 0
            for b in range(1, n):
                dist = int(abs(pos[b - 1] - pos[b]).sum())
                goal = Goal(frame=frames[b], gx=int(pos[b][0]), gy=int(pos[b][1]))
                res = run_leg(gb, nav, goal, int(max(12, args.budget_per_tile * dist)), args.tol)
                total += res["steps"]
                reached += res["success"]
            chain = dict(waypoints_reached=reached, of=n - 1, steps=total,
                         arrived=bool(res["success"]))
        results[nav.name] = dict(legs=rows, chain=chain, secs=round(time.time() - t0))
        summarize(nav.name, rows, chain, ("short", "mid", "long") if args.testset else ("north", "south"))
    gb.close()
    tag = (f"pairs{args.pairs}_s{args.seed}" if args.testset else f"gap{args.gap}_H{args.horizon}") + (
        "_geo" if geo is not None else "")
    (out / f"results_{tag}.json").write_text(json.dumps(results, indent=1, default=int))
    print(f"-> {out}/results_{tag}.json")


def summarize(name, rows, chain, groups=("north", "south")):
    def stats(rs):
        ok = [r for r in rs if r["success"]]
        sr = len(ok) / len(rs) if rs else float("nan")
        steps = np.mean([r["steps"] / max(r["dist"], 1) for r in ok]) if ok else float("nan")
        return sr, steps

    def spl(rs):  # success weighted by (shortest walking distance / steps taken)
        vals = [(r["success"] * (r.get("geo") or 0) / max(r["steps"], r.get("geo") or 1)) for r in rs]
        return float(np.mean(vals)) if rs and all(r.get("geo") is not None for r in rs) else float("nan")

    line = f"{name:22s}"
    for d in (*groups, None):
        rs = [r for r in rows if d is None or r["direction"] == d]
        sr, st = stats(rs)
        line += f" | {d or 'all':5s} n={len(rs):3d} {sr:5.0%} succ, SPL {spl(rs):.2f}"
    if chain:
        line += f" | chain {chain['waypoints_reached']}/{chain['of']} wp, {chain['steps']} steps"
    print(line, flush=True)


if __name__ == "__main__":
    main()
