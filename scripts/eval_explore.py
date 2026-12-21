"""Play-and-learn on unrecorded ground: explore, grow the memory from the frames seen, navigate.

North Pewter City (y < 8) is in no recording. Goals there are screenshots taken at fixed tiles
(BFS walker, setup only). For each exploration budget N:
  1. a sticky random walk of N steps from the Pewter south entrance (the policy the recordings
     used), repel on;
  2. its outdoor frames are added to the memory (`TopoMemory.extend_frames`, pixels only);
  3. go_to each goal from the south entrance (arrival = exact tile, privileged check only).
N = 0 is the baseline: the goals are not in memory, the local JEPA planner is on its own.

    uv run python scripts/eval_explore.py --steps 0 1000 3000
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_nav import make_navs, run_leg  # noqa: E402

from gb_nav_jepa.emu import MOVE_ACTIONS, GameBoy  # noqa: E402
from gb_nav_jepa.planner import BfsNavigator, Goal, global_pos, MAP_OFFSETS  # noqa: E402

START = "free_pewter_south"
TARGETS = [(8, 6), (28, 6), (32, 6), (6, 10)]  # Pewter local tiles, none recorded


def goal_frames(gb: GameBoy) -> list[Goal]:
    ox, oy = MAP_OFFSETS[2]
    goals = []
    for lx, ly in TARGETS:
        gb.load_file(f"states/{START}.state")
        r = run_leg(gb, BfsNavigator(), Goal(None, lx + ox, ly + oy), 300, 0)
        assert r["success"], (lx, ly)
        gb.pyboy.tick(120, True, False)
        goals.append(Goal(gb.frame(), lx + ox, ly + oy))
    return goals


def explore(gb: GameBoy, steps: int, seed: int):
    """Sticky random walk; returns frames [T+1], actions [T], fades [T]."""
    rng = np.random.default_rng(seed)
    gb.load_file(f"states/{START}.state")
    frames, acts, fades = [gb.frame()], [], []
    a, left = 0, 0
    for _ in range(steps):
        gb.pyboy.memory[0xD0DB] = 0xFF
        if gb.state().text_open:
            gb.step("b")
            frames[-1] = gb.frame()
            continue
        if left == 0:
            a, left = int(rng.integers(4)), int(rng.integers(1, 9))
        gb.step(MOVE_ACTIONS[a])
        left -= 1
        acts.append(a), fades.append(gb.last_fade), frames.append(gb.frame())
    return np.stack(frames), np.array(acts), np.array(fades)


class NoveltyExplorer:
    """Pixel-only curiosity: imagine all 4^H button sequences with the world model and take the
    first button of the one whose predicted screens are least like the screens seen so far.
    A button that left the screen on the same tile (thumbnail) is not repeated there."""

    def __init__(self, wm, horizon: int = 4, sigma: float = 1.5, eps: float = 0.5, known=None):
        import itertools

        import torch

        self.wm, self.sigma, self.eps, self.torch = wm, sigma, eps, torch
        self.seqs = torch.tensor(list(itertools.product(range(4), repeat=horizon)), device=wm.device)
        self.mem, self.prev, self.blocked = [], None, set()  # blocked: (frame hash, button) doors
        self.tile, self.blocked_here = None, set()  # buttons that did not move us on this tile
        self.known = known  # [K, D] latents already in memory: screens like these are not new

    def act(self, frame) -> int:
        from gb_nav_jepa.topo import SAME_TILE, thumb

        torch = self.torch
        z0 = self.wm.encode(frame)[0].float()
        h = thumb(frame[None])[0]
        if self.tile is None or (h - self.tile).norm() >= SAME_TILE:
            self.tile, self.blocked_here = h, set()  # on a new tile
        elif self.prev is not None:
            self.blocked_here.add(self.prev[1])
        if not self.mem or min((z0 - m).norm() for m in self.mem[-50:]) >= self.eps:
            self.mem.append(z0)
        zs = self.wm.rollout(z0, self.seqs).float()  # [B, H, D]
        m = torch.stack(self.mem)
        if self.known is not None:
            m = torch.cat([m, self.known])
        dens = torch.exp(-torch.cdist(zs.flatten(0, 1), m).pow(2) / (2 * self.sigma**2)).sum(1)
        cost = dens.view(len(self.seqs), -1).mean(1)
        cost = cost + 1e-3 * torch.rand_like(cost)
        hf = hash(frame.tobytes())
        for a in range(4):
            if (hf, a) in self.blocked or a in self.blocked_here:
                cost[self.seqs[:, 0] == a] = float("inf")
        if torch.isinf(cost).all():
            self.blocked_here = set()
            cost = dens.view(len(self.seqs), -1).mean(1)
        a = int(self.seqs[cost.argmin(), 0])
        self.prev = (h, a)
        return a


def explore_novelty(gb: GameBoy, wm, steps: int, probe=None, known=None):
    """Outdoor exploration. The world model cannot predict what is behind a door, so screens
    through a door always look novel (noisy TV): a door that was entered is treated as a wall
    from the screen before it, and indoors the opposite button walks back out."""
    import torch

    from gb_nav_jepa.topo import OPPOSITE

    gb.load_file(f"states/{START}.state")
    ex = NoveltyExplorer(wm, known=known)
    frames, acts, fades = [gb.frame()], [], []
    back = None
    for _ in range(steps):
        gb.pyboy.memory[0xD0DB] = 0xFF
        if gb.state().text_open:
            gb.step("b")
            frames[-1] = gb.frame()
            continue
        f = frames[-1]
        indoor = False
        if probe is not None:
            with torch.no_grad():
                indoor = bool(probe(wm.encode(f)[0].float()[None])[0, 0] < 0)
        if indoor and back is not None:
            a = OPPOSITE[back[1]]
        else:
            a = ex.act(f)
        gb.step(MOVE_ACTIONS[a])
        if gb.last_fade and not indoor:  # walked through a door: never take it again
            ex.blocked.add((hash(f.tobytes()), a))
            back = (f, a)
        acts.append(a), fades.append(gb.last_fade), frames.append(gb.frame())
    return np.stack(frames), np.array(acts), np.array(fades)


def explore_frontier(gb: GameBoy, steps: int, visit: bool = False):
    """PRIVILEGED stand-in for a human / Claude explorer: frontier coverage over RAM tiles
    (`nav.explore`). Only its frames and buttons are used; memory and legs stay pixels-only."""
    from gb_nav_jepa.nav import explore as frontier

    gb.load_file(f"states/{START}.state")
    frames, acts, fades = [gb.frame()], [], []
    explore_frontier.pos = [gb.state().pos]  # diagnostics only (privileged)
    orig = gb.step

    def step(a):
        r = orig(a)
        if a in MOVE_ACTIONS:
            acts.append(MOVE_ACTIONS.index(a)), fades.append(gb.last_fade), frames.append(gb.frame())
            explore_frontier.pos.append(gb.state().pos)
        else:
            frames[-1] = gb.frame()
            explore_frontier.pos[-1] = gb.state().pos
        return r

    gb.step = step
    try:
        # stay in Pewter (the map border makes a plain coverage walker swing back and forth)
        if visit:  # stand on every tile: unvisited Pewter tiles first (ties: nearest, BFS order)
            seen = explore_frontier.pos
            def score(m, x, y):  # Pewter is 40x36 tiles; screen tiles beyond its edge are other maps
                if m != 2 or not (0 <= x < 40 and 0 <= y < 36):
                    return 1000 + y
                return 100 * ((m, x, y) in set(seen)) + y  # unvisited first, north first
        else:
            score = lambda m, x, y: y + (1000 if m != 2 else 0)  # noqa: E731
        frontier(gb, score, lambda g: len(acts) >= steps, max_steps=steps * 3)
    finally:
        del gb.step
    return np.stack(frames), np.array(acts), np.array(fades)


def go_to(gb: GameBoy, nav, goal: Goal, budget: int) -> tuple[str, int]:
    gb.load_file(f"states/{START}.state")
    nav.reset()
    nav.forget()
    g = copy.copy(goal)
    g.z = None
    for i in range(budget):
        if global_pos(gb) == (goal.gx, goal.gy):
            return "arrived", i
        gb.pyboy.memory[0xD0DB] = 0xFF
        gb.step("b" if gb.state().text_open else nav.act(gb, g))
        nav.observe(gb.frame(), gb.last_fade)
    return "budget", budget


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--nav", default="topodr-k5+jepa-latent-n2-b")
    ap.add_argument("--ckpt", default="runs/jepa_v8/latest.pt")
    ap.add_argument("--topo", default="runs/jepa_v8/topo_r1_doors_pix0.5.pt")
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 1000, 3000])
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", default="random", choices=["random", "novelty", "frontier", "visit"],
                    help="frontier = privileged coverage explorer (stand-in for a human / Claude)")
    ap.add_argument("--out", default="runs/eval_explore")
    args = ap.parse_args()
    gb = GameBoy(args.rom)
    goals = goal_frames(gb)
    rows = []
    for n in args.steps:
        nav = make_navs([args.nav], args.ckpt, 4, topo=args.topo)[0]  # fresh memory each time
        added = 0
        if n:
            if args.policy == "random":
                fr, ac, fd = explore(gb, n, args.seed)
            elif args.policy in ("frontier", "visit"):
                fr, ac, fd = explore_frontier(gb, n, visit=args.policy == "visit")
            else:
                g = nav.mem.node_bld == -1
                known = nav.mem.leaders[g, : nav.mem.latent(0).shape[0]].float()
                fr, ac, fd = explore_novelty(gb, nav.wm, n, probe=nav.probe, known=known)
            added = nav.mem.extend_frames(nav.wm, fr, ac, fd, probe=nav.probe)
            nav.memory_changed()
        for (lx, ly), goal in zip(TARGETS, goals):
            res, t = go_to(gb, nav, goal, args.budget)
            rows.append(dict(explore=n, policy=args.policy, new_nodes=added, target=[lx, ly], result=res, steps=t))
            print(f"explore {n:5d} (+{added:4d} nodes)  goal {lx:2d},{ly:2d}  {res:8s} {t:4d}", flush=True)
        ok = sum(r["result"] == "arrived" for r in rows if r["explore"] == n)
        print(f"== explore {n}: {ok}/{len(TARGETS)} arrived", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
