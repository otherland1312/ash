"""Navigators that move the player towards a goal, one button press at a time.

All share `act(gb, goal) -> action`. A goal carries a goal screenshot (what
the JEPA navigators get) and the goal's global position (only the hand-written
baseline and the evaluation see it).

  JepaPlanner  enumerate all move sequences of length H (4^H), roll them out
               in the world model, score the predicted states against the goal
               embedding, take the first move of the best sequence (MPC).
               cost="latent": L2 distance of embeddings (EB-JEPA planning cost)
               cost="probe":  tile distance of probe positions (compact state)
  BfsNavigator hand-written baseline: BFS on the walkable grid towards the
               goal position.
  RandomNavigator  uniform random moves.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch

from .data import MAP_OFFSETS
from .emu import MOVE_ACTIONS, GameBoy
from .nav import PLAYER, bfs
from .wm import WorldModel


@dataclass
class Goal:
    frame: np.ndarray  # 144x160 grayscale screenshot at the goal
    gx: int  # global tile position (privileged)
    gy: int
    z: torch.Tensor | None = None  # cached embedding


def global_pos(gb: GameBoy) -> tuple[int, int] | None:
    s = gb.state()
    if s.map_id not in MAP_OFFSETS:
        return None
    ox, oy = MAP_OFFSETS[s.map_id]
    return s.x + ox, s.y + oy


class JepaPlanner:
    """MPC over all 4^H move sequences in the world model (pixels in, button out).

    Optional memories, both computed from the agent's own observations only:
      blocked  if a press left the embedding (almost) unchanged, that press is
               not planned again from that exact screen (wall bumps)
      novelty  penalty for predicted states close to embeddings of screens
               already visited in this leg (escapes oscillation), weight lambda
    """

    def __init__(self, wm: WorldModel, horizon: int = 4, cost: str = "latent", novelty: float = 0.0,
                 blocked: bool = False, sigma: float = 1.5, eps: float = 0.5):
        self.wm, self.H, self.cost = wm, horizon, cost
        seqs = list(itertools.product(range(4), repeat=horizon))  # indices into MOVE_ACTIONS == ACTIONS[:4]
        self.seqs = torch.tensor(seqs, device=wm.device)
        self.novelty, self.use_blocked, self.sigma, self.eps = novelty, blocked, sigma, eps
        self.name = f"jepa-{cost}-H{horizon}" + (f"-n{novelty:g}" if novelty else "") + ("-b" if blocked else "")
        self.reset()

    def reset(self):
        self.mem: list[torch.Tensor] = []
        self.blocked: set[tuple[int, int]] = set()
        self.prev = None  # (z, frame hash, action index)

    def _dist(self, zs: torch.Tensor, goal: Goal) -> torch.Tensor:
        if goal.frame is None and goal.z is None:  # position goal (a tile Claude pointed at): probe cost
            tgt = torch.tensor([goal.gx, goal.gy], device=zs.device, dtype=torch.float32)
            return (self.wm.position(zs).float() - tgt).abs().sum(-1)
        if self.cost == "latent":
            return (zs - goal.z).norm(dim=-1)
        return (self.wm.position(zs) - self.wm.position(goal.z)).abs().sum(-1)  # Manhattan tiles

    def act(self, gb: GameBoy, goal: Goal) -> str:
        if goal.z is None and goal.frame is not None:
            goal.z = self.wm.encode(goal.frame)[0]
        frame = gb.frame()
        h = hash(frame.tobytes())
        z0 = self.wm.encode(frame)[0]
        if self.prev is not None and self.use_blocked:
            zp, hp, ap = self.prev
            if (z0 - zp).norm() < self.eps:
                self.blocked.add((hp, ap))
        zs = self.wm.rollout(z0, self.seqs)  # [B, H, D]
        d = self._dist(zs, goal)  # [B, H]
        d = d + torch.arange(1, self.H + 1, device=d.device) * 1e-3  # ties -> reach it earlier
        cost = d.min(dim=1).values
        if self.novelty and self.mem:
            m = torch.stack(self.mem)  # [M, D]
            dd = torch.cdist(zs[:, 0].float(), m.float())  # [B, M] first predicted state vs visited
            cost = cost + self.novelty * torch.exp(-dd.pow(2) / (2 * self.sigma**2)).sum(1)
        if self.use_blocked:
            for a in range(4):
                if (h, a) in self.blocked:
                    cost[self.seqs[:, 0] == a] = float("inf")
            if torch.isinf(cost).all():
                cost = d.min(dim=1).values
        if not self.mem or (z0 - self.mem[-1]).norm() >= self.eps:  # a bump does not count as a 2nd visit
            self.mem.append(z0)
        a = int(self.seqs[cost.argmin(), 0])
        self.prev = (z0, h, a)
        return MOVE_ACTIONS[a]


class BfsNavigator:
    name = "bfs-baseline"

    def __init__(self, visit_weight: float = 2.0):
        self.visit_weight = visit_weight
        self.visits: dict[tuple[int, int], int] = {}

    def reset(self):
        self.visits = {}

    def act(self, gb: GameBoy, goal: Goal) -> str:
        pos = global_pos(gb)
        if pos is None:
            return "down"
        self.visits[pos] = self.visits.get(pos, 0) + 1
        best, best_move = None, None
        for (r, c), move in bfs(gb.walkable()).items():
            if not move:
                continue
            x, y = pos[0] + c - PLAYER[1], pos[1] + r - PLAYER[0]
            v = abs(x - goal.gx) + abs(y - goal.gy) + self.visit_weight * self.visits.get((x, y), 0)
            if best is None or v < best:
                best, best_move = v, move
        return best_move or MOVE_ACTIONS[np.random.randint(4)]


class RandomNavigator:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, gb: GameBoy, goal: Goal) -> str:
        return MOVE_ACTIONS[self.rng.integers(4)]


def screen_shift(old: np.ndarray, new: np.ndarray, action: str, min_match: float = 0.85) -> int:
    """Tiles the player moved with `action`, from pixels only (0, 1 or 2 for a ledge jump).

    The camera keeps the player centered, so a step scrolls the whole screen by 16 px against
    the walking direction. Returns the shift (in tiles) whose overlap matches best, if good enough.
    """
    if action not in MOVE_ACTIONS:
        return 0
    # compare "no move" with a 1- or 2-tile scroll and take the best match (on repeating
    # patterns "no move" can match almost as well, so never decide on that alone)
    best, best_k = max(min_match, (old == new).mean()), 0
    for k in (1, 2):
        p = 16 * k
        if action == "up":
            a, b = new[p:], old[:-p]
        elif action == "down":
            a, b = new[:-p], old[p:]
        elif action == "left":
            a, b = new[:, p:], old[:, :-p]
        else:
            a, b = new[:, :-p], old[:, p:]
        m = (a == b).mean()
        if m > best:
            best, best_k = m, k
    return best_k


class PointWalker:
    """Walk to a tile offset (dx, dy) from the start, pixel-only.

    Dead reckoning from screen scrolls tracks the remaining offset exactly; each step the local
    MPC planner aims at probe(current screen) + remaining offset (the probe's per-screen bias
    cancels, because only the difference to the current estimate matters)."""

    name = "point-walker"
    DIRS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

    def __init__(self, wm: WorldModel, novelty: float = 8.0, topo=None, near: int = 3):
        """topo: optional TopoPlanner on the same world model; while more than `near` tiles away it
        routes to the memory node whose probe-estimated position is the target (detours, ledges)."""
        self.wm, self.topo, self.near = wm, topo, near
        self.local = JepaPlanner(wm, horizon=4, cost="probe", novelty=novelty, blocked=True)
        self._node_pos = None

    def start(self, dx: int, dy: int):
        self.remaining = [dx, dy]
        self.local.reset()
        if self.topo is not None:
            self.topo.reset()
        self._goal = None  # memory goal (node id, Goal)
        self.prev = None  # (frame, action)
        self.blocked: set = set()  # (remaining offset, action) pairs that did not move
        self.last_dir_opposite = None

    def _memory_goal(self, tx: float, ty: float):
        mem = self.topo.mem
        if self._node_pos is None:
            self._node_pos = self.wm.position(mem.leaders).float()
        d = (self._node_pos - torch.tensor([tx, ty], device=self._node_pos.device)).abs().sum(-1)
        i = int(d.argmin())
        if float(d[i]) > 0.75:
            return None
        if self._goal is None or self._goal[0] != i:
            self.topo.reset()
            self._goal = (i, Goal(None, round(tx), round(ty), z=mem.leaders[i]))
        return self._goal[1]

    def arrived(self) -> bool:
        return self.remaining == [0, 0]

    def observe(self, frame: np.ndarray):
        if self.prev is not None:
            k = screen_shift(self.prev[0], frame, self.prev[1])
            ddx, ddy = self.DIRS.get(self.prev[1], (0, 0))
            if k == 0 and self.prev[1] in self.DIRS:
                self.blocked.add((tuple(self.remaining), self.prev[1]))
            self.remaining[0] -= k * ddx
            self.remaining[1] -= k * ddy
            self.prev = None

    def _final_approach(self) -> str:
        """Last few tiles: step along the known remaining offset; skip moves that did not scroll."""
        rx, ry = self.remaining
        key = tuple(self.remaining)

        def gain(a):
            dx, dy = self.DIRS[a]
            return abs(rx) + abs(ry) - abs(rx - dx) - abs(ry - dy)

        order = sorted(self.DIRS, key=lambda a: (-gain(a), a == self.last_dir_opposite))
        for a in order:
            if (key, a) not in self.blocked:
                return a
        return order[0]

    def act(self, gb: GameBoy) -> str:
        frame = gb.frame()
        self.observe(frame)
        z = self.wm.encode(frame)
        here = self.wm.position(z)[0].float()
        goal = Goal(None, float(here[0]) + self.remaining[0], float(here[1]) + self.remaining[1])
        far = abs(self.remaining[0]) + abs(self.remaining[1]) > self.near
        if not far:
            a = self._final_approach()
        else:
            mg = self._memory_goal(goal.gx, goal.gy) if self.topo is not None else None
            a = self.topo.act(gb, mg) if mg is not None else self.local.act(gb, goal)
        self.last_dir_opposite = {"up": "down", "down": "up", "left": "right", "right": "left"}.get(a)
        self.prev = (frame, a)
        return a


class OracleNavigator:
    """Privileged upper bound for the legs (evaluation only): shortest path over every RAM transition
    (map, x, y) -> (map, x, y) seen in the recordings, through doors and gate buildings too.
    Uses RAM for both planning and localisation, so it shows what perfect legs would give Claude."""

    name = "oracle"

    def __init__(self, data: str = "data/nav_v5", cache: str = "runs/oracle_graph.npz"):
        import glob
        import json
        from collections import Counter
        from pathlib import Path

        if Path(cache).exists():
            e = np.load(cache)["edges"]
        else:
            f = json.loads((Path(data) / "meta.json").read_text())["ram_fields"]
            im, ix, iy = f.index("map_id"), f.index("x"), f.index("y")
            cnt: Counter = Counter()
            for p in sorted(glob.glob(f"{data}/ep_*.npz")):
                d = np.load(p)
                r, acts = d["ram"][:, [im, ix, iy]], d["actions"]
                t = 0
                while t < len(acts):
                    nxt = t + 1
                    # stale state at a warp: new map, old x, y; the next state on the same map is then
                    # more than 2 tiles away (impossible for a real step) -> skip it, link to the state after
                    # (it can repeat for a few records while the fade runs)
                    if r[nxt, 0] != r[t, 0]:
                        k = nxt
                        while k + 1 < len(r) and k < nxt + 4 and r[k + 1, 0] == r[k, 0]:
                            if abs(r[k + 1, 1:] - r[k, 1:]).sum() > 2:
                                nxt = k + 1
                                break
                            k += 1
                    if acts[t] < 4 and (r[nxt] != r[t]).any():
                        cnt[(*map(int, r[t]), int(acts[t]), *map(int, r[nxt]))] += 1
                    t = nxt  # never use the stale state as a source either
            e = np.array([(*k, c) for k, c in cnt.items()], np.int32)
            np.savez(cache, edges=e)
        self.out: dict[tuple, list] = {}
        self.inc: dict[tuple, list] = {}
        for m0, x0, y0, a, m1, x1, y1, c in e:
            s, t = (int(m0), int(x0), int(y0)), (int(m1), int(x1), int(y1))
            self.out.setdefault(s, []).append((int(a), t, int(c)))
            self.inc.setdefault(t, []).append(s)
        self._goal = None
        self.fallback = BfsNavigator()
        self.blocked: set = set()  # (state, target) moves that did not happen in this leg
        self._last = None

    def reset(self):
        self._goal = None
        self.blocked = set()
        self._last = None
        self.fallback.reset()

    def _dist_to(self, gx: int, gy: int) -> dict:
        from collections import deque

        goals = [s for s in self.inc if s[0] in MAP_OFFSETS and
                 (s[1] + MAP_OFFSETS[s[0]][0], s[2] + MAP_OFFSETS[s[0]][1]) == (gx, gy)]
        dist = {s: 0 for s in goals}
        q = deque(goals)
        while q:
            u = q.popleft()
            for v in self.inc.get(u, ()):
                if v not in dist and (v, u) not in self.blocked:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    def act(self, gb: GameBoy, goal: Goal) -> str:
        if self._goal != (goal.gx, goal.gy):
            self._goal, self._dist = (goal.gx, goal.gy), self._dist_to(goal.gx, goal.gy)
        s = gb.state()
        cur = (s.map_id, s.x, s.y)
        if self._last is not None and self._last[0] == cur:  # the planned move did not happen: replan
            self.blocked.add(self._last)
            self._dist = self._dist_to(goal.gx, goal.gy)
        best = None
        for a, t, c in self.out.get(cur, ()):
            d = self._dist.get(t)
            if (cur, t) in self.blocked:
                continue
            if d is not None and (best is None or (d, -c) < best[0]):
                best = ((d, -c), a, t)
        if best is None:
            self._last = None
            return self.fallback.act(gb, goal)
        self._last = (cur, best[2])
        return MOVE_ACTIONS[best[1]]
