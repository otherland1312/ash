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
        if self.cost == "latent":
            return (zs - goal.z).norm(dim=-1)
        return (self.wm.position(zs) - self.wm.position(goal.z)).abs().sum(-1)  # Manhattan tiles

    def act(self, gb: GameBoy, goal: Goal) -> str:
        if goal.z is None:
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
