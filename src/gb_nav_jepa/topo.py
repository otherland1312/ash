"""Topological memory over world-model embeddings (pixel-only long-range planning).

Built from recorded episodes:
  nodes  leader clustering of frame embeddings with radius r (a step that moves
         the player changes the embedding by > ~1.1, a blocked press by ~0.03)
  edges  directed, one per recorded transition between two different nodes
         (directed because ledges are one-way)
Planning: Dijkstra to the goal node on the reversed graph; the local MPC planner
is given the node `lookahead` hops ahead on the shortest path as its sub-goal.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .data import global_xy
from .emu import GameBoy
from .planner import Goal, JepaPlanner
from .wm import WorldModel


def leader_cluster(z: torch.Tensor, r: float, chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy leader clustering. Returns (leaders [L, D], assignment [N])."""
    leaders = z[:1].clone()
    assign = torch.empty(len(z), dtype=torch.long, device=z.device)
    for s in range(0, len(z), chunk):
        block = z[s : s + chunk]
        for i in range(len(block)):  # sequential so new leaders are visible to later points
            d = (leaders - block[i]).norm(dim=1)
            j = int(d.argmin())
            if d[j] <= r:
                assign[s + i] = j
            else:
                leaders = torch.cat([leaders, block[i : i + 1]])
                assign[s + i] = len(leaders) - 1
    return leaders, assign


class TopoMemory:
    def __init__(self, leaders: torch.Tensor, edges: np.ndarray, info: dict):
        self.leaders, self.info = leaders, info
        n = len(leaders)
        w = np.ones(len(edges))
        # reversed graph: dist[v] = shortest path from v to the goal
        self.rev = coo_matrix((w, (edges[:, 1], edges[:, 0])), shape=(n, n)).tocsr()

    @classmethod
    def build(cls, wm: WorldModel, data: str, r: float = 1.0, max_eps: int | None = None) -> "TopoMemory":
        files = sorted(glob.glob(f"{data}/ep_*.npz"))[:max_eps]
        meta = json.loads((Path(data) / "meta.json").read_text())
        f = meta["ram_fields"]
        im, ix, iy = f.index("map_id"), f.index("x"), f.index("y")
        zs, keep, gpos, ep_id = [], [], [], []
        for e, p in enumerate(files):
            d = np.load(p)
            ram = d["ram"]
            gx, gy, ok = global_xy(ram[:, im], ram[:, ix], ram[:, iy])
            zs.append(wm.encode(list(d["frames"])).float())
            keep.append(ok)
            gpos.append(np.stack([gx, gy], 1))
            ep_id.append(np.full(len(ok), e))
        z = torch.cat(zs)
        keep, gpos, ep_id = np.concatenate(keep), np.concatenate(gpos), np.concatenate(ep_id)
        leaders, assign = leader_cluster(z, r)
        a = assign.cpu().numpy()
        same_ep = ep_id[1:] == ep_id[:-1]
        both = keep[1:] & keep[:-1]
        src, dst = a[:-1][same_ep & both], a[1:][same_ep & both]
        edges = np.unique(np.stack([src, dst], 1)[src != dst], axis=0)
        # purity (evaluation only): fraction of members at the node's most common global position
        pure = []
        for node in np.unique(a[keep]):
            members = gpos[keep & (a == node)]
            _, counts = np.unique(members, axis=0, return_counts=True)
            pure.append(counts.max() / counts.sum())
        info = dict(frames=int(len(z)), nodes=int(len(leaders)), edges=int(len(edges)), radius=r,
                    purity_mean=float(np.mean(pure)), purity_p10=float(np.percentile(pure, 10)))
        return cls(leaders, edges, info)

    def nearest(self, z: torch.Tensor) -> tuple[int, float]:
        d = (self.leaders - z).norm(dim=1)
        j = int(d.argmin())
        return j, float(d[j])

    def near_set(self, z: torch.Tensor, radius: float = 2.5, kmin: int = 3, kmax: int = 10) -> np.ndarray:
        """Nodes near an embedding: all within `radius`, at least kmin, at most kmax (nearest first).
        Facing changes move the embedding about as much as a step, so a single
        nearest node can be one no walk ever enters (e.g. 'facing down' at a spawn point)."""
        d = (self.leaders - z).norm(dim=1)
        order = torch.argsort(d)[:kmax]
        keep = [int(j) for i, j in enumerate(order) if i < kmin or d[j] <= radius]
        return np.array(keep)

    def extend(self, z_seq: torch.Tensor, r: float | None = None) -> int:
        """Online memory: add one trajectory of embeddings [T, D] (pixels only).
        Frames join the nearest node within r, else become new nodes; consecutive
        frames in different nodes add a directed edge. Returns the number of new nodes."""
        r = r if r is not None else self.info.get("radius", 1.0)
        n0 = len(self.leaders)
        ids = []
        for z in z_seq:
            d = (self.leaders - z).norm(dim=1)
            j = int(d.argmin())
            if d[j] > r:
                self.leaders = torch.cat([self.leaders, z[None].to(self.leaders.dtype)])
                j = len(self.leaders) - 1
            ids.append(j)
        n = len(self.leaders)
        old = self.rev.tocoo()
        src = list(old.col) + [a for a, b in zip(ids, ids[1:]) if a != b]  # rev stores (dst, src)
        dst = list(old.row) + [b for a, b in zip(ids, ids[1:]) if a != b]
        e = np.unique(np.stack([src, dst], 1), axis=0)
        self.rev = coo_matrix((np.ones(len(e)), (e[:, 1], e[:, 0])), shape=(n, n)).tocsr()
        return n - n0

    def save(self, path: str | Path):
        torch.save(dict(leaders=self.leaders.cpu(), rev=self.rev, info=self.info), path)

    @classmethod
    def load(cls, path: str | Path, device=None) -> "TopoMemory":
        import os
        device = device or os.environ.get("GBNAV_DEVICE", "cuda")
        blob = torch.load(path, map_location=device, weights_only=False)
        self = cls.__new__(cls)
        self.leaders, self.rev, self.info = blob["leaders"].to(device), blob["rev"], blob["info"]
        return self


class TopoPlanner:
    """Long-range: follow the topological path, MPC to a sub-goal a few hops ahead."""

    def __init__(self, wm: WorldModel, mem: TopoMemory, local: JepaPlanner, lookahead: int = 3,
                 unknown: float = 2.0):
        self.wm, self.mem, self.local, self.k = wm, mem, local, lookahead
        self.unknown = unknown  # farther than this from every node = screen not in memory
        self.name = f"topo-k{lookahead}+{local.name}"
        self._goal_id = None

    def reset(self):
        self.local.reset()
        self._goal_id = None

    def act(self, gb: GameBoy, goal: Goal) -> str:
        if goal.z is None:
            goal.z = self.wm.encode(goal.frame)[0]
        if self._goal_id is None:
            self._goal_known = self.mem.nearest(goal.z)[1] <= self.unknown
            goals = self.mem.near_set(goal.z)
            self._dist = dijkstra(self.mem.rev, indices=goals, min_only=True)  # dist to nearest goal node
            self._fwd = self.mem.rev.T.tocsr()
            self._goal_id = id(goal)
        z0 = self.wm.encode(gb.frame())[0]
        if not self._goal_known or self.mem.nearest(z0)[1] > self.unknown:
            return self.local.act(gb, goal)  # unknown territory: no map to follow, plan locally
        cand = self.mem.near_set(z0, kmax=5)
        here = int(cand[np.argmin(self._dist[cand])])  # nearby node with the shortest path
        # walk k hops greedily downhill in dist-to-goal along forward edges
        node = here
        fwd = self._fwd
        for _ in range(self.k):
            nbrs = fwd.indices[fwd.indptr[node] : fwd.indptr[node + 1]]
            if len(nbrs) == 0:
                break
            nxt = nbrs[np.argmin(self._dist[nbrs])]
            if not self._dist[nxt] < self._dist[node]:
                break
            node = nxt
        if node == here or not np.isfinite(self._dist[here]):
            sub = goal  # at the goal node, or no path: aim at the goal itself
        else:
            sub = Goal(frame=None, gx=goal.gx, gy=goal.gy, z=self.mem.leaders[node])
        return self.local.act(gb, sub)
