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
import collections
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .data import global_xy
from .emu import MOVE_ACTIONS, GameBoy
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


MIN_CONTRAST = 40.0  # frame std below this = black or fading screen (warp); normal screens are >= ~60
MIN_BRIGHT = 50.0  # frame mean below this = half-faded screen (normal screens: 0.1% below ~41)
MAX_GAP = 6  # bridge at most this many such frames
GOAL_NEAR_TILES = 2  # a walked tile this many steps from an unwalked goal tile can stand in for it
LAT_CAP = 1.0  # cap on the latent part of the key distance (see TopoMemory.dist)
GOAL_TRUST = 2.0  # plain key distance below which the goal's latent is trusted (capped mode)
GOAL_UNKNOWN = 5.0  # goal screenshots farther than this from every node = goal not in memory
# (looser than `unknown` for the current screen: a place screenshot was taken once, at a tile random
# walks may have missed; its nearest nodes are still the right area, the local planner does the rest)
MAX_PRESS = 3  # a recorded edge pressed this often in one leg = a loop: drop it
MAX_JUMP = 3  # a new 'here' may be at most this many hops closer to the goal than the last one
STUCK = 3  # this many planner steps on the same tile: rule out the node we think we are at
SAME_TILE = 1.0  # thumbnail L2 below this = still on the same tile (same tile <= 0.4, next tile >= 2.6)


def shifted_thumb_dist(T: torch.Tensor, g: torch.Tensor, tiles: int = GOAL_NEAR_TILES):
    """Thumbnail distance of each row of T [N, 360] to g [360] when the screens are shifted by up to
    `tiles` whole tiles (1 tile = 2 thumbnail cells), compared on the overlap and scaled to full
    size. Returns (best distance [N], its shift in tiles [N]). The shift 0 itself is left out."""
    A, G = T.view(-1, 18, 20), g.view(18, 20)
    best = torch.full((len(T),), float("inf"), device=T.device)
    sh = torch.zeros(len(T), dtype=torch.long, device=T.device)
    for dy in range(-tiles, tiles + 1):
        for dx in range(-tiles, tiles + 1):
            k = abs(dx) + abs(dy)
            if k == 0 or k > tiles:
                continue
            y, x = 2 * dy, 2 * dx
            a = A[:, max(y, 0): 18 + min(y, 0), max(x, 0): 20 + min(x, 0)]
            b = G[max(-y, 0): 18 + min(-y, 0), max(-x, 0): 20 + min(-x, 0)]
            d = (a - b).flatten(1).norm(dim=1) * (360 / b.numel()) ** 0.5
            better = d < best
            best, sh = torch.where(better, d, best), torch.where(better, torch.full_like(sh, k), sh)
    return best, sh


def goal_shift(h: torch.Tensor, g: torch.Tensor, tiles: int = GOAL_NEAR_TILES):
    """Which whole-tile shift (|dy| + |dx| <= tiles) makes screen thumbnail h look like goal g.
    Returns (distance scaled to full size, dy, dx): dy > 0 = the goal is dy tiles further down."""
    A, G = h.view(18, 20), g.view(18, 20)
    best = (float("inf"), 0, 0)
    for dy in range(-tiles, tiles + 1):
        for dx in range(-tiles, tiles + 1):
            if abs(dx) + abs(dy) > tiles:
                continue
            y, x = 2 * dy, 2 * dx
            a = A[max(y, 0): 18 + min(y, 0), max(x, 0): 20 + min(x, 0)]
            b = G[max(-y, 0): 18 + min(-y, 0), max(-x, 0): 20 + min(-x, 0)]
            d = float((a - b).norm()) * (360 / b.numel()) ** 0.5
            if d < best[0]:
                best = (d, dy, dx)
    return best


def thumb(frames) -> torch.Tensor:
    """8x8 mean-pooled screen, [N, 144, 160] -> [N, 360] in 0..1. Separates screens the encoder merges
    (same tile, other facing ~0.2-0.4; neighbouring tiles >= 2.6)."""
    f = np.asarray(frames, dtype=np.float32).reshape(-1, 18, 8, 20, 8).mean((2, 4))
    return torch.from_numpy(f.reshape(len(f), -1) / 255.0)


def is_fade(frame: np.ndarray) -> bool:
    """Black or fading screen (door / warp transition), pixels only."""
    f = np.asarray(frame, np.float32)
    return bool(f.std() < MIN_CONTRAST or f.mean() < MIN_BRIGHT)


def load_indoor_probe(path: str | Path, dim: int, device) -> torch.nn.Module:
    """Indoor / outdoor classifier on embeddings (trained with RAM labels, used on pixels)."""
    net = torch.nn.Sequential(torch.nn.Linear(dim, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))
    net.load_state_dict(torch.load(path, map_location=device))
    return net.to(device).eval()


OPPOSITE = {0: 1, 1: 0, 2: 3, 3: 2}  # up<->down, left<->right (indices into MOVE_ACTIONS)


class TopoMemory:
    def __init__(self, leaders: torch.Tensor, edges: np.ndarray, info: dict, node_bld=None,
                 bld_doors=None, warp_action=None):
        self.leaders, self.info = leaders, info
        n = len(leaders)
        # door context (optional): building id per node (-1 = outdoors), door nodes per building,
        # and the button that crosses each door / stairs edge (u, v) -> action index
        self.node_bld = node_bld if node_bld is not None else np.full(n, -1)
        self.bld_doors = bld_doors or {}
        self.warp_action = warp_action or {}
        self.edge_action = {}  # indoor edges: (u, v) -> button (recorded, else opposite of the way back)
        self.pix_w = 0.0  # > 0: keys are [z_w * latent, pix_w * thumbnail] (see key())
        self.z_w = 1.0  # < 1: the thumbnail dominates (the encoder is unstable on unseen screens)
        self.eye_cfg, self.eye_w, self._eye, self.lat = None, 0.0, None, None  # V-JEPA 2 eye (see eye.py)
        self.out_action = {}  # outdoor edges: (u, v) -> recorded button (replay legs only)
        w = np.ones(len(edges))
        # reversed graph: dist[v] = shortest path from v to the goal
        self.rev = coo_matrix((w, (edges[:, 1], edges[:, 0])), shape=(n, n)).tocsr()

    @classmethod
    def build(cls, wm: WorldModel, data: str, r: float = 1.0, max_eps: int | None = None,
              pixel_edges: bool = False) -> "TopoMemory":
        """pixel_edges=False: edges only between frames on outdoor maps with a known offset (RAM filter;
        disconnects every building and gate). True: edges from pixels only, bridging black / fade
        gaps at doors; connects gates, but look-alike interiors (houses, the two forest gates) then
        merge into shared nodes and create shortcuts that do not exist (2026-11-25)."""
        files = sorted(glob.glob(f"{data}/ep_*.npz"))[:max_eps]
        meta = json.loads((Path(data) / "meta.json").read_text())
        f = meta["ram_fields"]
        im, ix, iy = f.index("map_id"), f.index("x"), f.index("y")
        zs, keep, gpos, ep_id, good = [], [], [], [], []
        for e, p in enumerate(files):
            d = np.load(p)
            ram = d["ram"]
            gx, gy, ok = global_xy(ram[:, im], ram[:, ix], ram[:, iy])
            zs.append(wm.encode(list(d["frames"])).float())
            keep.append(ok)
            fr = d["frames"].reshape(len(d["frames"]), -1).astype(np.float32)
            good.append(fr.std(1) >= MIN_CONTRAST)  # pixels only: black / fading screens at warps
            gpos.append(np.stack([gx, gy], 1))
            ep_id.append(np.full(len(ok), e))
        z = torch.cat(zs)
        keep, gpos, ep_id, good = (np.concatenate(keep), np.concatenate(gpos), np.concatenate(ep_id),
                                   np.concatenate(good))
        leaders, assign = leader_cluster(z, r)
        a = assign.cpu().numpy()
        # edges between consecutive good frames of one episode, bridging short black / fade gaps (doors):
        # no RAM here, so paths through buildings and gates stay connected
        if not pixel_edges:
            good = good & keep
        g = np.nonzero(good)[0]
        link = (ep_id[g[1:]] == ep_id[g[:-1]]) & (g[1:] - g[:-1] <= MAX_GAP + 1)
        src, dst = a[g[:-1][link]], a[g[1:][link]]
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

    @classmethod
    def build_doors(cls, wm: WorldModel, data: str, probe: str, r: float = 1.0,
                    max_eps: int | None = None, pix_w: float = 0.0, z_w: float = 1.0,
                    eye=None, eye_w: float = 5.0) -> "TopoMemory":
        """Memory with door context, pixels only (RAM is used for the purity statistic only).

        Each episode is cut at fades (black / half-faded screens) into stretches; a stretch is indoors
        if most of its frames are (indoor probe). Outdoor frames share one global set of nodes.
        A visit = consecutive indoor stretches (stairs fade between them); its doors = the global
        nodes of the outdoor frame just before and just after it. Visits that share a door belong to
        the same building, and every building gets its own nodes: look-alike interiors in different
        places can no longer merge. Door and stairs edges store the button that crossed them
        (and the opposite button for the way back)."""
        files = sorted(glob.glob(f"{data}/ep_*.npz"))[:max_eps]
        meta = json.loads((Path(data) / "meta.json").read_text())
        f = meta["ram_fields"]
        im, ix, iy = f.index("map_id"), f.index("x"), f.index("y")
        clf = None
        if eye is not None and eye.P is None:  # fit the eye's PCA on recorded frames
            rng = np.random.default_rng(0)
            sample = np.concatenate([np.load(p)["frames"][::8] for p in rng.choice(files, 150, replace=False)])
            eye.fit(sample)
        eps = []  # per episode: z [T, D], actions, fade [T], indoor [T], gpos, keep
        for p in files:
            d = np.load(p)
            fr = d["frames"]
            flat = fr.reshape(len(fr), -1).astype(np.float32)
            fade = (flat.std(1) < MIN_CONTRAST) | (flat.mean(1) < MIN_BRIGHT)
            z = wm.encode(list(fr)).float()
            if clf is None:
                clf = load_indoor_probe(probe, z.shape[1], z.device)
            with torch.no_grad():
                indoor = (clf(z).squeeze(1) < 0).cpu().numpy()
            lat = z.cpu()  # JEPA latent: the local planner's sub-goal target
            if eye is not None:  # memory key = [eye_w * V-JEPA 2 code, pix_w * thumbnail]
                z = torch.cat([eye_w * eye.encode(fr).to(z.device), pix_w * thumb(fr).to(z.device)], 1)
            elif pix_w:  # memory key = [z_w * JEPA latent, pix_w * thumbnail]
                z = torch.cat([z_w * z, pix_w * thumb(fr).to(z.device)], 1)
            ram = d["ram"]
            gx, gy, ok = global_xy(ram[:, im], ram[:, ix], ram[:, iy])
            cut = d["fade"] if "fade" in d else np.zeros(len(d["actions"]), bool)  # door seen during step t
            eps.append(dict(z=z, lat=lat, act=d["actions"], fade=fade, cut=cut, indoor=indoor, gpos=np.stack([gx, gy], 1),
                            keep=ok))
        # stretches: runs of non-fade frames (runs of length 1 next to a fade are fade remnants)
        for e in eps:
            T = len(e["fade"])
            runs, t = [], 0
            while t < T:
                if e["fade"][t]:
                    t += 1
                    continue
                u = t
                while u + 1 < T and not e["fade"][u + 1] and not e["cut"][u]:
                    u += 1
                if u > t or (t == 0 and u == T - 1) or (u < T - 1 and e["cut"][u]) or (t > 0 and e["cut"][t - 1]):
                    runs.append((t, u, bool(e["indoor"][t:u + 1].mean() > 0.5)))
                t = u + 1
            e["runs"] = runs
        # 1) global nodes from outdoor frames
        out_idx = [(k, t) for k, e in enumerate(eps) for (a, b, ind) in e["runs"] if not ind for t in range(a, b + 1)]
        zg = torch.stack([eps[k]["z"][t] for k, t in out_idx])
        g_leaders, g_assign = leader_cluster(zg, r)
        g_assign = g_assign.cpu().numpy()
        node_of = {kt: int(g_assign[i]) for i, kt in enumerate(out_idx)}
        # 2) visits (runs of indoor stretches) and their doors
        visits = []  # (k, [stretches], door_in node or None, door_in frame t, door_out node or None)
        for k, e in enumerate(eps):
            runs, i = e["runs"], 0
            while i < len(runs):
                if not runs[i][2]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(runs) and runs[j + 1][2]:
                    j += 1
                din = node_of[(k, runs[i - 1][1])] if i > 0 else None
                dout = node_of[(k, runs[j + 1][0])] if j + 1 < len(runs) else None
                visits.append((k, runs[i:j + 1], din, (runs[i - 1][1] if i > 0 else None), dout))
                i = j + 1
        parent: dict = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for _, _, din, _, dout in visits:
            if din is not None and dout is not None:
                parent[find(din)] = find(dout)
            for dn in (din, dout):
                if dn is not None:
                    find(dn)
        # doors that are neighbours outdoors (same spot, other facing; one step apart) are one door:
        # leaving a gate puts you on the mat facing away, entering means facing it
        door_nodes = set(parent)
        for k, e in enumerate(eps):
            for (a, c, ind) in e["runs"]:
                if ind:
                    continue
                for t in range(a, c):
                    u, v = node_of[(k, t)], node_of[(k, t + 1)]
                    if u != v and u in door_nodes and v in door_nodes:
                        parent[find(u)] = find(v)
        # 3) building nodes: indoor frames clustered per building (visits without any door are dropped)
        n_glob = len(g_leaders)
        leaders = [g_leaders]
        node_bld = [np.full(n_glob, -1)]
        bld_id: dict = {}
        bld_doors: dict = {}
        offset = n_glob
        by_bld: dict = {}
        for vi, (k, sts, din, _, dout) in enumerate(visits):
            door = din if din is not None else dout
            if door is None:
                continue
            root = find(door)
            b = bld_id.setdefault(root, len(bld_id))
            bld_doors.setdefault(b, set()).update(x for x in (din, dout) if x is not None)
            by_bld.setdefault(b, []).append(vi)
        for b, vis in by_bld.items():
            idx = [(visits[vi][0], t) for vi in vis for (a, c, _) in visits[vi][1] for t in range(a, c + 1)]
            zb = torch.stack([eps[k]["z"][t] for k, t in idx])
            lb, ab = leader_cluster(zb, r)
            ab = ab.cpu().numpy()
            for i, kt in enumerate(idx):
                node_of[kt] = offset + int(ab[i])
            leaders.append(lb)
            node_bld.append(np.full(len(lb), b))
            offset += len(lb)
        # 4) edges
        edges, warp = set(), {}
        from collections import Counter
        fwd_act: dict = {}  # indoor edges: recorded buttons (u, v) -> Counter
        rev_act: dict = {}  # the way back: opposite buttons (used only if no recorded one)
        out_act: dict = {}  # outdoor edges: recorded buttons (used only by replay legs)

        def link(u, v, both=False, action=None, indoor_act=None):
            if u == v:
                return
            edges.add((u, v))
            if action is not None:
                warp[(u, v)] = int(action)
            if indoor_act is not None and indoor_act < 4:
                fwd_act.setdefault((u, v), Counter())[int(indoor_act)] += 1
                rev_act.setdefault((v, u), Counter())[OPPOSITE[int(indoor_act)]] += 1
            if both:
                edges.add((v, u))
                if action is not None and action in OPPOSITE:
                    warp.setdefault((v, u), OPPOSITE[int(action)])

        for k, e in enumerate(eps):
            runs = e["runs"]
            for (a, c, ind) in runs:  # inside a stretch: directed outdoors (ledges), both ways indoors
                for t in range(a, c):
                    if (k, t) in node_of and (k, t + 1) in node_of:
                        u, v = node_of[(k, t)], node_of[(k, t + 1)]
                        link(u, v, both=ind, indoor_act=int(e["act"][t]) if ind else None)
                        if not ind and u != v and e["act"][t] < 4:
                            out_act.setdefault((u, v), Counter())[int(e["act"][t])] += 1
            for (a0, c0, i0), (a1, c1, i1) in zip(runs, runs[1:]):  # across a fade: door or stairs
                if a1 - c0 - 1 > MAX_GAP or (k, c0) not in node_of or (k, a1) not in node_of:
                    continue
                act = e["act"][c0]
                if act < 4:
                    link(node_of[(k, c0)], node_of[(k, a1)], both=(i0 or i1), action=act)
        edges = np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)
        edge_action = {k: c.most_common(1)[0][0] for k, c in rev_act.items()}
        edge_action.update({k: c.most_common(1)[0][0] for k, c in fwd_act.items()})  # recorded wins
        # purity (evaluation only, RAM): outdoor nodes
        pure = []
        pos_by = {}
        for (k, t), nd in node_of.items():
            if nd < n_glob and eps[k]["keep"][t]:
                pos_by.setdefault(nd, []).append(tuple(eps[k]["gpos"][t]))
        for v in pos_by.values():
            _, counts = np.unique(np.array(v), axis=0, return_counts=True)
            pure.append(counts.max() / counts.sum())
        L = torch.cat(leaders)
        info = dict(frames=int(sum(len(e["fade"]) for e in eps)), nodes=int(len(L)), global_nodes=int(n_glob),
                    buildings=len(by_bld), visits=len(visits), edges=int(len(edges)), warp_edges=len(warp),
                    radius=r, pix_w=pix_w, z_w=z_w, purity_mean=float(np.mean(pure)), purity_p10=float(np.percentile(pure, 10)))
        mem = cls(L, edges, info, node_bld=np.concatenate(node_bld), bld_doors=bld_doors, warp_action=warp)
        mem.edge_action = edge_action
        mem.out_action = {k: c.most_common(1)[0][0] for k, c in out_act.items()}
        mem.pix_w, mem.z_w = pix_w, z_w
        if eye is not None:
            mem.eye_cfg, mem.eye_w, mem._eye = eye.cfg(), eye_w, eye
            lat = torch.zeros(len(L), eps[0]["lat"].shape[1])
            cnt = torch.zeros(len(L))
            for (k, t), nd in node_of.items():
                lat[nd] += eps[k]["lat"][t]
                cnt[nd] += 1
            mem.lat = (lat / cnt.clamp(min=1)[:, None]).to(L.device)
            mem.info.update(eye="vjepa2", eye_w=eye_w)
        return mem

    def eye(self):
        if self.eye_cfg is not None and self._eye is None:
            from .eye import VJepaEye

            self._eye = VJepaEye(self.eye_cfg, device=str(self.leaders.device))
        return self._eye

    def key(self, z: torch.Tensor, frame: np.ndarray) -> torch.Tensor:
        """Memory key of one screen: the latent, plus the weighted thumbnail if the memory uses it.
        With an eye (V-JEPA 2) the latent is replaced by the eye's code."""
        if self.eye_cfg is not None:
            e = self.eye().encode(frame)[0].to(self.leaders.device, self.leaders.dtype)
            return torch.cat([self.eye_w * e, self.pix_w * thumb(frame[None])[0].to(e.device, e.dtype)])
        if not self.pix_w:
            return z
        return torch.cat([self.z_w * z.to(self.leaders.dtype), self.pix_w * thumb(frame[None])[0].to(z.device)])

    def latent(self, j: int) -> torch.Tensor:
        """The JEPA part of node j's leader (what the local planner aims at)."""
        if self.lat is not None:
            return self.lat[j]
        return self.leaders[j, : self.leaders.shape[1] - (360 if self.pix_w else 0)] / self.z_w

    def dist(self, A: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Key distance from z to each row of A. With lat_cap, the latent part of the distance is
        capped: on unseen screens the latent can jump far (heavy tail) while the thumbnail still
        matches, so a matching thumbnail wins; below the cap the latent still ranks candidates."""
        cap = getattr(self, "lat_cap", None)
        if cap is None or not self.pix_w or self.eye_cfg is not None:
            return (A - z).norm(dim=1)
        diff = A - z
        dl = diff[:, :-360].norm(dim=1).clamp(max=cap)
        return torch.sqrt(dl**2 + diff[:, -360:].norm(dim=1) ** 2)

    def _masked_dist(self, z: torch.Tensor, mask) -> torch.Tensor:
        d = self.dist(self.leaders, z)
        if mask is not None:
            d = torch.where(torch.as_tensor(mask, device=d.device), d, torch.full_like(d, float("inf")))
        return d

    def nearest(self, z: torch.Tensor, mask=None) -> tuple[int, float]:
        d = self._masked_dist(z, mask)
        j = int(d.argmin())
        return j, float(d[j])

    def near_set(self, z: torch.Tensor, radius: float = 2.5, kmin: int = 3, kmax: int = 10,
                 mask=None) -> np.ndarray:
        """Nodes near an embedding: all within `radius`, at least kmin, at most kmax (nearest first).
        Facing changes move the embedding about as much as a step, so a single
        nearest node can be one no walk ever enters (e.g. 'facing down' at a spawn point)."""
        d = self._masked_dist(z, mask)
        order = torch.argsort(d)[:kmax]
        keep = [int(j) for i, j in enumerate(order) if (i < kmin and torch.isfinite(d[j])) or d[j] <= radius]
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

    def extend_frames(self, wm: WorldModel, frames, actions, fades=None, probe=None,
                      r: float | None = None) -> int:
        """Online memory from play (pixels only): add the outdoor frames of one trajectory.

        frames [T+1, 144, 160], actions [T] (button index), fades [T] (door seen during step t).
        Each outdoor frame joins the nearest outdoor node within r (same key as the built memory,
        thumbnail included), else becomes a new outdoor node. Consecutive outdoor frames in
        different nodes add an edge with the button that was pressed (replay legs use it).
        Indoor frames (probe) and fades break the chain; they are not added (outdoor only for now).
        Returns the number of new nodes."""
        r = r if r is not None else self.info.get("radius", 1.0)
        frames = np.asarray(frames)
        T = len(actions)
        fades = np.zeros(T, bool) if fades is None else np.asarray(fades, bool)
        z = torch.cat([wm.encode(list(c)).float() for c in np.array_split(frames, max(1, len(frames) // 512))])
        indoor = np.zeros(len(frames), bool)
        if probe is not None:
            with torch.no_grad():
                indoor = (probe(z).squeeze(1) < 0).cpu().numpy()
            # inside/outside only changes at a door (fade): majority vote per fade-to-fade stretch,
            # so single frames the unstable encoder misreads (heavy tail) are not dropped
            cut = np.array([is_fade(f) for f in frames]) | np.concatenate([[False], fades])
            seg = np.cumsum(cut)
            for k in np.unique(seg):
                sel = seg == k
                indoor[sel] = indoor[sel].mean() > 0.5
        lat = z
        if self.eye_cfg is not None:
            z = torch.cat([self.eye_w * self.eye().encode(frames).to(z.device), self.pix_w * thumb(frames).to(z.device)], 1)
        elif self.pix_w:
            z = torch.cat([self.z_w * z, self.pix_w * thumb(frames).to(z.device)], 1)
        z = z.to(self.leaders.dtype)
        new_lat = []
        n0 = len(self.leaders)
        glob = torch.as_tensor(self.node_bld == -1, device=self.leaders.device)
        new = []
        ids = []
        for t in range(len(frames)):
            if indoor[t] or is_fade(frames[t]):
                ids.append(None)
                continue
            d = self.dist(self.leaders, z[t])
            d = torch.where(glob, d, torch.full_like(d, float("inf")))
            best, idx = float(d.min()), int(d.argmin())
            if new:
                dn = self.dist(torch.stack(new), z[t])
                if float(dn.min()) < best:
                    best, idx = float(dn.min()), n0 + int(dn.argmin())
            if best > r:
                new.append(z[t])
                new_lat.append(lat[t])
                idx = n0 + len(new) - 1
            ids.append(idx)
        assert len(ids) == len(frames)
        if new:
            self.leaders = torch.cat([self.leaders, torch.stack(new)])
            self.node_bld = np.concatenate([self.node_bld, np.full(len(new), -1)])
            if self.lat is not None:
                self.lat = torch.cat([self.lat, torch.stack(new_lat).to(self.lat.device, self.lat.dtype)])
        n = len(self.leaders)
        old = self.rev.tocoo()
        src, dst = list(old.col), list(old.row)  # rev stores (dst, src)
        for t in range(T):
            a, b = ids[t], ids[t + 1]
            if a is None or b is None or a == b or fades[t]:
                continue
            src.append(a), dst.append(b)
            self.out_action.setdefault((a, b), int(actions[t]))
            # outdoor steps can be walked back (a one-way ledge fails once and the check drops it):
            # one walk alone would give a chain that a single blocked press cuts in two
            src.append(b), dst.append(a)
            self.out_action.setdefault((b, a), OPPOSITE[int(actions[t])])
        e = np.unique(np.stack([src, dst], 1), axis=0)
        self.rev = coo_matrix((np.ones(len(e)), (e[:, 1], e[:, 0])), shape=(n, n)).tocsr()
        return n - n0

    def save(self, path: str | Path):
        torch.save(dict(leaders=self.leaders.cpu(), rev=self.rev, info=self.info, node_bld=self.node_bld,
                        bld_doors=self.bld_doors, warp_action=self.warp_action, edge_action=self.edge_action,
                        out_action=self.out_action, pix_w=self.pix_w, z_w=self.z_w, eye_cfg=self.eye_cfg,
                        eye_w=self.eye_w, lat=None if self.lat is None else self.lat.cpu()), path)

    @classmethod
    def load(cls, path: str | Path, device=None) -> "TopoMemory":
        import os
        device = device or os.environ.get("GBNAV_DEVICE", "cuda")
        blob = torch.load(path, map_location=device, weights_only=False)
        self = cls.__new__(cls)
        self.leaders, self.rev, self.info = blob["leaders"].to(device), blob["rev"], blob["info"]
        self.node_bld = blob.get("node_bld", np.full(len(self.leaders), -1))
        self.bld_doors = blob.get("bld_doors", {})
        self.warp_action = blob.get("warp_action", {})
        self.edge_action = blob.get("edge_action", {})
        self.out_action = blob.get("out_action", {})
        self.pix_w = blob.get("pix_w", 0.0)
        self.z_w = blob.get("z_w", 1.0)
        cap = os.environ.get("GBNAV_LAT_CAP")  # "0" turns the cap off
        cap = float(cap) if cap else blob.get("lat_cap", LAT_CAP)
        self.lat_cap = cap if cap else None
        self.eye_cfg, self.eye_w, self._eye = blob.get("eye_cfg"), blob.get("eye_w", 0.0), None
        self.lat = blob["lat"].to(device) if blob.get("lat") is not None else None
        return self


class TopoPlanner:
    """Long-range: follow the topological path, MPC to a sub-goal a few hops ahead."""

    def __init__(self, wm: WorldModel, mem: TopoMemory, local: JepaPlanner, lookahead: int = 3,
                 unknown: float = 2.0, pos_subgoals: bool = False, indoor_probe: str | None = None,
                 replay: bool = False, drop_edges: bool = False):
        self.wm, self.mem, self.local, self.k = wm, mem, local, lookahead
        self.pos_subgoals = pos_subgoals  # aim the local planner at the node's probe position
        self.replay = replay  # outdoors too: press the button recorded on the next memory edge (MPC if none)
        self._replayed, self._dead = None, set()
        self._not_here, self._here_thumb, self._still, self._last_here = set(), None, 0, None
        self._last_d = None  # dist-to-goal of the last chosen node (plausibility bound)
        self._blocked_here, self._last_act = set(), None  # buttons that did not move us on this tile
        self._pressed = collections.Counter()  # recorded-button presses per edge in this leg (loop breaker)
        self._expect, self._fails, self._rev = None, {}, None
        # drop an edge after 2 steps along it without progress (tried 2026-11-25: 1/8 vs 4/8, deletes good
        # edges because look-alike screens and facing changes often show no progress for one step)
        self.drop_edges = drop_edges
        self._P = None
        self.debug = False
        self.no_path = 0  # consecutive steps where memory has no path from here to the goal
        self.unknown = unknown  # farther than this from every node = screen not in memory
        self.name = f"topo-k{lookahead}{'p' if pos_subgoals else ''}+{local.name}"
        self._goal_id = None
        # door context (only with a memory from build_doors): which building we are in, from pixels
        self.doors = len(mem.bld_doors) > 0
        self.probe = None
        if self.doors:
            self.probe = load_indoor_probe(indoor_probe, mem.latent(0).shape[0], mem.leaders.device)
            self._glob = torch.as_tensor(mem.node_bld == -1, device=mem.leaders.device)
            self._node_bld = torch.as_tensor(mem.node_bld, device=mem.leaders.device)
            self.name += "+doors" + ("+replay" if replay else "")
        self.forget()

    def memory_changed(self):
        """Call after the memory grew (extend_frames): refresh cached masks and the goal's distances."""
        if self.doors:
            self._glob = torch.as_tensor(self.mem.node_bld == -1, device=self.mem.leaders.device)
            self._node_bld = torch.as_tensor(self.mem.node_bld, device=self.mem.leaders.device)
        self._goal_id, self._P = None, None

    def forget(self):
        """New episode: assume outdoors, no door seen yet."""
        self.inside = None  # None = outdoors, else set of building ids (empty = unknown building)
        self._last_out_z = None
        self._pend, self._pend_n, self._fade, self._last_hash = None, 0, False, None

    def reset(self):  # new leg: keeps the door context (Claude may call go_to from inside)
        self.local.reset()
        self._goal_id = None
        self.no_path = 0
        self._replayed, self._dead = None, set()  # last recorded-button press: (edge, thumbnail before)
        self._expect, self._fails, self._rev = None, {}, None  # edges that did not bring us closer
        self._not_here, self._here_thumb, self._still, self._last_here = set(), None, 0, None  # nodes ruled out as "here" on the current tile
        self._last_d = None  # dist-to-goal of the last chosen node (plausibility bound)
        self._blocked_here, self._last_act = set(), None  # buttons that did not move us on this tile
        self._pressed = collections.Counter()  # recorded-button presses per edge in this leg (loop breaker)

    def observe(self, frame: np.ndarray, fade: bool = False) -> None:
        """Track indoors / outdoors and the door we came through (pixels only). Called for every
        frame the agent sees, also for Claude's own button presses."""
        if not self.doors:
            return
        if fade:
            self._fade = True  # the step that led here showed a black screen (a door)
        h = hash(frame.tobytes())
        if h == self._last_hash:
            return
        self._last_hash = h
        if is_fade(frame):
            self._fade = True
            return
        z = self.wm.encode(frame)[0]
        with torch.no_grad():
            ind = bool(self.probe(z.float()[None])[0, 0] < 0)
        self._pend_n = self._pend_n + 1 if ind == self._pend else 1
        self._pend = ind
        sure = self._fade or self._pend_n >= 2  # a fade just before = a door: switch at once
        self._fade = False
        if self.inside is None:
            if not ind:
                self._last_out_z = self.mem.key(z, frame)
            elif sure:
                cand = set()
                if self._last_out_z is not None:
                    cand = set(self.mem.near_set(self._last_out_z, mask=self._glob).tolist())
                self.inside = {b for b, d in self.mem.bld_doors.items() if d & cand}
        elif not ind and sure:
            self.inside, self._last_out_z = None, self.mem.key(z, frame)

    def _mask(self):
        if not self.doors:
            return None
        if self.inside is None:
            return self._glob
        if not self.inside:  # indoors, building unknown (e.g. the episode started inside): any building
            return ~self._glob
        return torch.isin(self._node_bld, torch.tensor(sorted(self.inside), device=self._node_bld.device))

    def act(self, gb: GameBoy, goal: Goal) -> str:
        a = self._act(gb, goal)
        self._last_act = MOVE_ACTIONS.index(a) if a in MOVE_ACTIONS else None
        return a

    def _local(self, gb: GameBoy, frame: np.ndarray, goal: Goal) -> str:
        """Local JEPA planner, told which buttons already failed on this tile."""
        if getattr(self.local, "use_blocked", False):
            h = hash(frame.tobytes())
            self.local.blocked.update((h, b) for b in self._blocked_here)
        return self.local.act(gb, goal)

    def _act(self, gb: GameBoy, goal: Goal) -> str:
        if goal.z is None:
            goal.z = self.wm.encode(goal.frame)[0]
        frame = gb.frame()
        self.observe(frame, getattr(gb, "last_fade", False))
        gmask = self._glob if self.doors else None  # goals are outdoor places
        if self._goal_id is None:
            gk = self.mem.key(goal.z, goal.frame) if goal.frame is not None else goal.z
            if gk.shape[0] != self.mem.leaders.shape[1]:  # goal without a screen: latent part only
                gk = torch.cat([gk, self.mem.leaders[:, gk.shape[0]:].mean(0)])
            cap = getattr(self.mem, "lat_cap", None)
            self.mem.lat_cap = None  # first the plain key distance
            self._goal_known = self.mem.nearest(gk, mask=gmask)[1] <= GOAL_UNKNOWN
            goals = self.mem.near_set(gk, mask=gmask)
            gd = self.mem._masked_dist(gk, gmask)[torch.as_tensor(goals, device=self.mem.leaders.device)]
            goals = goals[(gd <= gd.min() + 1.0).cpu().numpy()]  # far "nearest" nodes are other places
            self.mem.lat_cap = cap
            self._goal_near = False
            # with the cap: if the goal's latent agrees with a node (plain distance small), keep the plain
            # choice; only when it is far off everywhere (unseen screen, heavy tail) the thumbnail decides
            if cap is not None and goal.frame is not None and float(gd.min()) > GOAL_TRUST:
                # capped latent: the thumbnail decides; goal nodes must show the same tile as the best
                pd = (self.mem.leaders[:, -360:] - gk[-360:]).norm(dim=1)
                if gmask is not None:
                    pd = torch.where(torch.as_tensor(gmask, device=pd.device), pd, torch.full_like(pd, float("inf")))
                best = float(pd.min())
                self._goal_known = best <= SAME_TILE * self.mem.pix_w
                self._goal_near = False  # goal tile itself never walked: stand-in node + last steps by eye
                gp = pd[torch.as_tensor(goals, device=pd.device)]
                goals = goals[(gp <= best + SAME_TILE * self.mem.pix_w).cpu().numpy()]
                if not len(goals):
                    goals = np.array([int(pd.argmin())])
                if not self._goal_known:
                    # goal tile never walked: look for a walked tile a few steps away, i.e. a node whose
                    # screen is the goal screen shifted by whole tiles; go there, the local planner
                    # does the last steps
                    sd, shift = shifted_thumb_dist(self.mem.leaders[:, -360:] / self.mem.pix_w, gk[-360:] / self.mem.pix_w)
                    if gmask is not None:
                        sd = torch.where(torch.as_tensor(gmask, device=sd.device), sd, torch.full_like(sd, float("inf")))
                    near = torch.nonzero(sd <= SAME_TILE).flatten()
                    if len(near):
                        m = int(shift[near].min())  # the nearest tiles that match
                        goals = near[shift[near] == m].cpu().numpy()
                        self._goal_known = self._goal_near = True
            self._rev = self.mem.rev.copy()
            self._goals = goals
            self._dist = dijkstra(self._rev, indices=goals, min_only=True)  # dist to nearest goal node
            self._fwd = self._rev.T.tocsr()
            self._goal_id = id(goal)
        z0 = self.mem.key(self.wm.encode(frame)[0], frame)
        mask = self._mask()
        if (not self._goal_known or (mask is not None and not bool(mask.any()))
                or self.mem.nearest(z0, mask=mask)[1] > self.unknown):
            self.no_path = 0
            return self.local.act(gb, goal)  # unknown territory: no map to follow, plan locally
        h = thumb(frame[None])[0]  # not a hash: animated tiles change pixels while standing still
        if self._here_thumb is None or (h - self._here_thumb).norm() >= SAME_TILE:
            self._not_here, self._here_thumb, self._still = set(), h, 0  # moved to another tile
            self._blocked_here = set()
        else:
            self._still += 1
            if self._last_act is not None:
                self._blocked_here.add(self._last_act)  # pressed on this tile and did not move (wall, item, NPC)
        if self._replayed is not None and (self._replayed[1] - h).norm() < SAME_TILE:
            # the recorded button we pressed did not move us. Either we are not at that edge's start
            # node (look-alike screens: rule it out while we stand on this tile), or we are and the
            # way is blocked (an item or NPC not in the recordings: drop the edge for this leg)
            u, v = self._replayed[0]
            if u == self.mem.nearest(z0, mask=mask)[0]:
                self._rev[v, u] = 0
                self._rev.eliminate_zeros()
                self._dist = dijkstra(self._rev, indices=self._goals, min_only=True)
                self._fwd = self._rev.T.tocsr()
                self._last_d = None
            else:
                self._not_here.add(u)
        elif self._still >= STUCK and self._last_here is not None:
            self._not_here.add(self._last_here)  # planned moves from that node keep hitting a wall
            self._still = 0
        self._replayed = None
        if getattr(self, "_goal_near", False) and goal.frame is not None:
            # last steps by eye (only for a goal tile that was never walked: on repetitive ground,
            # e.g. Route 22, a screen 4 tiles off can look like the goal shifted by 2): the screen is the goal screen shifted by a tile or two, so the goal
            # lies that way (pixels only; the latent of an unseen goal screen can be far off)
            if getattr(self, "_goal_thumb_id", None) != id(goal):
                self._goal_thumb, self._goal_thumb_id = thumb(goal.frame[None])[0].to(h.device), id(goal)
            d, dy, dx = goal_shift(h, self._goal_thumb)
            if d <= SAME_TILE and (dy or dx):
                order = sorted([(abs(dy), 1 if dy > 0 else 0), (abs(dx), 3 if dx > 0 else 2)], reverse=True)
                for n, b in order:
                    if n and b not in self._blocked_here:
                        self._last_here = None
                        return MOVE_ACTIONS[b]
        cand = self.mem.near_set(z0, kmax=5, mask=mask)
        if getattr(self.mem, "lat_cap", None) is not None and self.mem.pix_w:
            # capped latent: neighbouring tiles are inside the radius too; keep the same tile only
            pd = (self.mem.leaders[torch.as_tensor(cand, device=self.mem.leaders.device), -360:] - z0[-360:]).norm(dim=1)
            cand = cand[(pd <= pd.min() + SAME_TILE * self.mem.pix_w).cpu().numpy()]
        if self._not_here:
            cand = np.array([c for c in cand if int(c) not in self._not_here], dtype=np.int64)
            if len(cand) == 0:
                self.no_path = 0
                return self._local(gb, frame, goal)
        if self._last_d is not None:  # one step can bring us at most one hop closer: a big jump is a look-alike
            ok = cand[self._dist[cand] >= self._last_d - MAX_JUMP]
            cand = ok if len(ok) else cand
        here = int(cand[np.argmin(self._dist[cand])])  # nearby node with the shortest path
        self._last_here = here
        self._last_d = self._dist[here] if np.isfinite(self._dist[here]) else None
        if self.drop_edges and self._expect is not None:  # did the last step along an edge bring us closer?
            (u, v), d0 = self._expect
            if not self._dist[here] < d0:
                self._fails[(u, v)] = self._fails.get((u, v), 0) + 1
                if self._fails[(u, v)] >= 2:  # this edge does not work from here (look-alike screens): drop it
                    self._rev[v, u] = 0
                    self._rev.eliminate_zeros()
                    self._dist = dijkstra(self._rev, indices=self._goals, min_only=True)
                    self._fwd = self._rev.T.tocsr()
                    here = int(cand[np.argmin(self._dist[cand])])
            self._expect = None
        self.no_path = 0 if np.isfinite(self._dist[here]) else self.no_path + 1
        # walk k hops greedily downhill in dist-to-goal along forward edges
        node = here
        fwd = self._fwd
        nbrs = fwd.indices[fwd.indptr[here] : fwd.indptr[here + 1]]
        if len(nbrs) and np.isfinite(self._dist[here]):
            first = int(nbrs[np.argmin(self._dist[nbrs])])
            closer = self._dist[first] < self._dist[here]
            if closer:
                self._expect = ((here, first), self._dist[here])
            btn = None
            if closer and (here, first) in self.mem.warp_action:
                btn = self.mem.warp_action[(here, first)]  # door / stairs: the recorded button
            elif self.inside is not None and closer and (here, first) in self.mem.edge_action:
                btn = self.mem.edge_action[(here, first)]  # small rooms: follow recorded buttons
            elif self.replay and closer and (here, first) in self.mem.out_action:
                btn = self.mem.out_action[(here, first)]  # replay legs: the recorded button outdoors too
            if btn is not None and self._pressed[(here, first)] >= MAX_PRESS:
                # pressed this edge again and again: we are going round in a loop (look-alike nodes
                # whose recorded buttons point at each other). Drop it for this leg and plan again.
                self._rev[first, here] = 0
                self._rev.eliminate_zeros()
                self._dist = dijkstra(self._rev, indices=self._goals, min_only=True)
                self._fwd = self._rev.T.tocsr()
                self._last_d = None
                return self._act(gb, goal)
            if btn is not None and btn not in self._blocked_here:
                self._pressed[(here, first)] += 1
                self._replayed = ((here, first), h)
                return MOVE_ACTIONS[btn]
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
            sub = Goal(frame=None, gx=goal.gx, gy=goal.gy, z=self.mem.latent(node))
            if self.pos_subgoals:
                if self._P is None:
                    with torch.no_grad():
                        self._P = torch.cat([self.wm.position(c) for c in self.mem.leaders.split(4096)]).cpu().numpy()
                x, y = np.round(self._P[node]).astype(int)
                sub = Goal(frame=None, gx=int(x), gy=int(y), z=None)
        if self.debug:
            print("   here", here, self._dist[here], "sub", node, None if sub.z is not None and sub.frame is None and not self.pos_subgoals else (sub.gx, sub.gy))
        return self._local(gb, frame, sub)
