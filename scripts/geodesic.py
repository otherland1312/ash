"""True walking distances between test positions (evaluation only, uses RAM).

Builds a directed tile graph from every recorded transition (global (x, y) ->
next global (x, y)), so ledges count one way only, then runs BFS from every
test position. Unreached pairs get -1.

    uv run python scripts/geodesic.py --data data/nav_v2 --testset states/testset.npz
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import deque
from pathlib import Path

import numpy as np

from gb_nav_jepa.data import global_xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nav_v2")
    ap.add_argument("--testset", default="states/testset.npz")
    ap.add_argument("--route", default="states/route_north.npz")
    args = ap.parse_args()
    meta = json.loads((Path(args.data) / "meta.json").read_text())
    f = meta["ram_fields"]
    im, ix, iy = f.index("map_id"), f.index("x"), f.index("y")
    adj: dict[tuple[int, int], set] = {}
    for p in sorted(glob.glob(f"{args.data}/ep_*.npz")):
        r = np.load(p)["ram"]
        gx, gy, ok = global_xy(r[:, im], r[:, ix], r[:, iy])
        for t in range(len(r) - 1):
            if ok[t] and ok[t + 1]:
                a, b = (int(gx[t]), int(gy[t])), (int(gx[t + 1]), int(gy[t + 1]))
                # one step moves 1 tile (a ledge jump 2); a larger jump is a stale position at a warp
                # (RAM shows the new map with the old x, y for a few frames)
                if a != b and abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 2:
                    adj.setdefault(a, set()).add(b)
    print(f"tile graph: {len(adj)} tiles with outgoing moves, {sum(map(len, adj.values()))} directed edges")

    for path in (args.testset, args.route):
        pos = [tuple(int(v) for v in p) for p in np.load(path, allow_pickle=True)["pos"]]
        n = len(pos)
        D = np.full((n, n), -1, np.int32)
        for i, s in enumerate(pos):
            dist = {s: 0}
            q = deque([s])
            while q:
                u = q.popleft()
                for v in adj.get(u, ()):
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        q.append(v)
            for j, g in enumerate(pos):
                # success tolerance is 1 tile, so the distance to the nearest tile within 1 counts
                near = [dist[c] for c in [g, (g[0] + 1, g[1]), (g[0] - 1, g[1]), (g[0], g[1] + 1), (g[0], g[1] - 1)]
                        if c in dist]
                D[i, j] = min(near) if near else -1
        out = path.replace(".npz", "_geo.npy")
        np.save(out, D)
        man = np.abs(np.array(pos)[:, None] - np.array(pos)[None]).sum(-1)
        sel = (D > 0) & (man > 0)
        print(f"{out}: {(D < 0).sum()} unreached pairs; geodesic/Manhattan median {np.median(D[sel] / man[sel]):.2f}, "
              f"max {np.max(D[sel] / man[sel]):.1f}")


if __name__ == "__main__":
    main()
