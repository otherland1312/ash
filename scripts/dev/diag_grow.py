"""Diagnose grown memory in north Pewter: node purity, goal match, path from start (RAM for scoring only)."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_explore as E  # noqa: E402
from eval_nav import make_navs  # noqa: E402

from gb_nav_jepa.emu import GameBoy  # noqa: E402

ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/jepa_v8/latest.pt"
topo = sys.argv[2] if len(sys.argv) > 2 else "runs/jepa_v8/topo_r1_doors_pix0.5.pt"
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
gb = GameBoy("roms/red.gb")
goals = E.goal_frames(gb)
nav = make_navs(["topodr-k5+jepa-latent-n2-b"], ckpt, 4, topo=topo)[0]
mem = nav.mem
n0 = len(mem.leaders)
fr, ac, fd = E.explore_frontier(gb, steps, visit=len(sys.argv) > 4)
pos = E.explore_frontier.pos
tiles = {(m, x, y) for m, x, y in pos}
print(sorted({p for p in tiles if p[0]==2 and p[2]<10}))
print(f"explore {steps}: {len(tiles)} distinct tiles, {sum(1 for p in tiles if p[0]==2 and p[2]<10)} north-Pewter tiles")
# assign every frame like extend_frames does, recording node ids
added = mem.extend_frames(nav.wm, fr, ac, fd, probe=nav.probe)
nav.memory_changed()
keys = torch.cat([mem.key(nav.wm.encode(f)[0], f)[None] for f in fr])
glob = torch.as_tensor(mem.node_bld == -1, device=mem.leaders.device)
nid = np.array([int(mem._masked_dist(k.to(mem.leaders.dtype), glob).argmin()) for k in keys])
node_tiles = defaultdict(Counter)
for i, p in zip(nid, pos):
    node_tiles[int(i)][tuple(p)] += 1
newn = [k for k in node_tiles if k >= n0]
oldn = [k for k in node_tiles if k < n0]
imp = [1 - c.most_common(1)[0][1] / sum(c.values()) for c in node_tiles.values()]
print(f"+{added} new nodes; frames went to {len(newn)} new / {len(oldn)} old nodes; mean impurity {np.mean(imp):.2f}")
multi = sorted(node_tiles.items(), key=lambda kv: -len(kv[1]))[:5]
for k, c in multi:
    print(f"  node {k} ({'new' if k>=n0 else 'old'}): {len(c)} tiles e.g. {c.most_common(4)}")
# frames in north Pewter matched to OLD nodes (false shortcuts)
np_old = sum(1 for i, p in zip(nid, pos) if p[0] == 2 and p[2] < 10 and i < n0)
np_all = sum(1 for p in pos if p[0] == 2 and p[2] < 10)
print(f"north-Pewter frames on old (recorded) nodes: {np_old}/{np_all}")
# start node
gb.load_file(f"states/{E.START}.state")
f0 = gb.frame()
k0 = mem.key(nav.wm.encode(f0)[0], f0)
s = int(mem._masked_dist(k0, glob).argmin())
print(f"start node {s}, its tiles {node_tiles.get(s, Counter()).most_common(3)}")
rev = mem.rev
fwd = rev.T.tocsr()
for (lx, ly), g in zip(E.TARGETS, goals):
    gk = mem.key(nav.wm.encode(g.frame)[0], g.frame)
    d = mem._masked_dist(gk, glob)
    gi = int(d.argmin())
    dist = dijkstra(fwd, indices=[s], min_only=True)[gi]
    t = node_tiles.get(gi, Counter()).most_common(2)
    print(f"goal ({lx},{ly}) gmap {g.gx},{g.gy}: nearest node {gi} ({'new' if gi>=n0 else 'old'}) d={float(d.min()):.2f} "
          f"tiles {t} | hops from start {dist}")
print("--- per goal tile")
for (lx, ly), g in zip(E.TARGETS, goals):
    gk = mem.key(nav.wm.encode(g.frame)[0], g.frame)
    at = [i for i, p in enumerate(pos) if tuple(p) == (2, lx, ly)]
    near = [i for i, p in enumerate(pos) if p[0] == 2 and abs(p[1]-lx)+abs(p[2]-ly) <= 1]
    if not at:
        print(f"goal ({lx},{ly}): tile never visited ({len(near)} frames within 1 tile)")
        continue
    dk = mem.dist(keys[at].to(gk.dtype), gk)
    zg, zf = nav.wm.encode(g.frame)[0].float(), nav.wm.encode(fr[at[0]])[0].float()
    from gb_nav_jepa.topo import thumb
    th = float((thumb(g.frame[None])[0] - thumb(fr[at[0]][None])[0]).norm())
    print(f"goal ({lx},{ly}): visited {len(at)}x, key dist goal->those frames {dk.min():.2f}..{dk.max():.2f}; "
          f"latent dist {float((zg-zf).norm()):.2f}, thumb dist {th:.2f}; their nodes {[int(nid[i]) for i in at]}")
print("--- goal (28,6) vs node of its frame")
g = goals[1]; gk = mem.key(nav.wm.encode(g.frame)[0], g.frame)
at = [i for i, p in enumerate(pos) if tuple(p) == (2, 28, 6)]
for i in at:
    k = keys[i].to(mem.leaders.dtype); j = int(nid[i])
    L = mem.leaders[j]
    print(f"frame {i}: node {j} bld {mem.node_bld[j]} | frame->node lat {float((k[:-360]-L[:-360]).norm()):.2f} pix {float((k[-360:]-L[-360:]).norm()):.2f}"
          f" | goal->node lat {float((gk[:-360]-L[:-360]).norm()):.2f} pix {float((gk[-360:]-L[-360:]).norm()):.2f} capped {float(mem.dist(L[None], gk)[0]):.2f}")
    # all nodes with thumb within 0.5 (pix part) of goal
    pd = (mem.leaders[:, -360:] - gk[-360:]).norm(dim=1)
    close = torch.nonzero(pd < 0.5).flatten().tolist()
    print("nodes with matching thumbnail:", [(c, int(mem.node_bld[c]), round(float(pd[c]),2)) for c in close][:10])
from gb_nav_jepa.topo import is_fade
z = torch.cat([nav.wm.encode(list(c)).float() for c in np.array_split(fr, max(1, len(fr) // 512))])
ind = (nav.probe(z).squeeze(1) < 0).cpu().numpy()
north = [i for i, p in enumerate(pos) if p[0] == 2 and p[2] < 10]
outd = [i for i, p in enumerate(pos) if p[0] in (2, 13)]
print(f"probe says indoor: north Pewter {ind[north].sum()}/{len(north)}, all outdoor frames {ind[outd].sum()}/{len(outd)}; "
      f"fade-looking north {sum(is_fade(fr[i]) for i in north)}")
n8 = [i for i in north if pos[i][2] < 8]
print("y<8 frames:", [(tuple(pos[i][1:]), 'IN' if ind[i] else ('new' if nid[i] >= n0 else 'old')) for i in n8])
