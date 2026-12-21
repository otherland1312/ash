"""Indoor / outdoor probe on world-model embeddings (for the door-context memory).

Labels from RAM (outdoor = a map with a global offset, the forest included), used on pixels only,
like the position probe. Fade frames (black / half-faded) are left out.
    uv run python scripts/train_indoor_probe.py runs/jepa_v7/indoor_probe.pt runs/jepa_v7/latest.pt
"""
import numpy as np, glob, torch, sys
from gb_nav_jepa.data import MAP_OFFSETS
from gb_nav_jepa.wm import load_world_model
wm = load_world_model(sys.argv[2] if len(sys.argv) > 2 else "runs/jepa_v7/latest.pt"); dev = wm.device
fs = sorted(glob.glob("data/nav_v5/ep_*.npz"))[::2]
Z, Y, E, M = [], [], [], []
for i, p in enumerate(fs):
    d = np.load(p); m = d["ram"][:, 0]; fr = d["frames"]; f = fr.reshape(len(m), -1).astype(np.float32)
    ok = (f.std(1) >= 40) & (f.mean(1) >= 50)
    Z.append(wm.encode(list(fr[ok])).float()); Y.append(np.array([int(x) in MAP_OFFSETS for x in m[ok]])); E.append(np.full(ok.sum(), i)); M.append(m[ok])
Z = torch.cat(Z); Y = torch.tensor(np.concatenate(Y), device=dev).float(); E = np.concatenate(E); M = np.concatenate(M)
rng = np.random.default_rng(0); split = rng.random(E.max() + 1) < 0.8; trm = split[E]
tr = torch.tensor(trm, device=dev); te = ~tr
torch.manual_seed(0)
clf = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)).to(dev)
opt = torch.optim.Adam(clf.parameters(), 1e-3)
w = torch.ones_like(Y[tr])
Ztr, Ytr = Z[tr], Y[tr]
for ep in range(30):
    perm = torch.randperm(len(Ytr), device=dev)
    for s in range(0, len(perm), 1024):
        b = perm[s:s + 1024]
        opt.zero_grad(); l = (torch.nn.functional.binary_cross_entropy_with_logits(clf(Ztr[b]).squeeze(1), Ytr[b], reduction="none") * w[b]).mean(); l.backward(); opt.step()
with torch.no_grad():
    pr = clf(Z[te]).squeeze(1) > 0; y = Y[te] > 0
print("test acc", round((pr == y).float().mean().item(), 4), "indoor called outdoor", (~y & pr).sum().item(), "of", (~y).sum().item(), "| outdoor called indoor", (y & ~pr).sum().item(), "of", y.sum().item())
import collections
with torch.no_grad():
    ptr = clf(Z[tr]).squeeze(1) > 0; ytr = Y[tr] > 0
Mtr = M[trm]; wr = (ptr != ytr).cpu().numpy()
print("TRAIN errors by map", collections.Counter(hex(int(x)) for x in Mtr[wr]).most_common(5), "train forest frames", int((Mtr == 0x33).sum()))
Mte = M[~trm]; wrong = (pr != y).cpu().numpy()
print("errors by map", collections.Counter(hex(int(x)) for x in Mte[wrong]).most_common(8))
print("frames by map", collections.Counter(hex(int(x)) for x in Mte).most_common(12))
if len(sys.argv) > 1: torch.save(clf.state_dict(), sys.argv[1]); print("saved", sys.argv[1])
