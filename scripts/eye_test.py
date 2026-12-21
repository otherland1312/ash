"""Eye test: does an encoder give the same place the same fingerprint, also on screens it never saw?

Frames with known tiles (RAM labels, scoring only):
  new    north Pewter City, y < 10: in no recording (random walks started there)
  known  Route 2 and the Viridian Forest gate area from data/nav_v5 (recorded, trained on)
For each frame, the nearest neighbour among frames from other moments (other episode, or more
than 30 steps apart) is looked up in the encoder's space. Scores: neighbour on the same tile,
within 1 tile. Scale-free, so encoders of different sizes compare fairly.

    uv run python scripts/eye_test.py dump --out /tmp/eye.npz
    uv run python scripts/eye_test.py embed --data /tmp/eye.npz --enc v8 runs/jepa_v8/latest.pt
    uv run python scripts/eye_test.py score --data /tmp/eye.npz
(V-JEPA 2 embeddings: see scripts/eye_vjepa.py.)
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def dump(args):
    import eval_explore as E

    from gb_nav_jepa.emu import GameBoy

    from eval_nav import run_leg

    from gb_nav_jepa.emu import MOVE_ACTIONS
    from gb_nav_jepa.planner import BfsNavigator, Goal, MAP_OFFSETS

    gb = GameBoy(args.rom)
    ox, oy = MAP_OFFSETS[2]
    N = dict(frames=[], map=[], x=[], y=[], ep=[], t=[])
    G = dict(frames=[], map=[], x=[], y=[], ep=[], t=[])  # goal-style: screenshot after waiting 120 frames
    rng = np.random.default_rng(1)
    for k in range(args.walks):  # sticky random walks started in north Pewter (BFS gets there: setup)
        lx, ly = E.TARGETS[k % len(E.TARGETS)]
        gb.load_file(f"states/{E.START}.state")
        assert run_leg(gb, BfsNavigator(), Goal(None, lx + ox, ly + oy), 300, 0)["success"]
        a, left = 0, 0
        for t in range(args.steps):
            gb.pyboy.memory[0xD0DB] = 0xFF
            if gb.state().text_open:
                gb.step("b")
                continue
            if left == 0:
                a, left = int(rng.integers(4)), int(rng.integers(1, 6))
            gb.step(MOVE_ACTIONS[a])
            left -= 1
            s = gb.state()
            if s.map_id == 2 and s.y < 10 and not gb.last_fade:
                N["frames"].append(gb.frame()), N["map"].append(2), N["x"].append(s.x), N["y"].append(s.y)
                N["ep"].append(1000 + k), N["t"].append(t)
                if t % 15 == 0:
                    gb.pyboy.tick(120, True, False)
                    G["frames"].append(gb.frame()), G["map"].append(2), G["x"].append(s.x), G["y"].append(s.y)
                    G["ep"].append(2000 + k), G["t"].append(t)
    new = {k: np.array(v) for k, v in N.items()}
    goal = {k: np.array(v) for k, v in G.items()}
    f = json.loads(Path("data/nav_v5/meta.json").read_text())["ram_fields"]
    im, ix, iy = f.index("map_id"), f.index("x"), f.index("y")
    rng = np.random.default_rng(0)
    files = sorted(glob.glob("data/nav_v5/ep_*.npz"))  # all recorded areas
    K = dict(frames=[], map=[], x=[], y=[], ep=[], t=[])
    for k, p in enumerate(rng.choice(files, 200, replace=False)):
        d = np.load(p)
        ram = d["ram"]
        sel = np.arange(0, len(ram), 3)
        K["frames"].append(d["frames"][sel]), K["map"].append(ram[sel, im]), K["x"].append(ram[sel, ix])
        K["y"].append(ram[sel, iy]), K["ep"].append(np.full(len(sel), k + 1)), K["t"].append(sel)
    known = {k: np.concatenate(v) for k, v in K.items()}
    out = {}
    for name, s in (("new", new), ("known", known), ("goal", goal)):
        for k, v in s.items():
            out[f"{name}_{k}"] = v
    np.savez_compressed(args.out, **out)
    print(f"new: {len(new['frames'])} frames on {len({(a, b) for a, b in zip(new['x'], new['y'])})} tiles | "
          f"known: {len(known['frames'])} frames on {len({(a, b) for a, b in zip(known['x'], known['y'])})} tiles"
          f" -> {args.out}")


def embed(args):
    import torch

    from gb_nav_jepa.topo import thumb
    from gb_nav_jepa.wm import load_world_model

    d = np.load(args.data)
    out = Path(args.data).with_suffix(f".{args.enc}.npz")
    res = {}
    if args.ckpt == "thumb":
        for s in ("new", "known", "goal"):
            res[s] = thumb(d[f"{s}_frames"]).numpy()
    else:
        wm = load_world_model(args.ckpt)
        for s in ("new", "known", "goal"):
            f = d[f"{s}_frames"]
            res[s] = torch.cat([wm.encode(list(c)).float().cpu() for c in np.array_split(f, max(1, len(f) // 512))]).numpy()
    np.savez_compressed(out, **res)
    print(args.enc, {k: v.shape for k, v in res.items()}, "->", out)


def score(args):
    """new / known: nearest neighbour among frames of the same set from other moments.
    mixed: new frames searched among new (other moments) + all known frames: like a memory that
    grew into a new area; "-> known" = matched a recorded place elsewhere (a false shortcut).
    goal: goal-style screenshots (taken after waiting) searched among the new walk frames."""
    import torch

    d = np.load(args.data)
    stem = Path(args.data).with_suffix("")

    def labels(s):
        return [torch.from_numpy(d[f"{s}_{k}"].astype(np.int64)).cuda() for k in ("map", "x", "y", "ep", "t")]

    def nn_dist(zq, zk, Lq, Lk, same_set):
        D = torch.cdist(zq, zk)
        if same_set:
            ep, t = Lq[3], Lq[4]
            D[~((ep[:, None] != ep[None]) | ((t[:, None] - t[None]).abs() > 30))] = float("inf")
        nn = D.argmin(1)
        tile = (Lq[0] != Lk[0][nn]) * 1000 + (Lq[1] - Lk[1][nn]).abs() + (Lq[2] - Lk[2][nn]).abs()
        return tile, nn

    hdr = ["new =", "new <=1", "known =", "known <=1", "mixed =", "-> known", "goal =", "goal <=1"]
    print(f"{'encoder':10s} " + " ".join(f"{h:>9s}" for h in hdr))
    for p in sorted(glob.glob(f"{stem}.*.npz")):
        enc = p[len(str(stem)) + 1 : -4]
        e = {k: torch.from_numpy(v).float().cuda() for k, v in np.load(p).items()}
        Ln, Lk, Lg = labels("new"), labels("known"), labels("goal")
        tn, _ = nn_dist(e["new"], e["new"], Ln, Ln, True)
        tk, _ = nn_dist(e["known"], e["known"], Lk, Lk, True)
        # mixed: new among new(other moments) + known
        Dn = torch.cdist(e["new"], e["new"])
        ep, t = Ln[3], Ln[4]
        Dn[~((ep[:, None] != ep[None]) | ((t[:, None] - t[None]).abs() > 30))] = float("inf")
        Dk = torch.cdist(e["new"], e["known"])
        to_known = Dk.min(1).values < Dn.min(1).values
        nnn = Dn.argmin(1)
        mixed_ok = (~to_known) & ((Ln[1] - Ln[1][nnn]).abs() + (Ln[2] - Ln[2][nnn]).abs() == 0)
        tg, _ = nn_dist(e["goal"], e["new"], Lg, Ln, False)
        row = [(tn == 0), (tn <= 1), (tk == 0), (tk <= 1), mixed_ok, to_known, (tg == 0), (tg <= 1)]
        print(f"{enc:10s} " + " ".join(f"{float(r.float().mean()):9.0%}" for r in row))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("dump")
    a.add_argument("--rom", default="roms/red.gb")
    a.add_argument("--walks", type=int, default=24)
    a.add_argument("--steps", type=int, default=150)
    a.add_argument("--out", required=True)
    b = sub.add_parser("embed")
    b.add_argument("--data", required=True)
    b.add_argument("--enc", required=True)
    b.add_argument("ckpt", help="world-model checkpoint, or 'thumb' for the 8x8 thumbnail")
    c = sub.add_parser("score")
    c.add_argument("--data", required=True)
    args = ap.parse_args()
    {"dump": dump, "embed": embed, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
