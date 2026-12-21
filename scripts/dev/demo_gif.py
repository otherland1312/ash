"""Side-by-side GIF: JEPA navigator vs. BFS baseline on one route leg.

Output stays in runs/ (git-ignored). It contains game imagery: do not publish it.

    uv run python scripts/demo_gif.py --start 0 --goal 12      # Pallet Town -> Viridian City
    uv run python scripts/demo_gif.py --start 12 --goal 0      # back south (ledges)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from gb_nav_jepa.emu import GameBoy
from gb_nav_jepa.planner import BfsNavigator, Goal, JepaPlanner, global_pos
from gb_nav_jepa.topo import TopoMemory, TopoPlanner
from gb_nav_jepa.wm import WorldModel


def run(gb, nav, state, goal, budget):
    gb.load(state)
    gb.pyboy.tick(1, True, False)
    nav.reset()
    frames = [gb.frame_rgb()]
    for t in range(budget):
        p = global_pos(gb)
        if p and abs(p[0] - goal.gx) + abs(p[1] - goal.gy) <= 1:
            return frames, t, True
        gb.pyboy.memory[0xD0DB] = 0xFF
        gb.step("b" if gb.state().text_open else nav.act(gb, goal))
        frames.append(gb.frame_rgb())
    return frames, budget, False


def panel(img, title, sub):
    im = Image.fromarray(img).resize((320, 288), Image.NEAREST)
    out = Image.new("RGB", (320, 288 + 36), "white")
    out.paste(im, (0, 36))
    d = ImageDraw.Draw(out)
    d.text((6, 4), title, fill="black")
    d.text((6, 19), sub, fill="black")
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--ckpt", default="runs/jepa_v2/latest.pt")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--goal", type=int, default=12)
    ap.add_argument("--budget", type=int, default=250)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    r = np.load("states/route_north.npz", allow_pickle=True)
    states = [np.asarray(s, dtype=np.uint8).tobytes() for s in r["states"]]
    pos, gframes = r["pos"], r["frames"]
    wm = WorldModel.load(args.ckpt)
    mem = TopoMemory.load(args.ckpt.replace("latest.pt", "topo_r1.pt"))
    jepa = TopoPlanner(wm, mem, JepaPlanner(wm, 4, "latent", novelty=8, blocked=True), lookahead=5)
    gb = GameBoy(args.rom)
    goal = Goal(frame=gframes[args.goal], gx=int(pos[args.goal][0]), gy=int(pos[args.goal][1]))
    fj, tj, okj = run(gb, jepa, states[args.start], goal, args.budget)
    goal.z = None
    fb, tb, okb = run(gb, BfsNavigator(), states[args.start], goal, args.budget)
    gb.close()
    gthumb = np.array(Image.fromarray(np.stack([gframes[args.goal]] * 3, -1)).resize((160, 144)))
    n = max(len(fj), len(fb))
    video = []
    for i in range(n):
        a = fj[min(i, len(fj) - 1)]
        b = fb[min(i, len(fb) - 1)]
        sa = f"step {min(i, tj)}" + (" - reached" if okj and i >= tj else "")
        sb = f"step {min(i, tb)}" + (" - reached" if okb and i >= tb else "")
        row = np.concatenate([panel(a, "JEPA world model (pixels only)", sa), np.full((324, 8, 3), 255, np.uint8),
                              panel(b, "Hand-written BFS (map + RAM)", sb)], 1)
        goalcol = np.full((324, 176, 3), 255, np.uint8)
        goalcol[36 + 8 : 36 + 8 + 144, 8:168] = gthumb
        g = Image.fromarray(goalcol)
        ImageDraw.Draw(g).text((8, 12), "goal screenshot", fill="black")
        video.append(np.concatenate([row, np.array(g)], 1))
    out = Path(args.out or f"runs/demo/route_{args.start}_to_{args.goal}.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    video += [video[-1]] * 15
    imageio.mimsave(out, video, duration=0.12, loop=0)
    print(f"JEPA {tj} steps ({'ok' if okj else 'fail'}), BFS {tb} steps ({'ok' if okb else 'fail'}) -> {out}")


if __name__ == "__main__":
    main()
