"""Load recorded episodes as EB-JEPA-style training windows.

Each sample matches examples/ac_video_jepa in eb_jepa:
  x    float32 [C=1, T, H, W]  frames in [0, 1], downscaled by `scale`
  a    float32 [A, T]          one-hot action taken after frame t
  loc  float32 [2, T]          global (x, y) tile position (privileged, probe only)
  map  int64   [T]             map id (privileged)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Global frame with Route 1 as origin. Offsets in tiles: global = local + offset.
# Pallet Town lies south of Route 1 (same x), Viridian City north of it.
# Checked against recorded map transitions by `check_offsets`.
MAP_OFFSETS = {
    0x0C: (0, 0),  # route_1 (10 x 18 blocks = 20 x 36 tiles)
    0x00: (0, 36),  # pallet_town
    0x01: (-10, -36),  # viridian_city
    0x21: (-50, -28),  # route_22, west of Viridian (measured from recorded crossings)
    0x0D: (0, -108),  # route_2, north of Viridian (scripts/make_forest_states.py crossings)
    0x02: (-10, -144),  # pewter_city, north of route_2 (same)
    0x33: (100, -200),  # viridian_forest: reached only through gate buildings, own disjoint block
}


def global_xy(map_id: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (gx, gy, valid). Maps without an offset (houses, lab) are invalid."""
    gx = np.zeros_like(x, dtype=np.float32)
    gy = np.zeros_like(y, dtype=np.float32)
    valid = np.zeros_like(x, dtype=bool)
    for m, (ox, oy) in MAP_OFFSETS.items():
        sel = map_id == m
        gx[sel], gy[sel], valid[sel] = x[sel] + ox, y[sel] + oy, True
    return gx, gy, valid


def check_offsets(root: str | Path) -> dict:
    """At every outdoor map change, the global position must move by one tile."""
    meta = json.loads((Path(root) / "meta.json").read_text())
    f = meta["ram_fields"]
    im, ix, iy = f.index("map_id"), f.index("x"), f.index("y")
    jumps: dict[tuple[int, int], list] = {}
    for p in sorted(Path(root).glob("ep_*.npz")):
        r = np.load(p)["ram"]
        gx, gy, ok = global_xy(r[:, im], r[:, ix], r[:, iy])
        for t in np.nonzero(r[1:, im] != r[:-1, im])[0]:
            if ok[t] and ok[t + 1]:
                d = (int(gx[t + 1] - gx[t]), int(gy[t + 1] - gy[t]))
                jumps.setdefault((int(r[t, im]), int(r[t + 1, im])), []).append(d)
    return {k: {str(d): v.count(d) for d in set(v)} for k, v in jumps.items()}


class EpisodeWindows(Dataset):
    def __init__(self, root: str | Path, T: int = 17, scale: int = 2, episodes: list[int] | None = None,
                 n_actions: int = 8, outdoor_only: bool = False):
        root = Path(root)
        self.meta = json.loads((root / "meta.json").read_text())
        files = sorted(root.glob("ep_*.npz"))
        if episodes is not None:
            files = [files[i] for i in episodes]
        f = self.meta["ram_fields"]
        im, ix, iy = f.index("map_id"), f.index("x"), f.index("y")
        self.T, self.n_actions = T, n_actions
        self.frames, self.actions, self.loc, self.maps, self.index = [], [], [], [], []
        for e, p in enumerate(files):
            d = np.load(p)
            fr = d["frames"][:-1]  # frame t, aligned with action t
            if scale > 1:
                h, w = fr.shape[1] // scale, fr.shape[2] // scale
                fr = fr[:, : h * scale, : w * scale].reshape(-1, h, scale, w, scale).mean((2, 4)).astype(np.uint8)
            r = d["ram"][:-1]
            gx, gy, ok = global_xy(r[:, im], r[:, ix], r[:, iy])
            self.frames.append(fr)
            self.actions.append(d["actions"])
            self.loc.append(np.stack([gx, gy]))
            self.maps.append(r[:, im])
            for s in range(0, len(fr) - T + 1):
                if not outdoor_only or ok[s : s + T].all():
                    self.index.append((e, s))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        e, s = self.index[i]
        sl = slice(s, s + self.T)
        x = torch.from_numpy(self.frames[e][sl]).float().div_(255.0).unsqueeze(0)  # [1, T, H, W]
        a = torch.nn.functional.one_hot(torch.from_numpy(self.actions[e][sl]).long(), self.n_actions)
        a = a.float().T.contiguous()  # [A, T]
        loc = torch.from_numpy(self.loc[e][:, sl].copy())
        m = torch.from_numpy(self.maps[e][sl].astype(np.int64))
        return x, a, loc, m
