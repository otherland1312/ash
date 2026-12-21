"""V-JEPA 2 embeddings for the eye test (frozen facebook/vjepa2-vitl-fpc64-256 via transformers, GPU).

    uv run python scripts/eye_vjepa.py /path/eye.npz

Writes eye.vjepa_mean.npz (mean of all patch tokens, L2-normalised) and
eye.vjepa_grid.npz (patch tokens mean-pooled to a 4x4 grid, keeps where things are on screen)."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import VJEPA2Model

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)

path = Path(sys.argv[1])
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 256  # input side; tokens = (SIZE/16)^2
GRID = int(sys.argv[3]) if len(sys.argv) > 3 else 4
d = np.load(path)
model = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256", torch_dtype=torch.bfloat16).cuda().eval()
res = {"mean": {}, "grid": {}}
for s in ("new", "known", "goal"):
    f = d[f"{s}_frames"]
    means, grids = [], []
    for i in range(0, len(f), 32):
        x = torch.from_numpy(f[i : i + 32]).float().div(255)[:, None].repeat(1, 3, 1, 1)  # gray -> RGB
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        x = x[:, None].repeat(1, 2, 1, 1, 1)  # static 2-frame clip
        x = ((x - MEAN) / STD).cuda().to(torch.bfloat16)
        with torch.no_grad():
            h = model(pixel_values_videos=x).last_hidden_state.float()  # [B, 256 tokens (16x16), 1024]
        means.append(F.normalize(h.mean(1), dim=-1).cpu())
        n = SIZE // 16
        g = h.view(len(h), n, n, -1).permute(0, 3, 1, 2)
        g = F.adaptive_avg_pool2d(g, GRID).flatten(1)
        grids.append(F.normalize(g, dim=-1).cpu())
    res["mean"][s], res["grid"][s] = torch.cat(means).numpy(), torch.cat(grids).numpy()
    print(s, res["mean"][s].shape, res["grid"][s].shape, flush=True)
for k, v in res.items():
    tag = "" if SIZE == 256 and GRID == 4 else f"{SIZE}g{GRID}"
    np.savez_compressed(path.with_suffix(f".vjepa{tag}_{k}.npz"), **v)
