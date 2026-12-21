"""Frozen V-JEPA 2 as the memory's eye (recognising places), pixels only.

Our own small JEPA encoder is unstable on screens it was not trained on (eye test,
scripts/eye_test.py: nearest frame on the same tile 85% on unrecorded ground; ~15% of frames
get a far-off latent). The frozen pretrained V-JEPA 2 ViT-L recognises 98% there.

Screen 160x144 gray -> RGB 160x160 static 2-frame clip -> ViT-L patch tokens (10x10 x 1024)
-> mean-pooled to a 5x5 grid -> L2-normalised -> PCA to 128 numbers (fitted on recorded frames).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

MODEL = "facebook/vjepa2-vitl-fpc64-256"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


class VJepaEye:
    def __init__(self, cfg: dict | None = None, device: str = "cuda", size: int = 160, grid: int = 5):
        from transformers import VJEPA2Model

        self.device = torch.device(device)
        self.model = VJEPA2Model.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = cfg or {}
        self.size, self.grid = cfg.get("size", size), cfg.get("grid", grid)
        self.mu = cfg["mu"].to(self.device) if "mu" in cfg else None
        self.P = cfg["P"].to(self.device) if "P" in cfg else None

    def cfg(self) -> dict:
        return dict(size=self.size, grid=self.grid, mu=self.mu.cpu(), P=self.P.cpu())

    @torch.no_grad()
    def raw(self, frames, batch: int = 64) -> torch.Tensor:
        """[N, 144, 160] uint8 -> [N, grid*grid*1024] L2-normalised (before PCA)."""
        frames = np.asarray(frames)
        if frames.ndim == 2:
            frames = frames[None]
        out = []
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(frames[i : i + batch]).to(self.device).float().div(255)[:, None]
            x = F.interpolate(x.repeat(1, 3, 1, 1), size=(self.size, self.size), mode="bilinear",
                              align_corners=False)
            x = ((x[:, None].repeat(1, 2, 1, 1, 1) - _MEAN.to(self.device)) / _STD.to(self.device))
            h = self.model(pixel_values_videos=x.to(torch.bfloat16)).last_hidden_state.float()
            n = self.size // 16
            g = F.adaptive_avg_pool2d(h.view(len(h), n, n, -1).permute(0, 3, 1, 2), self.grid).flatten(1)
            out.append(F.normalize(g, dim=-1))
        return torch.cat(out)

    def fit(self, frames, k: int = 128) -> None:
        r = self.raw(frames)
        self.mu = r.mean(0)
        _, _, V = torch.pca_lowrank(r - self.mu, q=k, center=False)
        self.P = V[:, :k].contiguous()

    @torch.no_grad()
    def encode(self, frames, batch: int = 64) -> torch.Tensor:
        """[N, 144, 160] -> [N, k] (or one frame [144, 160] -> [1, k])."""
        return (self.raw(frames, batch) - self.mu) @ self.P
