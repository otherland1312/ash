"""Load a trained EB-JEPA world model and run it for planning.

Frames are preprocessed exactly as in data.EpisodeWindows (2x2 mean-pool of
the grayscale frame, uint8, then /255).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EB_JEPA = Path(__file__).resolve().parents[3] / "eb_jepa"
if str(EB_JEPA) not in sys.path:
    sys.path.insert(0, str(EB_JEPA))


def preprocess(frame: np.ndarray, scale: int = 2) -> np.ndarray:
    h, w = frame.shape[0] // scale, frame.shape[1] // scale
    return frame[: h * scale, : w * scale].reshape(h, scale, w, scale).mean((1, 3)).astype(np.uint8)


class WorldModel:
    """Use WorldModel.load(ckpt)."""

    @classmethod
    def load(cls, ckpt: str | Path, device: str = "cuda") -> "WorldModel":
        self = cls.__new__(cls)
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        from train_jepa import build

        blob = torch.load(ckpt, map_location=device, weights_only=False)
        args = argparse.Namespace(**blob["args"])
        self.n_actions = 8
        self.jepa = build(self.n_actions, (72, 80), args).to(device).eval()
        self.jepa.load_state_dict(blob["jepa"])
        self.probe = nn.Sequential(nn.Linear(args.dim, 512), nn.ReLU(), nn.Linear(512, 2)).to(device).eval()
        self.probe.load_state_dict(blob["probe"])
        self.mu, self.sd = blob["mu"].view(2), blob["sd"].view(2)
        self.device = torch.device(device)
        return self

    @torch.no_grad()
    def encode(self, frames: list[np.ndarray] | np.ndarray) -> torch.Tensor:
        """Raw 144x160 frames -> embeddings [N, D]."""
        if isinstance(frames, np.ndarray) and frames.ndim == 2:
            frames = [frames]
        x = np.stack([preprocess(f) for f in frames]).astype(np.float32) / 255.0
        x = torch.from_numpy(x).to(self.device)[:, None, None]  # [N, C=1, T=1, H, W]
        return self.jepa.encoder(x).flatten(1)  # [N, D]

    @torch.no_grad()
    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z0 [D] or [B, D], actions [B, H] (int) -> predicted states [B, H, D]."""
        B, H = actions.shape
        z = z0.expand(B, -1) if z0.dim() == 1 else z0
        a = torch.nn.functional.one_hot(actions, self.n_actions).float()  # [B, H, A]
        state = z[:, :, None, None, None]
        out = []
        for t in range(H):
            state = self.jepa.predictor(state, a[:, t, :, None])
            out.append(state.flatten(1))
        return torch.stack(out, 1)

    @torch.no_grad()
    def position(self, z: torch.Tensor) -> torch.Tensor:
        """Probe readout in global tile coordinates, [..., D] -> [..., 2]."""
        return self.probe(z) * self.sd + self.mu


class LeWMWorldModel:
    """LeWorldModel checkpoint (scripts/train_lewm.py) behind the WorldModel interface."""

    @classmethod
    def load(cls, ckpt: str | Path, device: str = "cuda") -> "LeWMWorldModel":
        self = cls.__new__(cls)
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        import train_lewm

        blob = torch.load(ckpt, map_location=device, weights_only=False)
        args = argparse.Namespace(**blob["args"])
        self.n_actions, self.history = 8, args.history
        self.model = train_lewm.build(args).to(device).eval()
        self.model.load_state_dict(blob["model"])
        self._rollout = train_lewm.rollout
        self.probe = nn.Sequential(nn.Linear(args.dim, 512), nn.ReLU(), nn.Linear(512, 2)).to(device).eval()
        self.probe.load_state_dict(blob["probe"])
        self.mu, self.sd = blob["mu"].view(2), blob["sd"].view(2)
        self.device = torch.device(device)
        return self

    @torch.no_grad()
    def encode(self, frames) -> torch.Tensor:
        if isinstance(frames, np.ndarray) and frames.ndim == 2:
            frames = [frames]
        out = []
        for s in range(0, len(frames), 512):
            x = torch.from_numpy(np.stack(frames[s : s + 512]).astype(np.float32) / 255.0).to(self.device)
            px = ((x - 0.5) / 0.5)[:, None, None]  # [N, T=1, C=1, H, W]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self.model.encode({"pixels": px})["emb"][:, 0].float())
        return torch.cat(out)

    @torch.no_grad()
    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        B = actions.shape[0]
        z = z0.expand(B, -1) if z0.dim() == 1 else z0
        a = torch.nn.functional.one_hot(actions, self.n_actions).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self._rollout(self.model, z, a, self.history).float()

    @torch.no_grad()
    def position(self, z: torch.Tensor) -> torch.Tensor:
        return self.probe(z) * self.sd + self.mu


def load_world_model(ckpt: str | Path, device: str | None = None):
    """EB-JEPA (train_jepa.py) or LeWM (train_lewm.py) checkpoint. Device: arg, else $GBNAV_DEVICE, else cuda."""
    import os
    device = device or os.environ.get("GBNAV_DEVICE", "cuda")
    keys = torch.load(ckpt, map_location="cpu", weights_only=False).keys()
    return (LeWMWorldModel if "model" in keys else WorldModel).load(ckpt, device)
