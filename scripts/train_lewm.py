"""Train LeWorldModel (LeWM) on game frames, for comparison with EB-JEPA.

Model and loss come unchanged from ../le-wm (jepa.JEPA, module.ARPredictor,
module.Embedder, module.MLP, module.SIGReg); only data loading, the training
loop and the evaluation are ours (their pipeline needs stable-pretraining,
stable-worldmodel and HDF5 data).

Settings as in le-wm config/train/lewm.yaml (ViT-Tiny encoder, embed 192,
history 3, 1 prediction, SIGReg weight 0.09, AdamW wd 1e-3, bf16, clip 1.0).
Deviations: 144x160 grayscale frames with 16x16 patches (no 224 resize),
fewer epochs and a higher learning rate (default 30 epochs, lr 1e-4 instead of
100 epochs, 5e-5), one-hot button actions, frameskip 1.

Evaluation identical to train_jepa.py: an MLP probe for global (x, y) on
encoder embeddings and on predicted embeddings (k = 1..8 steps), held-out episodes.

    uv run python scripts/train_lewm.py --data data/nav_v2 --epochs 30
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import ViTConfig, ViTModel

LEWM = Path(__file__).resolve().parents[2] / "le-wm"
sys.path.insert(0, str(LEWM))
from jepa import JEPA  # noqa: E402
from module import MLP, ARPredictor, Embedder, SIGReg  # noqa: E402

from gb_nav_jepa.data import EpisodeWindows  # noqa: E402


class ViTEncoder(nn.Module):
    """HF ViT that ignores `interpolate_pos_encoding` (our grid is 9x10, fixed size)."""

    def __init__(self, hw=(144, 160), patch=16, dim=192):
        super().__init__()
        cfg = ViTConfig(image_size=hw, patch_size=patch, num_channels=1, hidden_size=dim,
                        num_hidden_layers=12, num_attention_heads=3, intermediate_size=4 * dim)
        self.vit = ViTModel(cfg, add_pooling_layer=False)

    def forward(self, pixels, interpolate_pos_encoding=False):
        return self.vit(pixels)


def build(args, n_actions=8) -> JEPA:
    d = args.dim
    bn = lambda h: nn.BatchNorm1d(h)  # noqa: E731
    return JEPA(
        encoder=ViTEncoder(dim=d),
        predictor=ARPredictor(num_frames=args.history, input_dim=d, hidden_dim=d, output_dim=d, depth=6,
                              heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0),
        action_encoder=Embedder(input_dim=n_actions, emb_dim=d),
        projector=MLP(input_dim=d, output_dim=d, hidden_dim=2048, norm_fn=bn),
        pred_proj=MLP(input_dim=d, output_dim=d, hidden_dim=2048, norm_fn=bn),
    )


def to_info(x, a):
    """EpisodeWindows batch -> LeWM info dict: pixels [B, T, 1, H, W] in [-1, 1], action [B, T, A]."""
    return {"pixels": (x.permute(0, 2, 1, 3, 4) - 0.5) / 0.5, "action": a.transpose(1, 2)}


def rollout(model: JEPA, emb0: torch.Tensor, act: torch.Tensor, history: int) -> torch.Tensor:
    """emb0 [B, D] (one context frame), act [B, K, A] -> predicted embeddings [B, K, D]."""
    embs = emb0[:, None]
    acts = model.action_encoder(act)
    out = []
    for t in range(act.shape[1]):
        e, ae = embs[:, -history:], acts[:, max(0, t + 1 - history) : t + 1]
        nxt = model.predict(e, ae)[:, -1:]
        embs = torch.cat([embs, nxt], 1)
        out.append(nxt)
    return torch.cat(out, 1)


@torch.no_grad()
def evaluate(model, probe, loader, device, nsteps, history, mu, sd):
    model.eval()
    err_enc, err_k, err_stay, n = 0.0, torch.zeros(nsteps), torch.zeros(nsteps), 0
    for x, a, loc, _ in loader:
        x, a, loc = x.to(device), a.to(device), loc.to(device)
        info = to_info(x, a)
        with autocast(device.type, dtype=torch.bfloat16):
            emb = model.encode({"pixels": info["pixels"]})["emb"]  # [B, T, D]
            pred = rollout(model, emb[:, 0], info["action"][:, :nsteps], history)
        tgt = loc.transpose(1, 2)
        p_enc = probe(emb.float()) * sd + mu
        p_unr = probe(pred.float()) * sd + mu
        err_enc += (p_enc - tgt).abs().mean(-1).mean(1).sum().item()
        for k in range(1, nsteps + 1):
            err_k[k - 1] += (p_unr[:, k - 1] - tgt[:, k]).abs().mean(-1).sum().item()
            err_stay[k - 1] += (tgt[:, 0] - tgt[:, k]).abs().mean(-1).sum().item()
        n += x.shape[0]
    model.train()
    return err_enc / n, (err_k / n).tolist(), (err_stay / n).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nav_v2")
    ap.add_argument("--out", default="runs/lewm_v1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--history", type=int, default=3)
    ap.add_argument("--sigreg", type=float, default=0.09)
    ap.add_argument("--nsteps", type=int, default=8)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n_eps = len(list(Path(args.data).glob("ep_*.npz")))
    perm = np.random.default_rng(args.seed).permutation(n_eps)
    n_val = int(n_eps * args.val_frac)
    t0 = time.time()
    T_train = args.history + 1
    train_ds = EpisodeWindows(args.data, T=T_train, scale=1, episodes=sorted(perm[n_val:].tolist()), outdoor_only=True)
    val_ds = EpisodeWindows(args.data, T=args.nsteps + 1, scale=1, episodes=sorted(perm[:n_val].tolist()),
                            outdoor_only=True)
    print(f"windows: {len(train_ds)} train (T={T_train}) / {len(val_ds)} val, loaded in {time.time() - t0:.0f}s")
    dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                    pin_memory=True, persistent_workers=True)
    vdl = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2)

    model = build(args).to(device)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    print(f"model params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    allloc = np.concatenate(train_ds.loc, axis=1)
    mu = torch.tensor(allloc.mean(1), device=device).view(1, 1, 2)
    sd = torch.tensor(allloc.std(1), device=device).view(1, 1, 2)
    probe = nn.Sequential(nn.Linear(args.dim, 512), nn.ReLU(), nn.Linear(512, 2)).to(device)

    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    popt = AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-5)
    total = args.epochs * len(dl)
    warm = int(0.05 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

    log, step = [], 0
    for ep in range(args.epochs):
        te = time.time()
        for x, a, loc, _ in dl:
            x, a, loc = x.to(device, non_blocking=True), a.to(device), loc.to(device)
            info = to_info(x, a)
            with autocast(device.type, dtype=torch.bfloat16):
                o = model.encode(info)
                emb, act_emb = o["emb"], o["act_emb"]
                pred = model.predict(emb[:, : args.history], act_emb[:, : args.history])
                pred_loss = (pred - emb[:, 1:]).pow(2).mean()
                sig = sigreg(emb.transpose(0, 1))
                loss = pred_loss + args.sigreg * sig
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            # probe on encoder embeddings and on one-step predictions (as train_jepa --probe_pred)
            tgt = (loc.transpose(1, 2) - mu) / sd
            ploss = nn.functional.mse_loss(probe(emb.detach().float()), tgt)
            ploss = ploss + nn.functional.mse_loss(probe(pred.detach().float()), tgt[:, 1:])
            popt.zero_grad(set_to_none=True)
            ploss.backward()
            popt.step()
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{total} loss {loss.item():.4f} pred {pred_loss.item():.4f} "
                      f"sigreg {sig.item():.3f} probe {ploss.item():.3f}", flush=True)
            step += 1
        e_enc, e_k, e_stay = evaluate(model, probe, vdl, device, args.nsteps, args.history, mu, sd)
        row = dict(epoch=ep, secs=round(time.time() - te), probe_enc=e_enc, probe_k=e_k, stay_k=e_stay)
        log.append(row)
        print(f"== epoch {ep}: probe_enc {e_enc:.2f} tiles | unroll k=1 {e_k[0]:.2f} k={args.nsteps} "
              f"{e_k[-1]:.2f} | stay k=1 {e_stay[0]:.2f} k={args.nsteps} {e_stay[-1]:.2f} ({row['secs']}s)",
              flush=True)
        torch.save(dict(model=model.state_dict(), probe=probe.state_dict(), mu=mu, sd=sd, args=vars(args)),
                   out / "latest.pt")
        (out / "log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
