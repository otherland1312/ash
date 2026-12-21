"""Milestone 2b: train EB-JEPA's action-conditioned world model on game frames.

Same model and loss as eb_jepa/examples/ac_video_jepa (IMPALA encoder, GRU
predictor, VC + time-sim + inverse-dynamics regulariser), only the data
differs: 72x80 grayscale frames, 8 one-hot button actions.

Evaluation (privileged RAM position, never seen by the JEPA itself):
  probe_enc  an MLP probe reads global (x, y) from encoder embeddings
             -> does the representation know where the player is?
  probe_k    the same probe on predicted embeddings after k steps of unrolling
             with the true actions -> does the predictor move the player right?
  stay_k     baseline: assume the player did not move for k steps
Errors are mean absolute error in tiles, on held-out episodes.

    uv run python scripts/train_jepa.py --epochs 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader

EB_JEPA = Path(__file__).resolve().parents[2] / "eb_jepa"
sys.path.insert(0, str(EB_JEPA))
from eb_jepa.architectures import ImpalaEncoder, InverseDynamicsModel, RNNPredictor  # noqa: E402
from eb_jepa.jepa import JEPA  # noqa: E402
from eb_jepa.losses import SquareLossSeq, VC_IDM_Sim_Regularizer  # noqa: E402
from eb_jepa.schedulers import CosineWithWarmup  # noqa: E402

from gb_nav_jepa.data import EpisodeWindows  # noqa: E402


def build(n_actions: int, hw: tuple[int, int], args) -> JEPA:
    enc = ImpalaEncoder(width=1, stack_sizes=(16, 32, 32), num_blocks=2, input_channels=1,
                        final_ln=True, mlp_output_dim=args.dim, input_shape=(1, *hw))
    pred = RNNPredictor(hidden_size=args.dim, action_dim=n_actions, final_ln=enc.final_ln)
    idm = InverseDynamicsModel(state_dim=args.dim, hidden_dim=256, action_dim=n_actions)
    reg = VC_IDM_Sim_Regularizer(cov_coeff=8, std_coeff=16, sim_coeff_t=args.sim_t, idm_coeff=1, idm=idm,
                                 first_t_only=False, projector=None, spatial_as_samples=False,
                                 idm_after_proj=False, sim_t_after_proj=False)
    return JEPA(enc, nn.Identity(), pred, reg, SquareLossSeq())


def flat(z: torch.Tensor) -> torch.Tensor:  # [B, D, T, 1, 1] -> [B, T, D]
    return z.flatten(3).squeeze(-1).transpose(1, 2)


@torch.no_grad()
def evaluate(jepa, probe, loader, device, nsteps, mu, sd):
    jepa.eval()
    err_enc, err_k, err_stay, n = 0.0, torch.zeros(nsteps), torch.zeros(nsteps), 0
    for x, a, loc, _ in loader:
        x, a, loc = x.to(device), a.to(device), loc.to(device)
        with autocast(device.type, dtype=torch.bfloat16):
            z = jepa.encoder(x)
            zp, _ = jepa.unroll(x, a, nsteps=nsteps, unroll_mode="autoregressive", compute_loss=False)
        tgt = loc.transpose(1, 2)  # [B, T, 2]
        p_enc = probe(flat(z).float()) * sd + mu
        p_unr = probe(flat(zp).float()) * sd + mu  # t = 0..nsteps
        err_enc += (p_enc - tgt).abs().mean(-1).sum().item() / x.shape[2]
        for k in range(1, nsteps + 1):
            err_k[k - 1] += (p_unr[:, k] - tgt[:, k]).abs().mean(-1).sum().item()
            err_stay[k - 1] += (tgt[:, 0] - tgt[:, k]).abs().mean(-1).sum().item()
        n += x.shape[0]
    jepa.train()
    return err_enc / n, (err_k / n).tolist(), (err_stay / n).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nav_v1")
    ap.add_argument("--out", default="runs/jepa_v1")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--T", type=int, default=17)
    ap.add_argument("--nsteps", type=int, default=8)
    ap.add_argument("--sim_t", type=float, default=12)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=None, help="fine-tune: start from this checkpoint (model, probe, normalisation)")
    ap.add_argument("--probe_pred", action="store_true",
                    help="also train the probe on predicted (unrolled) embeddings, so it reads planner states")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n_eps = len(list(Path(args.data).glob("ep_*.npz")))
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_eps)
    n_val = int(n_eps * args.val_frac)
    t0 = time.time()
    train_ds = EpisodeWindows(args.data, T=args.T, episodes=sorted(perm[n_val:].tolist()), outdoor_only=True)
    val_ds = EpisodeWindows(args.data, T=args.T, episodes=sorted(perm[:n_val].tolist()), outdoor_only=True)
    print(f"windows: {len(train_ds)} train / {len(val_ds)} val, loaded in {time.time() - t0:.0f}s")
    dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                    pin_memory=True, persistent_workers=True)
    vdl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2)

    hw = tuple(train_ds.frames[0].shape[1:])
    jepa = build(train_ds.n_actions, hw, args).to(device)
    n_params = sum(p.numel() for p in jepa.parameters())
    print(f"model params: {n_params / 1e6:.2f}M, frame {hw}")

    # probe on detached encoder output; targets normalised
    allloc = np.concatenate([l for l in train_ds.loc], axis=1)
    mu = torch.tensor(allloc.mean(1), device=device).view(1, 1, 2)
    sd = torch.tensor(allloc.std(1), device=device).view(1, 1, 2)
    probe = nn.Sequential(nn.Linear(args.dim, 512), nn.ReLU(), nn.Linear(512, 2)).to(device)
    if args.init:
        ck = torch.load(args.init, map_location=device, weights_only=False)
        jepa.load_state_dict(ck["jepa"])
        probe.load_state_dict(ck["probe"])
        mu, sd = ck["mu"].to(device), ck["sd"].to(device)
        print(f"initialised from {args.init}")

    opt = AdamW(jepa.parameters(), lr=args.lr, weight_decay=1e-5)
    popt = AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-5)
    total = args.epochs * len(dl)
    sched = CosineWithWarmup(opt, total, warmup_ratio=0.1)

    log = []
    step = 0
    for ep in range(args.epochs):
        te = time.time()
        for x, a, loc, _ in dl:
            x, a, loc = x.to(device, non_blocking=True), a.to(device), loc.to(device)
            with autocast(device.type, dtype=torch.bfloat16):
                zpred, (loss, rl, _, rd, pl) = jepa.unroll(x, a, nsteps=args.nsteps, unroll_mode="autoregressive",
                                                       ctxt_window_time=1, compute_loss=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(jepa.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad(), autocast(device.type, dtype=torch.bfloat16):
                z = jepa.encoder(x)
            tgt = (loc.transpose(1, 2) - mu) / sd
            ploss = nn.functional.mse_loss(probe(flat(z).float()), tgt)
            if args.probe_pred:  # predicted states 1..nsteps line up with frames 1..nsteps
                zp = flat(zpred.detach())[:, 1:].float()
                ploss = ploss + nn.functional.mse_loss(probe(zp), tgt[:, 1 : zp.shape[1] + 1])
            popt.zero_grad(set_to_none=True)
            ploss.backward()
            popt.step()
            if step % 100 == 0:
                print(f"ep {ep} step {step}/{total} loss {loss.detach().item():.3f} pred {float(pl):.4f} "
                      f"reg {rl.item():.3f} probe {ploss.item():.3f}", flush=True)
            step += 1
        e_enc, e_k, e_stay = evaluate(jepa, probe, vdl, device, args.nsteps, mu, sd)
        row = dict(epoch=ep, secs=round(time.time() - te), probe_enc=e_enc, probe_k=e_k, stay_k=e_stay)
        log.append(row)
        print(f"== epoch {ep}: probe_enc {e_enc:.2f} tiles | unroll k=1 {e_k[0]:.2f} k={args.nsteps} "
              f"{e_k[-1]:.2f} | stay k=1 {e_stay[0]:.2f} k={args.nsteps} {e_stay[-1]:.2f} ({row['secs']}s)",
              flush=True)
        torch.save(dict(jepa=jepa.state_dict(), probe=probe.state_dict(), mu=mu, sd=sd, args=vars(args)),
                   out / "latest.pt")
        (out / "log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
