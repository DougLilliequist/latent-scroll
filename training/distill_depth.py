"""Distil the Depth Pro 2 height of a closed latent loop into a small student (theta -> height map).

  uv run --no-project --with torch --with numpy python distill_depth.py \
      --video ~/ai/stylegan/renders/walk1k_depth/height.mp4 --out ~/ai/stylegan/distill/depth3min \
      [--size 256] [--channels 128,128,96,64,48,32] [--style 256] [--steps 30000]

The height video's frame j sits at theta = j / frames, the same parametrisation as the colour student
(student.py), so both can run at the same theta. One output channel, tanh -> -1..1 = height 0..1.
Held out: every --holdout'th frame (offset holdout // 2), never trained on.
Besides the mean error (dominated by the flat backdrop) it reports the error in a band around the
head's outline, which is what parallax mapping shows.

Note: the target comes from Depth Pro 2, whose weights are research-only; so is this student.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--video', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--size', type=int, default=256)
ap.add_argument('--K', type=int, default=160)
ap.add_argument('--style', type=int, default=256)
ap.add_argument('--channels', default='128,128,96,64,48,32')
ap.add_argument('--steps', type=int, default=30000)
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--lr', type=float, default=2e-3)
ap.add_argument('--grad-weight', type=float, default=0.5)
ap.add_argument('--holdout', type=int, default=10)
ap.add_argument('--eval-every', type=int, default=1000)
ap.add_argument('--student-py', default=str(Path(__file__).resolve().parent))
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
a = ap.parse_args()

sys.path.insert(0, a.student_py)
import student  # noqa: E402

out = Path(a.out).expanduser()
out.mkdir(parents=True, exist_ok=True)
dev = torch.device(a.device)
t0 = time.time()
log = lambda s: print(f'[{time.time() - t0:7.0f}s] {s}', flush=True)  # noqa: E731

# ---- targets: full-range gray (ffmpeg expands the yuv limited range), area-downscaled
S = a.size
raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(Path(a.video).expanduser()), '-vf',
                      f'scale={S}:{S}:flags=area', '-pix_fmt', 'gray', '-f', 'rawvideo', '-'],
                     capture_output=True, check=True).stdout
H = np.frombuffer(raw, np.uint8).reshape(-1, S, S)
T = H.shape[0]
corner = np.median(np.concatenate([H[:, :8, :8].ravel(), H[:, :8, -8:].ravel()]))
log(f'height video: {T} frames at {S}px, min {H.min()} max {H.max()} p99.9 {np.percentile(H[::37], 99.9):.0f}, '
    f'backdrop (corner median) {corner:.0f}')
assert H.min() == 0 and H.max() >= 250, 'height should span the full 0..255 range'

held = np.arange(T) % a.holdout == a.holdout // 2
train_idx = np.nonzero(~held)[0]
eval_idx = np.nonzero(held)[0]
Ht = torch.from_numpy(H.copy())  # CPU uint8
theta_all = torch.arange(T, dtype=torch.float32) / T


def target(idx):
    return Ht[idx].to(dev).float().div(255).mul(2).sub(1)[:, None]


channels = [int(c) for c in a.channels.split(',')]
assert all(c % 4 == 0 for c in channels), 'channel counts must be multiples of 4 (the WGSL packs vec4s)'
model = student.Student(K=a.K, style=a.style, base=8, channels=channels, out=1, norm=True).to(dev)
assert model.size == S, f'channels give {model.size}px, want {S}'
n_params = student.param_count(model)
log(f'student: {n_params / 1e6:.2f} M params, {n_params * 2 / 1e6:.2f} MB fp16, {len(channels)} layers -> {S}px, {dev}')

opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)


def grads(x):
    return x[..., 1:, :] - x[..., :-1, :], x[..., :, 1:] - x[..., :, :-1]


def edge_band(t, r=4):
    """pixels within r of the head's outline (height > ~0.02 vs backdrop)"""
    sil = (t > -0.96).float()
    dil = F.max_pool2d(sil, 2 * r + 1, 1, r)
    ero = -F.max_pool2d(-sil, 2 * r + 1, 1, r)
    return (dil - ero) > 0


@torch.no_grad()
def evaluate():
    model.eval()
    err = band_err = band_n = 0.0
    n = 0
    for i in range(0, len(eval_idx), 32):
        idx = eval_idx[i:i + 32]
        t = target(idx)
        y = model(theta_all[idx].to(dev))
        d = (y - t).abs() / 2  # in height units 0..1
        err += d.sum().item()
        n += d.numel()
        m = edge_band(t)
        band_err += d[m].sum().item()
        band_n += m.sum().item()
    model.train()
    return err / n, band_err / max(band_n, 1)


logf = open(out / 'train_log.jsonl', 'w')
model.train()
tl = time.time()
for step in range(1, a.steps + 1):
    idx = train_idx[np.random.randint(0, len(train_idx), a.batch)]
    t = target(idx)
    y = model(theta_all[idx].to(dev))
    loss = F.l1_loss(y, t)
    if a.grad_weight > 0:
        (gy, gx), (ty, tx) = grads(y), grads(t)
        loss = loss + a.grad_weight * (F.l1_loss(gy, ty) + F.l1_loss(gx, tx))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    sched.step()
    if step % a.eval_every == 0 or step == a.steps:
        mae, band = evaluate()
        rate = a.eval_every / (time.time() - tl)
        tl = time.time()
        log(f'step {step}: loss {loss.item():.4f}, held-out height error {mae:.4f} mean, {band:.4f} at the outline, '
            f'{rate:.1f} it/s')
        logf.write(json.dumps(dict(step=step, loss=loss.item(), mae=mae, band=band, it_s=rate)) + '\n')
        logf.flush()

mae, band = evaluate()
torch.save({k: v.half() for k, v in model.state_dict().items()}, out / 'depth.pt')
cfg = dict(K=a.K, style=a.style, base=8, channels=channels, norm=True, out=1, size=S, frames=T,
           params=n_params, holdout=a.holdout, steps=a.steps, mae=mae, band=band,
           train_seconds=time.time() - t0, source=str(a.video), note='Depth Pro 2 derived: research-only')
(out / 'config.json').write_text(json.dumps(cfg, indent=1))
log(f'DEPTH_DONE: held-out error {mae:.4f} mean, {band:.4f} at the outline; {out}/depth.pt')
