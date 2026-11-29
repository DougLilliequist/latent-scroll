#!/usr/bin/env python3
"""Distil one closed latent loop of a StyleGAN into small 'student' networks (theta -> image), and compare
them with plain H.264 of the same loop at matched bytes. Runs on the pod (sg-env).

  python distill_loop.py MODEL --out DIR [--seed 7 --travel 1.2 --detail 2 --psi 0.7]
         [--frames 480 --dense 8 --size 512 --steps 30000 --students small,medium]

The loop is the Perlin circle `render noise` makes (frame i of n is theta i/n). Teacher data, all rendered
at the model's resolution and downscaled to --size with PIL Lanczos:
  train    frames*dense samples at theta (i + 0.5) / (frames*dense)   (never on a video frame or a midpoint)
  frames   theta j / frames            the video's own frames (encoded to H.264 as the byte baseline)
  mids     theta (j + 0.5) / frames    halfway between video frames: tests in-betweens
Writes DIR/results.json, DIR/<student>.pt (fp16 weights), DIR/<student>_compare.mp4 (teacher | H.264 at the
nearest byte size | student over the loop), DIR/crops.png, DIR/train_log.jsonl.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sgcore  # noqa: E402
from student import build, param_count  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('model')
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--travel', type=float, default=1.2)
ap.add_argument('--detail', type=int, default=2)
ap.add_argument('--psi', type=float, default=0.7)
ap.add_argument('--frames', type=int, default=480)
ap.add_argument('--dense', type=int, default=8)
ap.add_argument('--size', type=int, default=512)
ap.add_argument('--steps', type=int, default=30000)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--lr', type=float, default=2e-3)
ap.add_argument('--students', default='small,medium')
ap.add_argument('--crfs', default='18,22,26,30,34,38')
ap.add_argument('--eval-every', type=int, default=5, help='held-out subsample during training (every Nth midpoint)')
ap.add_argument('--clip-frames', type=int, default=480, help='frames kept for the comparison clip and crops')
ap.add_argument('--cache', default='/root/distill_cache',
                help='teacher images go to memory-mapped .npy files here (page cache, not process RAM)')
ap.add_argument('--lpips-size', type=int, default=256,
                help='resolution the training LPIPS sees (256 = the first runs; --size for full resolution, which '
                     'also penalises the finest octave: pores, stubble)')
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
dev = torch.device('cuda')
t_start = time.time()


def log(msg):
    print(f'[{time.time() - t_start:6.0f}s] {msg}', flush=True)


# ------------------------------------------------------------------ teacher data
value = sgcore.resolve_model(a.model)
G = sgcore.get_G(value, trusted=True)
log(f'teacher {sgcore.model_tag(value)} {sgcore.kind_of(G)} {G.img_resolution}px')


Path(a.cache).mkdir(parents=True, exist_ok=True)


def render(thetas, name=None):
    zs = sgcore.loop_latents_at(G.z_dim, a.seed, thetas, a.travel, a.detail)
    shape = (len(thetas), a.size, a.size, 3)
    outs = (np.lib.format.open_memmap(Path(a.cache) / f'{name}.npy', mode='w+', dtype=np.uint8, shape=shape)
            if name else np.empty(shape, np.uint8))
    for i in range(0, len(thetas), 16):
        for j, fr in enumerate(sgcore.synth(G, sgcore.map_z(G, zs[i:i + 16], a.psi), 'const')):
            im = Image.fromarray(fr)
            if im.width != a.size:
                im = im.resize((a.size, a.size), Image.LANCZOS)
            outs[i + j] = np.asarray(im)
    return outs


n_train = a.frames * a.dense
th_train = (np.arange(n_train) + 0.5) / n_train
th_frames = np.arange(a.frames) / a.frames
th_mids = (np.arange(a.frames) + 0.5) / a.frames
X_train = render(th_train, 'train')
log(f'train set {n_train} x {a.size}px')
X_frames = render(th_frames, 'frames')
X_mids = render(th_mids, 'mids')
log('frames + midpoints rendered')
del G
torch.cuda.empty_cache()

# ------------------------------------------------------------------ metrics
import lpips  # noqa: E402

lp = lpips.LPIPS(net='alex', verbose=False).to(dev).eval().requires_grad_(False)


def to_t(x):  # uint8 NHWC -> float NCHW in -1..1
    return torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1


@torch.no_grad()
def scores(pred_u8, ref_u8):
    ps, ls = [], []
    for i in range(0, len(ref_u8), 16):
        p, r = to_t(pred_u8[i:i + 16]), to_t(ref_u8[i:i + 16])
        mse = ((p - r) / 2).pow(2).mean(dim=(1, 2, 3))
        ps.append(10 * torch.log10(1 / mse.clamp(min=1e-10)))
        ls.append(lp(p, r).flatten())
    return float(torch.cat(ps).mean()), float(torch.cat(ls).mean())


def crossfade_next(V):
    """50/50 blend of each frame with the next (wrapping), built in chunks: no full uint16 copy"""
    out_ = np.empty_like(V)
    for i in range(0, len(V), 256):
        j = min(i + 256, len(V))
        nxt = np.concatenate([V[i + 1:j + 1], V[:max(0, j + 1 - len(V))]]) if j == len(V) else V[i + 1:j + 1]
        out_[i:j] = ((V[i:j].astype(np.uint16) + nxt.astype(np.uint16) + 1) // 2).astype(np.uint8)
    return out_


def flicker(seq_u8):
    """mean absolute frame-to-frame change, 0..255"""
    d = np.abs(seq_u8[1:].astype(np.int16) - seq_u8[:-1].astype(np.int16))
    return float(d.mean())


# ------------------------------------------------------------------ H.264 baseline at several sizes
import imageio_ffmpeg  # noqa: E402

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
raw = out / 'frames.rgb'
raw.write_bytes(X_frames.tobytes())
video = {}
for crf in [int(c) for c in a.crfs.split(',')]:
    h264 = out / f'video_crf{crf}.h264'
    subprocess.run([ffmpeg, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{a.size}x{a.size}',
                    '-r', '24', '-i', str(raw), '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf),
                    '-tune', 'fastdecode', '-profile:v', 'main', '-pix_fmt', 'yuv420p', '-g', '10',
                    '-keyint_min', '10', '-sc_threshold', '0', '-bf', '0', '-refs', '1',
                    '-x264-params', 'aud=1:repeat-headers=1', '-f', 'h264', str(h264)], check=True)
    dec = subprocess.run([ffmpeg, '-v', 'error', '-i', str(h264), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    V = np.frombuffer(dec, np.uint8).reshape(a.frames, a.size, a.size, 3)
    # in-betweens from video: a 50/50 crossfade of neighbouring decoded frames (what the sketch shows)
    Vmid = crossfade_next(V)
    pf, lf = scores(V, X_frames)
    pm, lm = scores(Vmid, X_mids)
    del Vmid
    video[crf] = dict(bytes=h264.stat().st_size, frames_psnr=pf, frames_lpips=lf, mids_psnr=pm, mids_lpips=lm)
    np.save(out / f'video_crf{crf}_frames.npy', V[:a.clip_frames])  # only the clip: a long loop is GBs
    log(f'H.264 crf {crf}: {video[crf]["bytes"] / 1e6:.2f} MB, frames {pf:.2f} dB / {lf:.4f} lpips, '
        f'mids (crossfade) {pm:.2f} dB / {lm:.4f}')
raw.unlink()
# teacher's own crossfade at the midpoints: the best any frame blend could do
Tmid = crossfade_next(X_frames)
tx_psnr, tx_lpips = scores(Tmid, X_mids)
log(f'teacher-frame crossfade at mids: {tx_psnr:.2f} dB / {tx_lpips:.4f} lpips')

# fine-step flicker: one stretch of the loop at 1/(frames*dense) steps, student vs teacher
th_fine = np.arange(0, 192) / n_train

# ------------------------------------------------------------------ students
Xt = torch.from_numpy(X_train)  # stays on CPU, batches move to GPU
th_train_t = torch.from_numpy(th_train).float()


@torch.no_grad()
def run_student(m, thetas):
    outs = []
    for i in range(0, len(thetas), 16):
        th = torch.as_tensor(thetas[i:i + 16], dtype=torch.float32, device=dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = m(th)
        outs.append(((y.float().clamp(-1, 1) + 1) * 127.5 + 0.5).byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(outs)


results = dict(model=sgcore.model_tag(value), seed=a.seed, travel=a.travel, detail=a.detail, psi=a.psi,
               frames=a.frames, dense=a.dense, size=a.size, steps=a.steps, lpips_size=a.lpips_size, video=video,
               teacher_crossfade_mids=dict(psnr=tx_psnr, lpips=tx_lpips), students={})
logf = open(out / 'train_log.jsonl', 'w')
for name in a.students.split(','):
    torch.manual_seed(0)
    m = build(name).to(dev)
    assert m.size == a.size, (m.size, a.size)
    n_params = param_count(m)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.03)
    log(f'student {name}: {n_params / 1e6:.2f} M params')
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, n_train, (a.batch,))
        th = th_train_t[idx].to(dev)
        target = Xt[idx].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = m(th).float()
            loss_l1 = (y - target).abs().mean()
            if a.lpips_size >= a.size:
                loss_lp = lp(y, target).mean()
            else:
                loss_lp = lp(F.interpolate(y, size=a.lpips_size, mode='area'),
                             F.interpolate(target, size=a.lpips_size, mode='area')).mean()
            loss = loss_l1 + 0.5 * loss_lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == a.steps:
            m.eval()
            pv, lv = scores(run_student(m, th_mids[::a.eval_every]), X_mids[::a.eval_every])
            m.train()
            rec = dict(student=name, step=step, loss=float(loss), l1=float(loss_l1), lpips_train=float(loss_lp),
                       mids_psnr=pv, mids_lpips=lv, it_s=step / (time.time() - t0))
            logf.write(json.dumps(rec) + '\n')
            logf.flush()
            log(f'{name} step {step}: loss {float(loss):.4f}, held-out mids {pv:.2f} dB / {lv:.4f} lpips, '
                f'{rec["it_s"]:.1f} it/s')
    m.eval()
    sd = {k: v.half() for k, v in m.state_dict().items()}
    torch.save(sd, out / f'{name}.pt')
    weights_bytes = sum(v.numel() * 2 for v in sd.values())
    S_frames = run_student(m, th_frames)
    S_mids = run_student(m, th_mids)
    S_fine = run_student(m, th_fine)
    pf, lf = scores(S_frames, X_frames)
    pm, lm = scores(S_mids, X_mids)
    results['students'][name] = dict(params=n_params, weights_bytes=weights_bytes,
                                     file_bytes=(out / f'{name}.pt').stat().st_size, frames_psnr=pf,
                                     frames_lpips=lf, mids_psnr=pm, mids_lpips=lm,
                                     flicker_fine=flicker(S_fine), train_seconds=time.time() - t0)
    np.save(out / f'{name}_frames.npy', S_frames[:a.clip_frames])
    log(f'{name}: {weights_bytes / 1e6:.2f} MB fp16, frames {pf:.2f} dB / {lf:.4f}, mids {pm:.2f} dB / {lm:.4f}')

# teacher flicker at the same fine steps (rendered last: G was freed for training memory)
G = sgcore.get_G(value, trusted=True)
X_fine = render(th_fine)
results['teacher_flicker_fine'] = flicker(X_fine)
for name, r in results['students'].items():
    r['flicker_ratio'] = r['flicker_fine'] / max(results['teacher_flicker_fine'], 1e-6)

# ------------------------------------------------------------------ side-by-side clip and crops
for name, r in results['students'].items():
    # the H.264 size nearest the student's weights
    crf = min(video, key=lambda c: abs(video[c]['bytes'] - r['weights_bytes']))
    r['matched_crf'] = crf
    V = np.load(out / f'video_crf{crf}_frames.npy')
    S = np.load(out / f'{name}_frames.npy')
    trip = np.concatenate([X_frames[:len(S)], V, S], axis=2)
    w = imageio_ffmpeg.write_frames(str(out / f'{name}_compare.mp4'), (3 * a.size, a.size), fps=24,
                                    codec='libx264', output_params=['-crf', '16'], macro_block_size=1)
    w.send(None)
    for fr in trip:
        w.send(np.ascontiguousarray(fr))
    w.close()
# 1:1 crops at one midpoint (an in-between): teacher, then per student the H.264 crossfade at matched bytes
# and the student itself
k = min(a.frames // 3, a.clip_frames - 2)
c0, c1 = a.size // 4, a.size // 4 + a.size // 2
rows, order = [X_mids[k, c0:c1, c0:c1]], ['teacher (midpoint)']
for name, r in results['students'].items():
    V = np.load(out / f'video_crf{r["matched_crf"]}_frames.npy')
    Vmid = ((V[k].astype(np.uint16) + V[k + 1].astype(np.uint16) + 1) // 2).astype(np.uint8)
    m = build(name).to(dev)
    m.load_state_dict({kk: vv.float() for kk, vv in torch.load(out / f'{name}.pt').items()})
    rows += [Vmid[c0:c1, c0:c1], run_student(m.eval(), th_mids[k:k + 1])[0, c0:c1, c0:c1]]
    order += [f'H.264 crf{r["matched_crf"]} crossfade', f'student {name}']
Image.fromarray(np.concatenate(rows, axis=1)).save(out / 'crops.png')
results['crops_order'] = order
results['seconds'] = time.time() - t_start
(out / 'results.json').write_text(json.dumps(results, indent=1))
for f in out.glob('*_frames.npy'):
    f.unlink()
for f in Path(a.cache).glob('*.npy'):
    f.unlink()
log('DISTILL_DONE')
