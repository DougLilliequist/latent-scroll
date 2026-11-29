"""Depth Pro 2 heightfield video for a rendered latent walk (runs on the pod, inside the ml-depth-pro-2 env).

  uv run --with imageio-ffmpeg python walkdepth.py --video WALK.mp4 --out DIR [--model depthpro2-h]

Runs infer_video over the whole walk (frames attend to each other, one focal length for the video, so the
depth is steady), keeps inverse depth in a float16 memmap, then maps it to height with ONE range for the
whole loop (percentiles over a subsample of frames) so the relief does not pump from frame to frame, and
writes height as an 8-bit grey video (white near, black far):
  height.mp4    grey heightfield, same size and frame count as the walk
  info.json     focal length, the inverse-depth range used, timings, peak GPU memory
"""
import argparse
import json
import time
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np
import torch

from depth_pro_2 import create_model_and_transforms

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="depthpro2-h")
ap.add_argument("--lo", type=float, default=0.5, help="percentile of inverse depth mapped to height 0")
ap.add_argument("--hi", type=float, default=99.8, help="percentile mapped to height 1")
ap.add_argument("--crf", type=int, default=12)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

with av.open(args.video) as c:
    s = c.streams.video[0]
    T, w, h = s.frames, s.codec_context.width, s.codec_context.height
    fps = float(s.average_rate)
print(f"{T} frames {w}x{h} @ {fps} fps, model {args.model}", flush=True)

t0 = time.time()
model, transform = create_model_and_transforms(args.model)
print(f"model loaded in {time.time() - t0:.0f} s", flush=True)


def frames():
    with av.open(args.video) as c:
        for f in c.decode(video=0):
            yield transform(f.to_ndarray(format="rgb24"))


inv = np.lib.format.open_memmap(out / "invdepth_f16.npy", mode="w+", dtype=np.float16, shape=(T, h, w))
focal = None
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
i = 0
for pred in model.infer_video(frames()):
    d = pred["depth"].float().clamp(min=1e-3).cpu().numpy()
    assert d.shape == (h, w), d.shape
    inv[i] = (1.0 / d).astype(np.float16)
    if focal is None and pred.get("focallength_px") is not None:
        focal = float(pred["focallength_px"])
    i += 1
    if i % 100 == 0 or i == T:
        print(f"{i}/{T} frames, {(time.time() - t0) / i:.3f} s/frame", flush=True)
inv.flush()
assert i == T, (i, T)
depth_seconds = time.time() - t0

sample = np.stack([inv[k].astype(np.float32).ravel()[::7] for k in range(0, T, max(1, T // 200))])
lo, hi = np.percentile(sample, [args.lo, args.hi])
print(f"inverse depth range {lo:.4f} .. {hi:.4f} 1/m (depth {1 / hi:.3f} .. {1 / lo:.3f} m)", flush=True)

writer = imageio_ffmpeg.write_frames(str(out / "height.mp4"), (w, h), fps=fps, codec="libx264",
                                     pix_fmt_in="gray", pix_fmt_out="yuv420p",
                                     output_params=["-crf", str(args.crf), "-preset", "medium"], macro_block_size=1)
writer.send(None)
for k in range(T):
    hgt = np.clip((inv[k].astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    writer.send(np.ascontiguousarray((hgt * 255.0 + 0.5).astype(np.uint8)))
writer.close()

info = {"model": args.model, "frames": T, "width": w, "height": h, "fps": fps, "focal_px": focal,
        "inv_lo": float(lo), "inv_hi": float(hi), "percentiles": [args.lo, args.hi],
        "depth_seconds": depth_seconds, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
        "gpu": torch.cuda.get_device_name(0)}
(out / "info.json").write_text(json.dumps(info, indent=1))
print(f"WALKDEPTH_DONE {depth_seconds:.0f} s, peak {info['peak_gpu_gb']:.1f} GB, focal {focal}", flush=True)
