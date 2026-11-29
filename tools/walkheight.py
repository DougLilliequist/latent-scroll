"""Re-map a walkdepth.py inverse-depth memmap to the height video with a chosen range (runs on the pod).

  uv run --with imageio-ffmpeg python walkheight.py --dir OUT [--far 1.0] [--hi 99.8] [--crf 12]

Everything farther than --far metres becomes height 0 (the black backdrop sits ~2.3 m away and
would otherwise take most of the 8-bit range), the --hi percentile of inverse depth over a frame
sample becomes 1. One range for the whole loop, so the relief doesn't pump. Rewrites height.mp4
and adds the range to info.json.
"""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--far", type=float, default=1.0)
ap.add_argument("--hi", type=float, default=99.8)
ap.add_argument("--crf", type=int, default=12)
args = ap.parse_args()
d = Path(args.dir)
info = json.loads((d / "info.json").read_text())
inv = np.load(d / "invdepth_f16.npy", mmap_mode="r")
T, h, w = inv.shape

sample = np.stack([inv[k].astype(np.float32).ravel()[::7] for k in range(0, T, max(1, T // 200))])
lo = 1.0 / args.far
hi = float(np.percentile(sample, args.hi))
print(f"height range: inverse depth {lo:.3f} .. {hi:.3f} 1/m (depth {1 / hi:.3f} .. {args.far:.3f} m)", flush=True)

writer = imageio_ffmpeg.write_frames(str(d / "height.mp4"), (w, h), fps=info["fps"], codec="libx264",
                                     pix_fmt_in="gray", pix_fmt_out="yuv420p",
                                     output_params=["-crf", str(args.crf), "-preset", "medium"], macro_block_size=1)
writer.send(None)
for k in range(T):
    hgt = np.clip((inv[k].astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    writer.send(np.ascontiguousarray((hgt * 255.0 + 0.5).astype(np.uint8)))
writer.close()
info.update(height_inv_lo=lo, height_inv_hi=hi, height_far_m=args.far, height_hi_percentile=args.hi)
(d / "info.json").write_text(json.dumps(info, indent=1))
print("WALKHEIGHT_DONE", flush=True)
