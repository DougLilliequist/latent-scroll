# Weights in this folder: sources and terms

These are not covered by the repository's MIT licence.

| Folder | What it is | Derived from |
|---|---|---|
| `student3min/` | student network: theta -> 512 px image | a StyleGAN3-T model (`scramble_faces2`, fine-tuned from NVIDIA's pretrained StyleGAN3 FFHQ network on generated portraits) |
| `depth3min_s/`, `_m/`, `_l/` | depth networks: theta -> height | the height of the same loop as estimated by Apple Depth Pro 2 |

## StyleGAN3 (NVIDIA)

The student network is distilled from a StyleGAN3 model and is distributed under the
**NVIDIA Source Code License for StyleGAN3**; a complete copy is in
[`LICENSE-StyleGAN3-NVIDIA.txt`](LICENSE-StyleGAN3-NVIDIA.txt). Under section 3.3 it may only be
used non-commercially, which that licence defines as for research or evaluation purposes only.

## Depth Pro 2 (Apple)

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model
License Agreement. A complete copy is in [`LICENSE-DepthPro2-Apple.txt`](LICENSE-DepthPro2-Apple.txt).

The depth networks are not Apple's model, nor a modification, retraining or fine-tuning of it. They
are small separate networks (the architecture of `training/student.py`, one output channel, 256 px)
trained from scratch on height maps that Apple Depth Pro 2 (H+ model, video mode) produced for the
rendered loop: inverse depth, everything beyond 1 m mapped to height 0, scaled to 0..1 over the whole
loop and stored as 8-bit video (`tools/walkdepth.py`, `tools/walkheight.py`,
`training/distill_depth.py`). They are labelled here as derived from Depth Pro 2 output, and are
shared on the same research-only basis as that model.

## Use

Shared as a non-commercial personal experiment. Don't use these weights in commercial or paid
work. If you are a rights holder and want something removed, open an issue and it will be taken
down.
