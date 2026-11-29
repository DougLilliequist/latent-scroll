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

The depth networks were trained on depth estimated by Apple's Depth Pro 2, whose weights are
released for research use only. Apple's terms apply to anything derived from its output; nothing
here grants rights beyond them.

## Use

Shared as a non-commercial personal experiment. Don't use these weights in commercial or paid
work. If you are a rights holder and want something removed, open an issue and it will be taken
down.
