# latent scroll

A walk around one closed StyleGAN latent loop, driven by the scroll wheel. The loop is a seamless
3-minute Perlin circle through a StyleGAN3-T face model (`scramble_faces2`, snapshot 320, seed 7). Each
face is drawn as a heightfield and raymarched (parallax occlusion mapping) from an eye that follows the
pointer. WebGPU, built on [dgpu](https://github.com/DougLilliequist/dgpu) (private submodule).

The loop isn't played back as video: it is a **student network** distilled from the StyleGAN model,
theta (position around the loop) in, 512 px image out, computed on the GPU every other frame and
crossfaded in between. A second small network gives the **height** (distilled from Depth Pro 2). The
whole walk is 10 MB of weights instead of a 116 MB video, and because it is a function, slow scrolling
glides instead of stepping between frames.

## Run

```sh
git clone --recurse-submodules git@github.com:DougLilliequist/latent-scroll.git
cd latent-scroll
npm install
npm run dev          # http://localhost:5175
```

Needs a browser with WebGPU. Scroll to walk, move the pointer to tilt the view.

Live: <https://latent-scroll.vercel.app>. `npm run deploy` builds locally and uploads the result to
Vercel (the private dgpu submodule means Vercel can't build from the repo itself). The video walk isn't
deployed, so the live site only has the network.

### URL options

Any key of `src/latentscroll/params.js`, e.g. `?drift=1&pomDepth=0.1`, plus:

| | |
|---|---|
| `?student=0` | the rendered loop as video instead of the network (needs the video assets, below) |
| `?depthNet=0` | height from the image's luminance instead of the depth network |
| `?depthStudent=depth3min_s` / `_m` / `_l` | depth network size: 1 / 2 / 4 MB, 1.9 / 3.0 / 4.6 ms a run on an M1 Pro (default `_l`) |
| `?studentEvery=1` | run the network every frame instead of every 2nd (about 50 fps walking on an M1 Pro) |
| `?gui=1` | show the GUI (hidden by default) |
| `?expose=1` | `window.__latentscroll`, for tests |

## How it works

- **Student network** (`training/student.py`, `src/latentscroll/student.js`): theta enters as integer
  harmonics cos/sin(2πkθ), k = 1..160, so the output is periodic by construction (no seam). An MLP
  makes a style vector; a learned 8×8 grid grows by nearest ×2 upsampling + 3×3 convs to 512 px, each
  conv followed by pixel norm, FiLM (per-channel scale/shift from the style) and leaky ReLU; a 1×1 conv
  and tanh give RGB. 3M weights (6 MB in fp16), trained against 8,640 teacher frames with L1 + LPIPS at
  full resolution (`training/distill_loop.py`; needs the StyleGAN setup, not included).
- **In the browser**: plain WGSL compute. Nearest ×2 then a 3×3 conv is the same as four 2×2 convs on
  the small image, one per output pixel parity, so the weights are folded at load and every output
  pixel costs 4 taps instead of 9. About 11.5 ms per 512 px image on an M1 Pro; matches PyTorch to
  8e-5. The network runs every 2nd frame, aimed where the walk will be, into the older of two output
  slots; the display crossfades the two.
- **Depth network** (`training/distill_depth.py`): the same architecture with one output at 256 px,
  trained on Depth Pro 2's height of the rendered loop (frame j = theta j / 4320), written to a 16-bit
  float texture so the relief has no 8-bit terraces.
- **POM** (`src/latentscroll/video.wgsl`): 48 coarse steps plus a linear refine; optional fade to black
  by the height the ray lands on.
- **Video mode** (`videowalk.js`): the rendered loop as raw H.264 (a keyframe every 10 frames, no
  B-frames) with a per-frame byte index, decoded on demand with WebCodecs into three texture slots.

## Assets

`public/assets/student3min` and `depth3min_{s,m,l}` are in the repo (`student.bin` = fp16 weights,
`student.json` = architecture and offsets; written by `tools/exportstudent.py`).

The video assets `public/assets/walk1k` and `walk1k_pom` (colour | Depth Pro height side by side) are
not (94 / 116 MB, gitignored). Make them from a rendered loop with `tools/packwalk.py`; the height comes
from `tools/walkdepth.py` (Depth Pro 2, on a GPU pod) and `tools/walkheight.py`.

## Licences

- **Code** (src/, tools/, training/): MIT, see [`LICENSE`](LICENSE).
- **Network weights** (public/assets/): not MIT. The student network derives from a StyleGAN3 model
  and is under the NVIDIA Source Code License for StyleGAN3 (non-commercial, which it defines as
  research or evaluation only); the depth networks derive from Apple Depth Pro 2 output (research use
  only; Apple's agreement is in `public/assets/LICENSE-DepthPro2-Apple.txt`). See
  [`public/assets/NOTICE.md`](public/assets/NOTICE.md).
- **dgpu** (lib/dgpu) is a separate, private repository: without access to it the submodule stays
  empty and the app won't build.
