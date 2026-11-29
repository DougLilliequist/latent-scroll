"""Export a distilled loop student (ai/stylegan/pod/student.py) for the browser.

  uv run --no-project --with torch --with numpy python exportstudent.py \
      --pt ~/ai/stylegan/distill/loop3min_lp512_2026-11-29/large.pt --config large \
      --out ../public/assets/student3min [--test DIR]
  (a depth student from distill_depth.py: --pt .../depth.pt --config-json .../config.json)

Writes student.bin (every tensor as little-endian float16, in state-dict order, untouched: the
browser rearranges the conv weights itself) and student.json (architecture, the loop's length,
and each tensor's offset/shape in halves). --test also writes PyTorch reference outputs (float32
RGB in -1..1, 512x512x3) and per-layer activation stats at a few thetas, for the parity check.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--pt', required=True)
ap.add_argument('--config', default='large')
ap.add_argument('--config-json', default=None, help="distill_depth.py's config.json (overrides --config)")
ap.add_argument('--student-py', default=str(Path(__file__).resolve().parent.parent / 'training'))
ap.add_argument('--out', required=True)
ap.add_argument('--loop-seconds', type=float, default=180.0)
ap.add_argument('--frames', type=int, default=4320)
ap.add_argument('--test', default=None)
ap.add_argument('--thetas', default='0,0.25,0.5,0.999')
a = ap.parse_args()

sys.path.insert(0, a.student_py)
import student  # noqa: E402

sd = torch.load(a.pt, map_location='cpu')
if a.config_json:
    j = json.loads(Path(a.config_json).expanduser().read_text())
    cfg = {k: j[k] for k in ('K', 'style', 'base', 'channels', 'norm')}
    model = student.Student(out=j['out'], **cfg)
    a.config = 'depth'
else:
    cfg = student.CONFIGS[a.config]
    model = student.build(a.config)
model.load_state_dict({k: v.float() for k, v in sd.items()})
model.eval()
assert torch.equal(sd['harm.k'].float(), torch.arange(1, cfg['K'] + 1).float())

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
tensors = {}
chunks = []
offset = 0
for name, t in sd.items():
    if name == 'harm.k':
        continue
    h = t.detach().to(torch.float16).contiguous().numpy().astype('<f2')
    tensors[name] = dict(offset=offset, shape=list(t.shape))
    chunks.append(h.ravel())
    offset += h.size
blob = np.concatenate(chunks)
(out / 'student.bin').write_bytes(blob.tobytes())
manifest = dict(config=a.config, K=cfg['K'], style=cfg['style'], base=cfg['base'], channels=cfg['channels'],
                norm=bool(cfg.get('norm', False)), out=int(sd['to_rgb.weight'].shape[0]), size=model.size,
                loopSeconds=a.loop_seconds, frames=a.frames, dtype='float16', halves=int(blob.size),
                tensors=tensors)
(out / 'student.json').write_text(json.dumps(manifest, indent=1))
print(f'{out}/student.bin: {blob.nbytes / 1e6:.2f} MB, {len(tensors)} tensors')

if a.test:
    test = Path(a.test)
    test.mkdir(parents=True, exist_ok=True)
    thetas = [float(x) for x in a.thetas.split(',')]
    stats = []
    for i, th in enumerate(thetas):
        acts = []
        hooks = [layer.register_forward_hook(lambda m, inp, o: acts.append(o)) for layer in model.layers]
        with torch.no_grad():
            s = model.mlp(model.harm(torch.tensor([th])))
            y = model(torch.tensor([th]))
        for h in hooks:
            h.remove()
        img = y[0].permute(1, 2, 0).contiguous().numpy().astype('<f4')  # HWC
        (test / f'ref_{i}.bin').write_bytes(img.tobytes())
        stats.append(dict(theta=th, style_mean=float(s.mean()), style_absmean=float(s.abs().mean()),
                          layers=[dict(mean=float(t.mean()), absmean=float(t.abs().mean())) for t in acts],
                          out_mean=float(y.mean())))
    with torch.no_grad():
        y0, y1 = model(torch.tensor([0.0, 1.0]))
    seam = float((y0 - y1).abs().max())
    (test / 'ref.json').write_text(json.dumps(dict(thetas=thetas, size=model.size, stats=stats, seam_max=seam),
                                              indent=1))
    print(f'reference outputs at {thetas} in {test}; theta 0 vs 1 max diff {seam:.2e}')
