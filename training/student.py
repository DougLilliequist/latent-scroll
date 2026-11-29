"""A small 'student' generator for one closed latent loop: theta (0..1 around the loop) -> image.

Built only from ops that port to WGSL without a framework:
  - theta enters as integer harmonics cos(2 pi k theta), sin(2 pi k theta), k = 1..K, so the output is
    periodic by construction (theta 1 == theta 0, no seam);
  - an MLP turns those into a style vector;
  - a learned constant grid (StyleGAN-like) is shaped by per-channel scale/shift from the style (FiLM),
    then grown by nearest x2 upsampling + 3x3 convolutions, each followed by FiLM and leaky ReLU;
  - optionally (norm=True) pixel norm after each convolution, as in StyleGAN 1: each pixel's channel vector
    is scaled to unit RMS. Without it the larger students' FiLM gains compounded ~40x per layer and
    saturated the output; it only reads the pixel's own channels, so it ports to WGSL as easily;
  - a 1x1 convolution to RGB (+ optional extra channels, e.g. height), tanh into -1..1.
No normalisation layers, no attention, nothing data-dependent besides the FiLM affine.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {
    # base grid 8x8, then 6 upsamplings to 512
    'small': dict(K=24, style=128, base=8, channels=[96, 96, 64, 48, 32, 24, 16]),
    'medium': dict(K=24, style=192, base=8, channels=[160, 144, 96, 72, 48, 32, 24]),
    # long loops: ~150 harmonics carry the 3-min loop's latent path (17 for the 20 s one)
    'large': dict(K=160, style=384, base=8, channels=[256, 256, 160, 112, 72, 48, 32], norm=True),
    'xl': dict(K=160, style=512, base=8, channels=[384, 352, 224, 160, 96, 64, 40], norm=True),
}


class Harmonics(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.register_buffer('k', torch.arange(1, K + 1, dtype=torch.float32))

    def forward(self, theta):  # theta [B] in turns
        a = 2 * math.pi * theta[:, None] * self.k[None, :]
        return torch.cat([torch.cos(a), torch.sin(a)], dim=1)


class FiLMConv(nn.Module):
    def __init__(self, cin, cout, style, up, norm=False):
        super().__init__()
        self.up = up
        self.norm = norm
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.affine = nn.Linear(style, 2 * cout)
        nn.init.zeros_(self.affine.weight)
        with torch.no_grad():
            self.affine.bias[:cout] = 1.0  # scale starts at 1
            self.affine.bias[cout:] = 0.0

    def forward(self, x, s):
        if self.up:
            x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.conv(x)
        if self.norm:
            x = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-8)
        g, b = self.affine(s).chunk(2, dim=1)
        return F.leaky_relu(x * g[:, :, None, None] + b[:, :, None, None], 0.2)


class Student(nn.Module):
    def __init__(self, K=24, style=128, base=8, channels=(96, 96, 64, 48, 32, 24, 16), out=3, norm=False):
        super().__init__()
        self.harm = Harmonics(K)
        self.mlp = nn.Sequential(nn.Linear(2 * K, style), nn.LeakyReLU(0.2), nn.Linear(style, style),
                                 nn.LeakyReLU(0.2), nn.Linear(style, style))
        self.const = nn.Parameter(torch.randn(1, channels[0], base, base) * 0.5)
        layers = [FiLMConv(channels[0], channels[0], style, up=False, norm=norm)]
        for cin, cout in zip(channels[:-1], channels[1:]):
            layers.append(FiLMConv(cin, cout, style, up=True, norm=norm))
        self.layers = nn.ModuleList(layers)
        self.to_rgb = nn.Conv2d(channels[-1], out, 1)

    @property
    def size(self):
        return self.const.shape[-1] * 2 ** (len(self.layers) - 1)

    def forward(self, theta):
        s = self.mlp(self.harm(theta))
        x = self.const.expand(theta.shape[0], -1, -1, -1)
        for layer in self.layers:
            x = layer(x, s)
        return torch.tanh(self.to_rgb(x))


def build(name, out=3):
    return Student(out=out, **CONFIGS[name])


def param_count(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == '__main__':
    import time
    dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    for name in CONFIGS:
        m = build(name).to(dev).eval()
        n = param_count(m)
        print(f'{name}: {n / 1e6:.2f} M params, {n * 2 / 1e6:.2f} MB fp16, output {m.size}px')
        for dtype in (torch.float32, torch.float16):
            mm = m.to(dtype)
            th = torch.rand(1, device=dev, dtype=dtype)
            with torch.no_grad():
                for _ in range(5):
                    mm(th)
                if dev == 'mps':
                    torch.mps.synchronize()
                t0 = time.time()
                for _ in range(50):
                    mm(th)
                if dev == 'mps':
                    torch.mps.synchronize()
            print(f'  {dev} {str(dtype).split(".")[1]}: {(time.time() - t0) / 50 * 1000:.1f} ms / frame')
