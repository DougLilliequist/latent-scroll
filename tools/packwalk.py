#!/usr/bin/env python3
"""Pack a rendered latent-walk video for scrubbing in the browser (WebCodecs).

    python3 packwalk.py IN.mp4 OUT_DIR [--crf 22] [--gop 10] [--size 1024]

Writes OUT_DIR/walk.h264 (raw Annex B H.264) and OUT_DIR/walk.json (codec string,
size, fps and one [offset, length, key] entry per frame). Encoded for random
access: a keyframe every `gop` frames, no B-frames, one reference, and the
SPS/PPS repeated on every keyframe so the decoder can restart at any of them.
Frame boundaries come from access unit delimiters (aud=1), so no demuxer is
needed in the browser. Needs ffmpeg on PATH; stdlib only otherwise.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def nal_units(data):
    """(start of the NAL payload, nal_unit_type) for every NAL in an Annex B stream."""
    out = []
    i, n = 0, len(data)
    while i < n - 3:
        if data[i] == 0 and data[i + 1] == 0 and (data[i + 2] == 1 or (data[i + 2] == 0 and data[i + 3] == 1)):
            sc = 3 if data[i + 2] == 1 else 4
            out.append((i, data[i + sc] & 0x1F, i + sc))
            i += sc
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('out_dir')
    ap.add_argument('--crf', type=int, default=22)
    ap.add_argument('--gop', type=int, default=10)
    ap.add_argument('--size', type=int, default=0, help='scale to this square size (0 = keep)')
    ap.add_argument('--layout', default='plain', choices=['plain', 'sbs'],
                    help='sbs: colour left, height right (the sketch raymarches it)')
    a = ap.parse_args()

    ffmpeg = shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    h264 = out / 'walk.h264'
    vf = ['-vf', f'scale={a.size}:{a.size}:flags=lanczos'] if a.size and a.layout == 'plain' else []
    cmd = [ffmpeg, '-v', 'error', '-y', '-i', a.input, *vf, '-an',
           '-c:v', 'libx264', '-preset', 'slow', '-crf', str(a.crf), '-tune', 'fastdecode',
           '-profile:v', 'main', '-level:v', '4.1', '-pix_fmt', 'yuv420p',
           '-g', str(a.gop), '-keyint_min', str(a.gop), '-sc_threshold', '0', '-bf', '0', '-refs', '1',
           '-x264-params', 'aud=1:repeat-headers=1',
           '-f', 'h264', str(h264)]
    subprocess.run(cmd, check=True)

    data = h264.read_bytes()
    nals = nal_units(data)
    starts = [pos for pos, t, _ in nals if t == 9]  # access unit delimiters open every frame
    if not starts:
        sys.exit('no access unit delimiters found (aud=1 missing?)')
    sps = next(data[p:p + 4] for _, t, p in nals if t == 7)
    codec = f'avc1.{sps[1]:02X}{sps[2]:02X}{sps[3]:02X}'
    frames = []
    bounds = starts + [len(data)]
    k = 0
    for f in range(len(starts)):
        lo, hi = bounds[f], bounds[f + 1]
        key = False
        while k < len(nals) and nals[k][0] < hi:
            if nals[k][0] >= lo and nals[k][1] == 5:
                key = True
            k += 1
        frames.append([lo, hi - lo, 1 if key else 0])

    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                            'stream=width,height,r_frame_rate', '-of', 'json', str(h264)],
                           capture_output=True, text=True, check=True)
    st = json.loads(probe.stdout)['streams'][0]
    src = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=r_frame_rate', '-of', 'json', a.input], capture_output=True, text=True, check=True)
    num, den = json.loads(src.stdout)['streams'][0]['r_frame_rate'].split('/')
    meta = dict(kind='latentbed-walk', source=Path(a.input).name, codec=codec, width=st['width'],
                height=st['height'], fps=float(num) / float(den), gop=a.gop, crf=a.crf,
                count=len(frames), keys=sum(f[2] for f in frames), layout=a.layout, file='walk.h264',
                frames=frames)
    (out / 'walk.json').write_text(json.dumps(meta, separators=(',', ':')))
    print(f'{len(frames)} frames, {meta["keys"]} keyframes, {codec} {st["width"]}x{st["height"]} '
          f'@ {meta["fps"]:g} fps, {len(data) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
