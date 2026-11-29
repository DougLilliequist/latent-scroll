// A rendered latent walk, scrubbed with WebCodecs and blended between frames.
//
// The stream is raw Annex B H.264 with an index (tools/packwalk.py): a keyframe
// every `gop` frames carrying its own SPS/PPS, no B-frames, so any frame is at
// most `gop` decodes away.
//
// `request(pos)` takes a fractional frame position. The two frames either side
// of it (floor and floor + 1, wrapping) are crossfaded by the fraction, so a slow
// or settling scroll glides instead of stepping one whole frame at a time. A
// third slot prefetches the frame beyond the pair in the direction of travel,
// so the next pair is ready before the position crosses into it. Moving forward usually needs
// one new frame from the running decoder; anything else resets it and decodes
// from the nearest keyframe at or before the missing frame. The newest request
// wins: frames decoded for an older one are kept only if still wanted.
//
// No flush() between requests: after a flush WebCodecs wants a keyframe next,
// which would break plain forward stepping. With no B-frames and
// optimizeForLatency the decoder emits each frame without one.

export class VideoWalk {
    constructor(gpu, { label = 'video-walk' } = {}) {
        this.gpu = gpu;
        this.label = label;
        this.base = 0; // floor of the wanted position
        this.nextFrame = 1; // the frame after it (wraps)
        this.fraction = 0;
        this.target = -1; // frame whose output ends the decode in flight
        this.next = -1; // index the running decoder can take next without a reset (-1: needs a key)
        this.busy = false;
        this.ready = false;
        this.weights = [1, 0, 0];
        this.prefetch = 2;
        this.lastPos = 0;
    }

    async load(url) {
        const meta = await (await fetch(`${url}/walk.json`)).json();
        const buf = await (await fetch(`${url}/${meta.file}`)).arrayBuffer();
        this.meta = meta;
        this.bytes = new Uint8Array(buf);
        this.count = meta.frames.length;
        this.seconds = this.count / meta.fps;
        // nearest keyframe at or before each frame
        this.keyOf = new Int32Array(this.count);
        let key = 0;
        for (let i = 0; i < this.count; i++) {
            if (meta.frames[i][2]) key = i;
            this.keyOf[i] = key;
        }

        // three frame slots: the wanted pair plus the prefetched frame
        this.slots = [0, 1, 2].map((i) => {
            const texture = this.gpu.device.createTexture({
                label: `${this.label}-frame-${i}`,
                size: [meta.width, meta.height],
                format: 'rgba8unorm',
                usage:
                    GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
            });
            return { frame: -1, texture, view: texture.createView() };
        });

        const base = { codec: meta.codec, codedWidth: meta.width, codedHeight: meta.height };
        const candidates = [
            { ...base, hardwareAcceleration: 'prefer-hardware', optimizeForLatency: true },
            { ...base, optimizeForLatency: true },
            base,
        ];
        for (const c of candidates) {
            const s = await VideoDecoder.isConfigSupported(c).catch(() => ({ supported: false }));
            if (s.supported) {
                this.config = c;
                break;
            }
        }
        if (!this.config) throw new Error(`[video-walk] ${meta.codec} ${meta.width}x${meta.height} not decodable here`);

        this.decoder = new VideoDecoder({
            output: (frame) => this.onFrame(frame),
            error: (e) => {
                console.error('[video-walk] decoder error', e);
                this.busy = false;
                this.next = -1;
            },
        });
        this.decoder.configure(this.config);
        this.ready = true;
        this.request(0);
        return this;
    }

    // Ask for a fractional frame position (wraps around the loop). Cheap every rAF.
    request(pos) {
        if (!this.ready) return;
        const n = this.count;
        const p = ((pos % n) + n) % n;
        let d = p - this.lastPos;
        if (d > n / 2) d -= n;
        if (d < -n / 2) d += n;
        if (Math.abs(d) > 1e-6) this.dir = Math.sign(d);
        this.lastPos = p;
        this.base = Math.floor(p) % n;
        this.nextFrame = (this.base + 1) % n;
        this.prefetch = (this.base + ((this.dir ?? 1) >= 0 ? 2 : n - 1)) % n;
        this.fraction = p - Math.floor(p);
        this.pump();
        this.updateWeights();
    }

    has(frame) {
        return this.slots.some((s) => s.frame === frame);
    }

    wanted(frame) {
        return frame === this.base || frame === this.nextFrame || frame === this.prefetch;
    }

    // Per-slot blend weights for the display: base fades into the next frame by
    // the fraction; a frame still decoding gets no weight, so the other holds.
    updateWeights() {
        const w = this.slots.map((slot) =>
            slot.frame === this.base ? 1 - this.fraction : slot.frame === this.nextFrame ? this.fraction : 0
        );
        const sum = w[0] + w[1] + w[2];
        if (sum > 1e-6) {
            this.weights = w.map((x) => x / sum);
        } else {
            // the fraction sits exactly on a frame that isn't in yet: show its neighbour
            const i = this.slots.findIndex((s) => s.frame === this.base || s.frame === this.nextFrame);
            if (i >= 0) this.weights = this.slots.map((_, j) => (j === i ? 1 : 0));
        } // neither wanted frame is in yet: keep the last weights (the old pair stays up)
    }

    pump() {
        if (this.busy) return;
        const missing = [this.base, this.nextFrame, this.prefetch].find((f) => !this.has(f));
        if (missing === undefined) return;
        const t = missing;
        let from;
        if (this.next >= 0 && t >= this.next && this.keyOf[t] <= this.next) {
            from = this.next; // keep stepping the running decoder
        } else {
            if (this.decoder.state === 'configured' && (this.next >= 0 || this.decoder.decodeQueueSize > 0)) {
                this.decoder.reset();
                this.decoder.configure(this.config);
            }
            from = this.keyOf[t];
        }
        this.busy = true;
        this.target = t;
        const frames = this.meta.frames;
        for (let k = from; k <= t; k++) {
            const [offset, length, key] = frames[k];
            this.decoder.decode(
                new EncodedVideoChunk({
                    type: key ? 'key' : 'delta',
                    timestamp: k,
                    data: this.bytes.subarray(offset, offset + length),
                })
            );
        }
        this.next = t + 1 < this.count ? t + 1 : -1; // the loop's end wraps to frame 0, a key
        this.started = performance.now();
    }

    // Keep any decoded frame that is wanted (the target, or a neighbour decoded on
    // the way to it), in the slot that holds nothing wanted.
    onFrame(frame) {
        const k = frame.timestamp;
        if (this.wanted(k) && !this.has(k)) {
            const slot = this.slots.find((s) => !this.wanted(s.frame)) ?? this.slots[0];
            this.gpu.device.queue.copyExternalImageToTexture(
                { source: frame },
                { texture: slot.texture },
                [this.meta.width, this.meta.height]
            );
            slot.frame = k;
        }
        frame.close();
        if (k === this.target) {
            this.busy = false;
            this.pump();
        }
        this.updateWeights();
    }

    // A decoder that sits on its last frame (some hold one back) is flushed out
    // after a while; the next request then restarts from a keyframe.
    tick() {
        if (this.busy && performance.now() - this.started > 250) {
            this.next = -1;
            this.decoder.flush().catch(() => {});
            this.started = performance.now();
        }
    }

    destroy() {
        this.ready = false;
        if (this.decoder && this.decoder.state !== 'closed') this.decoder.close();
        for (const s of this.slots ?? []) s.texture.destroy();
    }
}
