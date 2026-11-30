import { Renderer, Mesh, Shader, FullscreenTriangle, UniformBuffer, GUI } from 'dgpu';
import videoShader from './video.wgsl?raw';
import { VideoWalk } from './videowalk.js';
import { StudentWalk } from './student.js';
import { defaults } from './params.js';
import { CursorHint } from './hint.js';

// Latent scroll: a walk around one closed StyleGAN latent loop (a seamless 3-minute Perlin circle),
// driven by the scroll wheel, shown as a heightfield raymarched (parallax occlusion mapping) from an
// eye that follows the pointer.
//
// The walk comes from a distilled student network (theta in, 512px image out, computed on the GPU)
// with a second small one for the Depth Pro height; or, for comparison, from the rendered loop as a
// frame-accurate WebCodecs video (?student=0, assets not in the repo).
//
// URL: any key of params.js (?drift=1&pomDepth=0.1); ?studentNet= / ?depthStudent= / ?walk=<folder
// under assets/>; ?gui=1 shows the GUI; ?expose=1 sets window.__latentscroll (tests).

const ASSETS = `${import.meta.env.BASE_URL}assets`;

export class LatentScroll {
    constructor({ el }) {
        this.disposed = false;
        this.params = structuredClone(defaults);
        this.query = new URLSearchParams(location.search);
        for (const key of Object.keys(defaults)) {
            const v = this.query.get(key);
            if (v === null) continue;
            this.params[key] = typeof defaults[key] === 'boolean' ? v !== '0' && v !== 'false' : Number(v);
        }
        this.ready = this.init(el).catch((e) => console.error('[latentscroll] init failed', e));
    }

    async init(el) {
        this.renderer = new Renderer({ canvas: el });
        await this.renderer.ready;
        if (this.disposed) return;
        this.gpu = this.renderer.gpu;
        this.renderer.setClearColor({ r: 0, g: 0, b: 0 });
        this.canvas = el;

        this.videoShader = new Shader(this.gpu, { label: 'latentscroll-quad', code: videoShader });
        this.videoUniforms = new UniformBuffer(this.gpu, this.videoShader.uniforms, null, {
            label: 'latentscroll-uniforms',
        });
        this.videoSampler = this.gpu.device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
        // the video's height lives in its frames; the student's height textures are bound in its place
        this.noLuma = this.gpu.device.createTexture({
            label: 'latentscroll-no-luma',
            size: [1, 1],
            format: 'rgba16float',
            usage: GPUTextureUsage.TEXTURE_BINDING,
        });
        if (this.params.student) {
            this.ensureStudent();
            if (this.params.depthNet) this.ensureDepth();
        } else this.ensureVideo();

        this.walkSeconds = 0;
        this.walkTotal = 0; // unwrapped, for the student's crossfade
        this.thetaPhase = 0;
        this.scrollVel = 0;
        this.hover = [0, 0]; // pointer over the image, -1..1 from its centre (y down)
        this.eye = [0.5, 0.5];
        this.time = 0;
        this.bindPointer();
        // a SCROLL hint follows the pointer; it steps aside while the walk is being scrolled
        this.hint = new CursorHint('Scroll');
        if (this.query.get('gui') === '1') this.buildGui();
        if (this.query.get('expose') === '1') window.__latentscroll = this;
        this.renderer.add(this.update);
    }

    quad(label, bindings) {
        return new Mesh({
            label,
            geometry: new FullscreenTriangle(this.gpu),
            shader: this.videoShader,
            state: { cullMode: 'none', depthTest: false, depthWrite: false },
            bindGroups: [
                this.videoShader.bindGroupLayout(0).createBindGroup({
                    uniforms: this.videoUniforms,
                    frameSampler: this.videoSampler,
                    ...bindings,
                }),
            ],
        });
    }

    // ---------------------------------------------------------------- sources

    // The distilled student network (?studentNet=<folder>, default student3min): theta in, image out,
    // computed on the GPU when the walk moves. Two output slots (see stepStudent).
    ensureStudent() {
        this.studentLoading ??= (async () => {
            const name = this.query.get('studentNet') ?? 'student3min';
            const maxGroup = Number(this.query.get('studentGroup') ?? 8); // output vec4s per thread (tuning)
            const student = new StudentWalk(this.gpu, { label: 'latentscroll-student', maxGroup });
            try {
                const m = await student.load(`${ASSETS}/${name}`);
                if (this.disposed) return student.destroy();
                this.student = student;
                this.studentQuad = this.quad('latentscroll-student', {
                    tFrameA: student.slots[0].view,
                    tFrameB: student.slots[1].view,
                    tFrameC: student.slots[0].view,
                    tLuma: student.slots[0].lumaView,
                    tLumaB: student.slots[1].lumaView,
                });
                console.log(
                    `[latentscroll] student '${name}': ${m.config}, ${m.size}px, ${((m.halves * 2) / 1e6).toFixed(2)} MB, ` +
                        `${m.loopSeconds} s loop`
                );
            } catch (e) {
                console.warn(`[latentscroll] student '${name}' failed: ${e.message}`);
            }
        })();
        return this.studentLoading;
    }

    // The depth student (?depthStudent=<folder>: depth3min_s 1 MB / _m 2 MB / _l 4 MB, default _l;
    // 1.9 / 3.0 / 4.6 ms a run on an M1 Pro): theta -> Depth Pro height, run at the same theta into
    // the same slot as the colour student. Without it the height is the image's luminance.
    ensureDepth() {
        this.depthLoading ??= (async () => {
            await this.ensureStudent();
            const name = this.query.get('depthStudent') ?? 'depth3min_l';
            const depth = new StudentWalk(this.gpu, { label: 'latentscroll-depth', outFormat: 'rgba16float', luma: false });
            try {
                const m = await depth.load(`${ASSETS}/${name}`);
                if (this.disposed || !this.student) return depth.destroy();
                this.depth = depth;
                const s = this.student;
                this.depthQuad = this.quad('latentscroll-student-depth', {
                    tFrameA: s.slots[0].view,
                    tFrameB: s.slots[1].view,
                    tFrameC: s.slots[0].view,
                    tLuma: depth.slots[0].view,
                    tLumaB: depth.slots[1].view,
                });
                // fill both slots at their thetas, so the first crossfade isn't against an empty height
                const encoder = this.gpu.device.createCommandEncoder({ label: 'latentscroll-depth-fill' });
                s.slots.forEach((slot, k) => Number.isFinite(slot.theta) && depth.run(encoder, slot.theta, { slot: k }));
                this.gpu.device.queue.submit([encoder.finish()]);
                console.log(`[latentscroll] depth student '${name}': ${m.size}px, ${((m.halves * 2) / 1e6).toFixed(2)} MB`);
            } catch (e) {
                console.warn(`[latentscroll] depth student '${name}' failed: ${e.message}`);
            }
        })();
        return this.depthLoading;
    }

    // The rendered loop as video (?walk=<folder>, default walk1k_pom = colour | Depth Pro height side by
    // side, else walk1k), decoded frame by frame on demand. Not in the repo: see README.
    ensureVideo() {
        if (this.video) return;
        this.video = new VideoWalk(this.gpu, { label: 'latentscroll-walk' });
        const names = this.query.get('walk') ? [this.query.get('walk')] : ['walk1k_pom', 'walk1k'];
        let name = names[0];
        const tryLoad = async () => {
            for (const n of names) {
                try {
                    name = n;
                    return await this.video.load(`${ASSETS}/${n}`);
                } catch (e) {
                    console.warn(`[latentscroll] walk '${n}' unavailable (${e.message})`);
                }
            }
            throw new Error('no walk stream');
        };
        tryLoad()
            .then(() => {
                if (this.disposed) return this.video.destroy();
                this.videoQuad = this.quad('latentscroll-video', {
                    tFrameA: this.video.slots[0].view,
                    tFrameB: this.video.slots[1].view,
                    tFrameC: this.video.slots[2].view,
                    tLuma: this.noLuma.createView(),
                    tLumaB: this.noLuma.createView(),
                });
                const m = this.video.meta;
                console.log(`[latentscroll] walk '${name}': ${m.count} frames ${m.width}x${m.height} @ ${m.fps} fps (${m.codec})`);
            })
            .catch((e) => console.warn(`[latentscroll] walk '${name}' failed: ${e.message}`));
    }

    // seconds of footage around the loop
    loopSeconds() {
        if (this.params.student && this.student?.ready) return this.student.seconds;
        if (this.video?.ready) return this.video.seconds;
        return 180;
    }

    // ---------------------------------------------------------------- input

    bindPointer() {
        const move = (e) => {
            const rect = this.canvas.getBoundingClientRect();
            const side = Math.min(rect.width, rect.height) * this.params.size;
            const hx = (e.clientX - rect.left - rect.width / 2) / (side / 2);
            const hy = (e.clientY - rect.top - rect.height / 2) / (side / 2);
            this.hover = [Math.max(-1.5, Math.min(1.5, hx)), Math.max(-1.5, Math.min(1.5, hy))];
        };
        // Infinite scroll: the wheel (or two fingers on a trackpad) pushes the walk along the loop.
        // Each scroll adds momentum; the loop has no end, so it wraps forever either way.
        const wheel = (e) => {
            e.preventDefault();
            const px = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 800 : 1;
            const delta = (Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX) * px;
            const p = this.params;
            const kick = (delta * p.scrollPush) / 1000 / Math.max(p.scrollGlide, 0.01);
            this.scrollVel = Math.max(-60, Math.min(60, this.scrollVel + kick));
        };
        addEventListener('pointermove', move);
        this.canvas.addEventListener('wheel', wheel, { passive: false });
        this.removePointer = () => {
            removeEventListener('pointermove', move);
            this.canvas.removeEventListener('wheel', wheel);
        };
    }

    // ---------------------------------------------------------------- frame

    update = ({ deltaTime = 1 / 60 } = {}) => {
        if (this.disposed) return;
        const p = this.params;
        const dt = Math.min(deltaTime, 1 / 20);
        this.time += dt;
        // scroll momentum glides back to the base walk speed
        this.scrollVel *= Math.exp(-dt / Math.max(p.scrollGlide, 0.01));
        // the walk runs in seconds of footage: drift is a playback rate (1 = real time)
        const loop = this.loopSeconds();
        this.walkSeconds = (((this.walkSeconds + (p.drift + this.scrollVel) * dt) % loop) + loop) % loop;
        this.walkTotal += (p.drift + this.scrollVel) * dt;
        this.thetaPhase = this.walkSeconds / loop;
        // hidden from the first scroll until the momentum has nearly faded, then it reveals again
        this.hint.set(Math.abs(this.scrollVel) < 0.3);

        const common = {
            resolution: [this.canvas.width, this.canvas.height],
            size: p.size,
            pom: p.pom ? 1 : 0,
            depthScale: p.pomDepth,
            steps: p.pomSteps,
            eye: this.eye,
            eyeDist: p.pomEyeDist,
            fadeLo: p.fadeLo,
            fadeHi: p.fadeHi,
            lumaLo: p.lumaLo,
            lumaHi: p.lumaHi,
        };

        if (p.student && this.studentQuad) {
            const weights = this.stepStudent(dt, loop);
            const useDepth = p.depthNet && this.depthQuad;
            this.updateEye(dt);
            this.videoUniforms.set({
                ...common,
                weights,
                sbs: 0,
                texel: 1 / this.student.meta.size,
                fade: useDepth && p.fade ? 1 : 0,
                hsrc: useDepth ? 3 : 2,
            });
            this.renderer.render({ scene: useDepth ? this.depthQuad : this.studentQuad });
        } else if (!p.student && this.videoQuad) {
            const v = this.video;
            v.tick();
            // fractional position: the display crossfades the frames either side of it,
            // so a slow or settling walk glides rather than stepping (crossfade off: steps)
            const pos = ((p.theta0 + this.thetaPhase) % 1) * v.count;
            v.request(p.blend ? pos : Math.floor(pos));
            this.updateEye(dt);
            this.videoUniforms.set({
                ...common,
                weights: v.weights,
                sbs: v.meta.layout === 'sbs' ? 1 : 0,
                texel: 1 / v.meta.width,
                fade: p.fade ? 1 : 0,
                hsrc: v.meta.layout === 'sbs' ? 1 : 0,
            });
            this.renderer.render({ scene: this.videoQuad });
        }
    };

    // Run the student when it's due and return the display's slot weights. Every frame: one slot,
    // recomputed whenever the walk moved. Every Nth frame: the net is aimed where the walk will be
    // when the next run is due, into the older slot; in between, the display crossfades the two
    // slots by where the walk is between their positions (seconds of footage, unwrapped).
    stepStudent(dt, loop) {
        const p = this.params;
        const every = Math.max(1, Math.round(p.studentEvery));
        const sw = (this.studentSched ??= { t: [NaN, NaN], th: [NaN, NaN], newest: -1, frame: 0, every });
        if (sw.every !== every) Object.assign(sw, { t: [NaN, NaN], th: [NaN, NaN], newest: -1, every });
        const now = this.walkTotal;
        const thetaAt = (t) => (((p.theta0 + t / loop) % 1) + 1) % 1;
        const run = (slot, t) => {
            const th = thetaAt(t);
            if (th === sw.th[sw.newest]) return; // the walk hasn't moved
            const encoder = this.gpu.device.createCommandEncoder({ label: 'latentscroll-student' });
            this.student.run(encoder, th, { slot });
            if (this.depth && p.depthNet) this.depth.run(encoder, th, { slot });
            this.gpu.device.queue.submit([encoder.finish()]);
            sw.t[slot] = t;
            sw.th[slot] = th;
            sw.newest = slot;
        };
        if (every === 1) {
            sw.newest = sw.newest < 0 ? 0 : sw.newest;
            run(0, now);
            return [1, 0, 0];
        }
        if (sw.newest < 0) run(0, now);
        else if (sw.frame % every === 0) run(1 - sw.newest, now + (p.drift + this.scrollVel) * every * dt);
        sw.frame++;
        const n = sw.newest;
        const o = 1 - n;
        let w = 1;
        if (Number.isFinite(sw.t[o]) && sw.t[n] !== sw.t[o]) {
            w = Math.min(1, Math.max(0, (now - sw.t[o]) / (sw.t[n] - sw.t[o])));
        }
        const weights = [0, 0, 0];
        weights[n] = w;
        weights[o] = 1 - w;
        return weights;
    }

    // POM eye: follows the pointer over the image, plus a slow sway, eased
    updateEye(dt) {
        const p = this.params;
        const sway = [Math.sin(this.time * 0.37), Math.sin(this.time * 0.23 + 1.3) * 0.6];
        const target = [
            0.5 + this.hover[0] * p.pomFollow + sway[0] * p.pomSway,
            0.5 + this.hover[1] * p.pomFollow + sway[1] * p.pomSway,
        ];
        const k = 1 - Math.exp(-dt * 6);
        this.eye[0] += (target[0] - this.eye[0]) * k;
        this.eye[1] += (target[1] - this.eye[1]) * k;
    }

    // ---------------------------------------------------------------- gui

    buildGui() {
        const p = this.params;
        const gui = (this.gui = new GUI({ title: 'latent scroll' }));
        const studentRow = gui.add(p, 'student', { label: 'student network' }).on('change', () => {
            if (p.student) {
                this.ensureStudent();
                if (p.depthNet) this.ensureDepth();
            } else this.ensureVideo();
            syncRows();
        });
        const everyRow = gui.add(p, 'studentEvery', {
            options: { 'every frame': 1, 'every 2nd frame': 2, 'every 3rd frame': 3 },
            label: 'network runs',
        });
        gui.add(p, 'drift', { min: -4, max: 4, label: 'walk speed (x)' });
        gui.add(p, 'scrollPush', { min: 0, max: 30, label: 'scroll push (s / 1000 px)' });
        gui.add(p, 'scrollGlide', { min: 0.05, max: 3, label: 'scroll glide (s)' });

        const faces = gui.folder('faces');
        faces.add(p, 'theta0', { min: 0, max: 1, label: 'start face' });
        const blendRow = faces.add(p, 'blend', { label: 'crossfade frames' });
        faces.add(p, 'size', { min: 0.2, max: 1, label: 'image size' });

        const pom = gui.folder('depth (POM)');
        pom.add(p, 'pom', { label: 'on' });
        pom.add(p, 'pomDepth', { min: 0, max: 0.3, label: 'depth' });
        pom.add(p, 'pomSteps', { min: 4, max: 128, step: 1, label: 'march steps' });
        pom.add(p, 'pomEyeDist', { min: 0.3, max: 4, label: 'eye height' });
        pom.add(p, 'pomFollow', { min: 0, max: 1.5, label: 'follow pointer' });
        pom.add(p, 'pomSway', { min: 0, max: 0.6, label: 'sway' });
        const fadeRows = [
            pom.add(p, 'fade', { label: 'fade by height' }),
            pom.add(p, 'fadeLo', { min: 0, max: 1, label: 'black at height' }),
            pom.add(p, 'fadeHi', { min: 0, max: 1, label: 'full at height' }),
        ];
        const depthNetRow = pom.add(p, 'depthNet', { label: 'depth network (off: luminance)' }).on('change', () => {
            if (p.depthNet) {
                this.ensureDepth();
                if (this.studentSched) this.studentSched.newest = -1; // refill both slots
            }
            syncRows();
        });
        const lumaRows = [
            pom.add(p, 'lumaLo', { min: 0, max: 1, label: 'luminance at floor' }),
            pom.add(p, 'lumaHi', { min: 0, max: 1, label: 'luminance at top' }),
        ];

        // the video walk isn't deployed (too large), so a production build has no video to switch to
        studentRow.hidden = import.meta.env.PROD;

        // show only what applies to the current source
        const syncRows = () => {
            everyRow.hidden = !p.student;
            blendRow.hidden = p.student;
            depthNetRow.hidden = !p.student;
            // Depth Pro heights (the video's, or the depth net's) fade; the luminance height has its own range
            for (const row of fadeRows) row.hidden = p.student && !p.depthNet;
            for (const row of lumaRows) row.hidden = !p.student || p.depthNet;
        };
        syncRows();
    }

    handleResize() {}

    destroy() {
        this.disposed = true;
        this.removePointer?.();
        this.hint?.destroy();
        this.gui?.dispose();
        this.video?.destroy();
        this.student?.destroy();
        this.depth?.destroy();
        this.noLuma?.destroy();
        this.renderer?.destroy();
    }
}
