// The distilled loop student (ai/stylegan/pod/student.py), run on the GPU: theta -> 512px image.
//
//   theta -> harmonics cos/sin(2 pi k theta) -> MLP -> style vector -> per-layer FiLM gains/biases
//   learned 8x8 grid -> 3x3 conv -> [nearest x2 up + 3x3 conv] x 6 -> 1x1 to RGB -> tanh
//   (each conv followed by pixel norm, FiLM, leaky ReLU)
//
// Activations live in storage buffers, pixel-major with channels packed in vec4s. The upsampling
// convs never build the upsampled image: nearest x2 then a 3x3 conv is the same as four 2x2 convs on
// the small image, one per output parity (the 3 taps of each axis fold into 2 shared source rows),
// so each output pixel costs 4 taps instead of 9. The weights are folded here at load.
//
// The last layer writes RGB straight into an rgba8unorm texture; a 128x128 box-averaged luminance
// of it serves as a cheap heightfield. There are two such output slots (`slots[k].view`,
// `.lumaView`), so a caller can keep the previous image on screen while the next one is computed,
// and crossfade (see latentscroll.js: the net can run every other frame).

const half = (() => {
    // float16 -> float32 lookup (Float16Array isn't everywhere)
    const t = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
        const s = h & 0x8000 ? -1 : 1;
        const e = (h >> 10) & 0x1f;
        const m = h & 0x3ff;
        t[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
    }
    return t;
})();

// output-channel vec4s per thread: the largest divisor of cout/4 up to `cap` (more accumulators
// per thread reuse each input read more, until the registers spill)
const groupSize = (cout4, cap) => {
    for (let g = Math.min(cap, cout4); g > 0; g--) if (cout4 % g === 0) return g;
    return 1;
};

const MLP_WGSL = /* wgsl */ `
struct L { inOff: u32, wOff: u32, bOff: u32, outOff: u32, nIn: u32, nOut: u32, act: u32, K: u32, theta: f32 }
@group(0) @binding(0) var<uniform> u: L;
@group(0) @binding(1) var<storage, read_write> v: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;

@compute @workgroup_size(64)
fn harm(@builtin(global_invocation_id) id: vec3u) {
    let k = id.x;
    if (k >= u.K) { return; }
    let a = 6.283185307179586 * fract(u.theta * f32(k + 1u));
    v[k] = cos(a);
    v[u.K + k] = sin(a);
}

@compute @workgroup_size(64)
fn linear(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= u.nOut) { return; }
    var acc = W[u.bOff + i];
    let row = u.wOff + i * u.nIn;
    for (var j = 0u; j < u.nIn; j++) { acc += W[row + j] * v[u.inOff + j]; }
    if (u.act == 1u) { acc = select(0.2 * acc, acc, acc > 0.0); }
    v[u.outOff + i] = acc;
}
`;

const CONV_HEAD = /* wgsl */ `
struct C { win: u32, hin: u32, wout: u32, hout: u32, cin: u32, cout: u32, groups: u32, pad: u32 }
@group(0) @binding(0) var<uniform> c: C;
@group(0) @binding(1) var<storage, read> src: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(3) var<storage, read> w: array<vec4f>;    // [tap][ci][cout]
@group(0) @binding(4) var<storage, read> bias: array<vec4f>;
`;

// nearest x2 + 3x3, folded: one thread per SOURCE pixel and output parity; z = parity * groups + group
const convUpWGSL = (oc4) => /* wgsl */ `${CONV_HEAD}
const OC4: u32 = ${oc4}u;
@compute @workgroup_size(8, 8, 1)
fn conv(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= c.win || id.y >= c.hin) { return; }
    let par = id.z / c.groups;
    let cb = (id.z % c.groups) * OC4;
    let px = par & 1u;
    let py = par >> 1u;
    let cin4 = c.cin / 4u;
    let cout4 = c.cout / 4u;
    var acc: array<vec4f, ${oc4}>;
    for (var j = 0u; j < OC4; j++) { acc[j] = bias[cb + j]; }
    for (var ty = 0u; ty < 2u; ty++) {
        let sy = i32(id.y) + i32(ty + py) - 1;
        if (sy < 0 || sy >= i32(c.hin)) { continue; }
        for (var tx = 0u; tx < 2u; tx++) {
            let sx = i32(id.x) + i32(tx + px) - 1;
            if (sx < 0 || sx >= i32(c.win)) { continue; }
            let base = (u32(sy) * c.win + u32(sx)) * cin4;
            var wi = ((par * 4u + ty * 2u + tx) * c.cin) * cout4 + cb;
            for (var c4 = 0u; c4 < cin4; c4++) {
                let v = src[base + c4];
                for (var j = 0u; j < OC4; j++) {
                    acc[j] += v.x * w[wi + j] + v.y * w[wi + cout4 + j]
                            + v.z * w[wi + 2u * cout4 + j] + v.w * w[wi + 3u * cout4 + j];
                }
                wi += 4u * cout4;
            }
        }
    }
    let o = ((id.y * 2u + py) * c.wout + id.x * 2u + px) * cout4 + cb;
    for (var j = 0u; j < OC4; j++) { dst[o + j] = acc[j]; }
}`;

// plain 3x3 (the first layer, at the base grid): one thread per pixel; z = group
const conv3WGSL = (oc4) => /* wgsl */ `${CONV_HEAD}
const OC4: u32 = ${oc4}u;
@compute @workgroup_size(8, 8, 1)
fn conv(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= c.wout || id.y >= c.hout) { return; }
    let cb = id.z * OC4;
    let cin4 = c.cin / 4u;
    let cout4 = c.cout / 4u;
    var acc: array<vec4f, ${oc4}>;
    for (var j = 0u; j < OC4; j++) { acc[j] = bias[cb + j]; }
    for (var ky = 0u; ky < 3u; ky++) {
        let sy = i32(id.y + ky) - 1;
        if (sy < 0 || sy >= i32(c.hin)) { continue; }
        for (var kx = 0u; kx < 3u; kx++) {
            let sx = i32(id.x + kx) - 1;
            if (sx < 0 || sx >= i32(c.win)) { continue; }
            let base = (u32(sy) * c.win + u32(sx)) * cin4;
            var wi = ((ky * 3u + kx) * c.cin) * cout4 + cb;
            for (var c4 = 0u; c4 < cin4; c4++) {
                let v = src[base + c4];
                for (var j = 0u; j < OC4; j++) {
                    acc[j] += v.x * w[wi + j] + v.y * w[wi + cout4 + j]
                            + v.z * w[wi + 2u * cout4 + j] + v.w * w[wi + 3u * cout4 + j];
                }
                wi += 4u * cout4;
            }
        }
    }
    let o = (id.y * c.wout + id.x) * cout4 + cb;
    for (var j = 0u; j < OC4; j++) { dst[o + j] = acc[j]; }
}`;

// pixel norm + FiLM + leaky ReLU, in place; the last layer instead goes on to the `out` output channels
// (1x1 conv), tanh, and the texture (one channel is written as grey)
const postWGSL = (out, format) => /* wgsl */ `
struct Q { w: u32, h: u32, c: u32, filmOff: u32, rgbOff: u32, debug: u32, norm: u32, pad: u32 }
@group(0) @binding(0) var<uniform> q: Q;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> v: array<f32>;      // mlp vectors: film at filmOff
@group(0) @binding(3) var<storage, read> W: array<f32>;      // to_rgb weights at rgbOff, bias after
@group(0) @binding(4) var outTex: texture_storage_2d<${format}, write>;
@group(0) @binding(5) var<storage, read_write> dbg: array<vec4f>;

fn film(px: u32, c4: u32, inv: f32) -> vec4f {
    let k = q.filmOff + c4 * 4u;
    let g = vec4f(v[k], v[k + 1u], v[k + 2u], v[k + 3u]);
    let b = vec4f(v[k + q.c], v[k + q.c + 1u], v[k + q.c + 2u], v[k + q.c + 3u]);
    let y = x[px * (q.c / 4u) + c4] * inv * g + b;
    return select(0.2 * y, y, y > vec4f(0.0));
}

fn invNorm(px: u32) -> f32 {
    if (q.norm == 0u) { return 1.0; }
    var ss = 0.0;
    for (var c4 = 0u; c4 < q.c / 4u; c4++) { let a = x[px * (q.c / 4u) + c4]; ss += dot(a, a); }
    return inverseSqrt(ss / f32(q.c) + 1e-8);
}

@compute @workgroup_size(8, 8, 1)
fn post(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= q.w || id.y >= q.h) { return; }
    let px = id.y * q.w + id.x;
    let inv = invNorm(px);
    for (var c4 = 0u; c4 < q.c / 4u; c4++) { x[px * (q.c / 4u) + c4] = film(px, c4, inv); }
}

@compute @workgroup_size(8, 8, 1)
fn rgb(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= q.w || id.y >= q.h) { return; }
    let px = id.y * q.w + id.x;
    let inv = invNorm(px);
    let bo = q.rgbOff + ${out}u * q.c;   // biases follow the [out][c] weights
    var acc: array<f32, ${out}>;
    for (var k = 0u; k < ${out}u; k++) { acc[k] = W[bo + k]; }
    for (var c4 = 0u; c4 < q.c / 4u; c4++) {
        let a = film(px, c4, inv);
        for (var e = 0u; e < 4u; e++) {
            let ci = c4 * 4u + e;
            for (var k = 0u; k < ${out}u; k++) { acc[k] += a[e] * W[q.rgbOff + k * q.c + ci]; }
        }
    }
    var o = vec3f(tanh(acc[0]));
    ${out >= 3 ? 'o = tanh(vec3f(acc[0], acc[1], acc[2]));' : ''}
    textureStore(outTex, vec2i(id.xy), vec4f(o * 0.5 + 0.5, 1.0));
    if (q.debug == 1u) { dbg[px] = vec4f(o, 1.0); }
}
`;

// box-averaged luminance, one texel per `scale` x `scale` block of the image
const LUMA_WGSL = /* wgsl */ `
@group(0) @binding(0) var img: texture_2d<f32>;
@group(0) @binding(1) var lumaOut: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn luma(@builtin(global_invocation_id) id: vec3u) {
    let n = textureDimensions(lumaOut);
    if (id.x >= n.x || id.y >= n.y) { return; }
    let scale = textureDimensions(img).x / n.x;
    var s = 0.0;
    for (var y = 0u; y < scale; y++) {
        for (var x = 0u; x < scale; x++) {
            let c = textureLoad(img, vec2u(id.x * scale + x, id.y * scale + y), 0).rgb;
            s += dot(c, vec3f(0.2126, 0.7152, 0.0722));
        }
    }
    let l = s / f32(scale * scale);
    textureStore(lumaOut, vec2i(id.xy), vec4f(l, l, l, 1.0));
}
`;

export class StudentWalk {
    // outFormat: rgba8unorm for colour, rgba16float for a height (no 8-bit terraces); luma: also make the
    // box-averaged luminance (colour students only)
    constructor(gpu, { label = 'student', lumaSize = 128, maxGroup = 8, outFormat = 'rgba8unorm', luma = true } = {}) {
        this.outFormat = outFormat;
        this.luma = luma;
        this.maxGroup = maxGroup;
        this.gpu = gpu;
        this.label = label;
        this.lumaSize = lumaSize;
        this.ready = false;
        this.lastTheta = NaN;
    }

    get seconds() {
        return this.meta.loopSeconds;
    }

    async load(url) {
        const meta = await (await fetch(`${url}/student.json`)).json();
        const res = await fetch(`${url}/student.bin`);
        if (!res.ok) throw new Error(`${res.status} ${url}/student.bin`);
        const raw = new Uint16Array(await res.arrayBuffer());
        if (raw.length !== meta.halves) throw new Error(`student.bin has ${raw.length} halves, expected ${meta.halves}`);
        this.meta = meta;
        const get = (name) => {
            const t = meta.tensors[name];
            const n = t.shape.reduce((a, b) => a * b, 1);
            const f = new Float32Array(n);
            for (let i = 0; i < n; i++) f[i] = half[raw[t.offset + i]];
            return { data: f, shape: t.shape };
        };
        this.build(get);
        this.ready = true;
        return meta;
    }

    build(get) {
        const { device } = this.gpu;
        const m = this.meta;
        const { K, style, channels, base, size } = m;
        const S = GPUBufferUsage.STORAGE;
        const buffer = (label, data, usage = S) => {
            const b = device.createBuffer({
                label: `${this.label}-${label}`,
                size: Math.max(16, Math.ceil((data?.byteLength ?? data) / 16) * 16),
                usage: usage | GPUBufferUsage.COPY_DST,
                mappedAtCreation: typeof data !== 'number',
            });
            if (typeof data !== 'number') {
                new Float32Array(b.getMappedRange(0, data.byteLength)).set(data);
                b.unmap();
            }
            return b;
        };
        const uniform = (label, words) => {
            const b = device.createBuffer({
                label: `${this.label}-${label}`,
                size: Math.ceil((words.byteLength) / 16) * 16,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            device.queue.writeBuffer(b, 0, words);
            return b;
        };

        // ---- MLP + FiLM affines + to_rgb: one weight buffer, one vector buffer
        const L = channels.length;
        const lin = [];
        let wWords = 0;
        const addW = (arr) => {
            lin.push(arr);
            const at = wWords;
            wWords += arr.length;
            return at;
        };
        const mlp = [0, 2, 4].map((i) => ({ w: get(`mlp.${i}.weight`), b: get(`mlp.${i}.bias`) }));
        // affines of all layers stacked into one (sum 2C) x style matrix
        const filmRows = channels.reduce((a, c) => a + 2 * c, 0);
        const aff = new Float32Array(filmRows * style);
        const affB = new Float32Array(filmRows);
        this.filmOff = [];
        let row = 0;
        for (let l = 0; l < L; l++) {
            const w = get(`layers.${l}.affine.weight`).data;
            const b = get(`layers.${l}.affine.bias`).data;
            aff.set(w, row * style);
            affB.set(b, row);
            this.filmOff.push(row);
            row += 2 * channels[l];
        }
        const off = {};
        off.w0 = addW(mlp[0].w.data);
        off.b0 = addW(mlp[0].b.data);
        off.w1 = addW(mlp[1].w.data);
        off.b1 = addW(mlp[1].b.data);
        off.w2 = addW(mlp[2].w.data);
        off.b2 = addW(mlp[2].b.data);
        off.aff = addW(aff);
        off.affB = addW(affB);
        const rgbW = get('to_rgb.weight').data; // [3][C][1][1]
        const rgbB = get('to_rgb.bias').data;
        off.rgb = addW(rgbW);
        addW(rgbB); // directly after the weights
        const W = new Float32Array(wWords);
        let at = 0;
        for (const a of lin) {
            W.set(a, at);
            at += a.length;
        }
        this.W = buffer('mlp-weights', W);
        // vectors: harmonics | h1 | h2 | style | film
        const vOff = { harm: 0, h1: 2 * K, h2: 2 * K + style, s: 2 * K + 2 * style, film: 2 * K + 3 * style };
        this.V = buffer('mlp-vectors', (vOff.film + filmRows) * 4, S | GPUBufferUsage.COPY_SRC);
        this.filmOff = this.filmOff.map((r) => r + vOff.film);

        const mlpModule = device.createShaderModule({ label: `${this.label}-mlp`, code: MLP_WGSL });
        const mk = (entry) =>
            device.createComputePipeline({ label: `${this.label}-${entry}`, layout: 'auto', compute: { module: mlpModule, entryPoint: entry } });
        this.harmPipe = mk('harm');
        this.linPipe = mk('linear');
        const linU = (inOff, wOff, bOff, outOff, nIn, nOut, act) =>
            new Uint32Array([inOff, wOff, bOff, outOff, nIn, nOut, act, K, 0, 0, 0, 0]);
        this.harmU = uniform('harm-u', linU(0, 0, 0, 0, 0, 0, 0, K));
        const steps = [
            linU(vOff.harm, off.w0, off.b0, vOff.h1, 2 * K, style, 1),
            linU(vOff.h1, off.w1, off.b1, vOff.h2, style, style, 1),
            linU(vOff.h2, off.w2, off.b2, vOff.s, style, style, 0),
            linU(vOff.s, off.aff, off.affB, vOff.film, style, filmRows, 0),
        ];
        const mlpBG = (pipe, u, weights = true) =>
            device.createBindGroup({
                layout: pipe.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: u } },
                    { binding: 1, resource: { buffer: this.V } },
                    ...(weights ? [{ binding: 2, resource: { buffer: this.W } }] : []),
                ],
            });
        this.harmBG = mlpBG(this.harmPipe, this.harmU, false); // `harm` reads no weights
        this.linSteps = steps.map((words, i) => ({
            bg: mlpBG(this.linPipe, uniform(`lin${i}-u`, words)),
            n: words[5],
        }));

        // ---- activations, ping-ponged; the constant grid in its own buffer (HWC)
        const constT = get('const').data; // [1][C0][base][base]
        const C0 = channels[0];
        const constHWC = new Float32Array(base * base * C0);
        for (let c = 0; c < C0; c++) for (let p = 0; p < base * base; p++) constHWC[p * C0 + c] = constT[c * base * base + p];
        this.constBuf = buffer('const', constHWC);
        const res = channels.map((_, l) => base * 2 ** l);
        const words = channels.map((c, l) => res[l] * res[l] * c);
        const sizeA = Math.max(...words.filter((_, l) => l % 2 === 0)) * 4;
        const sizeB = Math.max(...words.filter((_, l) => l % 2 === 1)) * 4;
        this.act = [buffer('act-a', sizeA, S | GPUBufferUsage.COPY_SRC), buffer('act-b', sizeB, S | GPUBufferUsage.COPY_SRC)];

        // ---- output slots: image + luminance
        this.slots = [0, 1].map((k) => {
            const texture = device.createTexture({
                label: `${this.label}-image-${k}`,
                size: [size, size],
                format: this.outFormat,
                usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
            });
            const lumaTexture = this.luma
                ? device.createTexture({
                      label: `${this.label}-luma-${k}`,
                      size: [this.lumaSize, this.lumaSize],
                      format: 'rgba16float',
                      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
                  })
                : null;
            return { texture, view: texture.createView(), lumaTexture, lumaView: lumaTexture?.createView(), theta: NaN };
        });
        this.dbg = buffer('debug', size * size * 16, S | GPUBufferUsage.COPY_SRC);

        // ---- conv layers
        const postModule = device.createShaderModule({ label: `${this.label}-post`, code: postWGSL(m.out, this.outFormat) });
        this.postPipe = device.createComputePipeline({ label: `${this.label}-post`, layout: 'auto', compute: { module: postModule, entryPoint: 'post' } });
        this.rgbPipe = device.createComputePipeline({ label: `${this.label}-rgb`, layout: 'auto', compute: { module: postModule, entryPoint: 'rgb' } });
        const convPipes = new Map();
        const convPipe = (up, oc4) => {
            const key = `${up}-${oc4}`;
            if (!convPipes.has(key)) {
                const module = device.createShaderModule({ label: `${this.label}-conv-${key}`, code: (up ? convUpWGSL : conv3WGSL)(oc4) });
                convPipes.set(key, device.createComputePipeline({ label: `${this.label}-conv-${key}`, layout: 'auto', compute: { module, entryPoint: 'conv' } }));
            }
            return convPipes.get(key);
        };
        this.debugFlag = [];
        this.layers = channels.map((cout, l) => {
            const up = l > 0;
            const cin = up ? channels[l - 1] : C0;
            const wT = get(`layers.${l}.conv.weight`).data; // [cout][cin][3][3]
            const wLayout = up ? foldUp(wT, cout, cin) : plain3(wT, cout, cin);
            const wBuf = buffer(`conv${l}-w`, wLayout);
            const bBuf = buffer(`conv${l}-b`, get(`layers.${l}.conv.bias`).data);
            const cout4 = cout / 4;
            const oc4 = groupSize(cout4, this.maxGroup);
            const groups = cout4 / oc4;
            const rin = up ? res[l - 1] : res[0];
            const rout = res[l];
            const pipe = convPipe(up, oc4);
            const src = l === 0 ? this.constBuf : this.act[(l - 1) % 2];
            const dst = this.act[l % 2];
            const cu = uniform(`conv${l}-u`, new Uint32Array([rin, rin, rout, rout, cin, cout, groups, 0]));
            const convBG = device.createBindGroup({
                layout: pipe.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: cu } },
                    { binding: 1, resource: { buffer: src } },
                    { binding: 2, resource: { buffer: dst } },
                    { binding: 3, resource: { buffer: wBuf } },
                    { binding: 4, resource: { buffer: bBuf } },
                ],
            });
            const last = l === L - 1;
            const qWords = new Uint32Array([rout, rout, cout, this.filmOff[l], off.rgb, 0, m.norm ? 1 : 0, 0]);
            const qu = uniform(`post${l}-u`, qWords);
            if (last) this.debugFlag = [qu, qWords];
            const postPipe = last ? this.rgbPipe : this.postPipe;
            // the last layer writes the image: one bind group per output slot
            const postBGs = (last ? this.slots : [null]).map((slot) =>
                device.createBindGroup({
                    layout: postPipe.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: qu } },
                        { binding: 1, resource: { buffer: dst } },
                        { binding: 2, resource: { buffer: this.V } },
                        ...(last
                            ? [
                                  { binding: 3, resource: { buffer: this.W } },
                                  { binding: 4, resource: slot.view },
                                  { binding: 5, resource: { buffer: this.dbg } },
                              ]
                            : []), // `post` reads no weights and writes no texture
                    ],
                })
            );
            const wg = up ? [Math.ceil(rin / 8), Math.ceil(rin / 8), 4 * groups] : [Math.ceil(rout / 8), Math.ceil(rout / 8), groups];
            return { oc4, pipe, convBG, postPipe, postBGs, wg, postWg: [Math.ceil(rout / 8), Math.ceil(rout / 8), 1], dst, words: words[l] };
        });

        this.thetaWords = new ArrayBuffer(48);
        if (!this.luma) return;
        const lumaModule = device.createShaderModule({ label: `${this.label}-luma`, code: LUMA_WGSL });
        this.lumaPipe = device.createComputePipeline({ label: `${this.label}-luma`, layout: 'auto', compute: { module: lumaModule, entryPoint: 'luma' } });
        this.lumaBGs = this.slots.map((slot) =>
            device.createBindGroup({
                layout: this.lumaPipe.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: slot.view },
                    { binding: 1, resource: slot.lumaView },
                ],
            })
        );
    }

    // Record the network for `theta` (turns around the loop) into `encoder`. stopAfter: debug, run only
    // layers 0..stopAfter (their output is then in act[stopAfter % 2], after FiLM and leaky ReLU).
    run(encoder, theta, { stopAfter = Infinity, slot = 0 } = {}) {
        const { device } = this.gpu;
        const u = new Uint32Array(this.thetaWords);
        u.set([0, 0, 0, 0, 0, 0, 0, this.meta.K]);
        new Float32Array(this.thetaWords)[8] = ((theta % 1) + 1) % 1;
        device.queue.writeBuffer(this.harmU, 0, this.thetaWords);
        const pass = encoder.beginComputePass({ label: `${this.label}-run` });
        pass.setPipeline(this.harmPipe);
        pass.setBindGroup(0, this.harmBG);
        pass.dispatchWorkgroups(Math.ceil(this.meta.K / 64));
        pass.setPipeline(this.linPipe);
        for (const s of this.linSteps) {
            pass.setBindGroup(0, s.bg);
            pass.dispatchWorkgroups(Math.ceil(s.n / 64));
        }
        this.layers.forEach((L, l) => {
            if (l > stopAfter) return;
            pass.setPipeline(L.pipe);
            pass.setBindGroup(0, L.convBG);
            pass.dispatchWorkgroups(...L.wg);
            pass.setPipeline(L.postPipe);
            pass.setBindGroup(0, L.postBGs[Math.min(slot, L.postBGs.length - 1)]);
            pass.dispatchWorkgroups(...L.postWg);
        });
        if (this.luma && stopAfter >= this.layers.length - 1) {
            pass.setPipeline(this.lumaPipe);
            pass.setBindGroup(0, this.lumaBGs[slot]);
            pass.dispatchWorkgroups(Math.ceil(this.lumaSize / 8), Math.ceil(this.lumaSize / 8));
        }
        pass.end();
        this.lastTheta = theta;
        this.slots[slot].theta = theta;
    }

    // ---- tests

    async #read(buffer, bytes) {
        const { device } = this.gpu;
        const read = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(buffer, 0, read, 0, bytes);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(read.getMappedRange().slice(0));
        read.destroy();
        return out;
    }

    // float RGB in -1..1 (HWC, 3 channels) straight from the last layer, before 8-bit quantisation
    async readback(theta) {
        const { device } = this.gpu;
        const [qu, qWords] = this.debugFlag;
        qWords[5] = 1;
        device.queue.writeBuffer(qu, 0, qWords);
        const enc = device.createCommandEncoder();
        this.run(enc, theta);
        device.queue.submit([enc.finish()]);
        qWords[5] = 0;
        device.queue.writeBuffer(qu, 0, qWords);
        const n = this.meta.size * this.meta.size;
        const f = await this.#read(this.dbg, n * 16);
        const rgb = new Float32Array(n * 3);
        for (let i = 0; i < n; i++) {
            rgb[i * 3] = f[i * 4];
            rgb[i * 3 + 1] = f[i * 4 + 1];
            rgb[i * 3 + 2] = f[i * 4 + 2];
        }
        return rgb;
    }

    // mean and mean |x| of each layer's output (after FiLM + leaky ReLU) and of the style vector
    async layerStats(theta) {
        const out = [];
        for (let l = 0; l < this.layers.length - 1; l++) {
            const enc = this.gpu.device.createCommandEncoder();
            this.run(enc, theta, { stopAfter: l });
            this.gpu.device.queue.submit([enc.finish()]);
            const f = await this.#read(this.layers[l].dst, this.layers[l].words * 4);
            let s = 0;
            let a = 0;
            for (let i = 0; i < f.length; i++) {
                s += f[i];
                a += Math.abs(f[i]);
            }
            out.push({ mean: s / f.length, absmean: a / f.length });
        }
        const V = await this.#read(this.V, (2 * this.meta.K + 3 * this.meta.style) * 4);
        const sv = V.subarray(2 * this.meta.K + 2 * this.meta.style);
        let s = 0;
        let a = 0;
        for (const x of sv) {
            s += x;
            a += Math.abs(x);
        }
        return { layers: out, style_mean: s / sv.length, style_absmean: a / sv.length };
    }

    // GPU ms per run: n runs in one submission, timed to completion
    async bench(n = 20) {
        const { device } = this.gpu;
        await device.queue.onSubmittedWorkDone();
        const enc = device.createCommandEncoder();
        for (let i = 0; i < n; i++) this.run(enc, i / n);
        const t = performance.now();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        return (performance.now() - t) / n;
    }

    destroy() {
        for (const b of [this.W, this.V, this.constBuf, ...(this.act ?? []), this.dbg]) b?.destroy();
        for (const slot of this.slots ?? []) {
            slot.texture.destroy();
            slot.lumaTexture?.destroy();
        }
        this.ready = false;
    }
}

// torch [cout][cin][3][3] -> [ky][kx][ci][co]
function plain3(w, cout, cin) {
    const out = new Float32Array(9 * cin * cout);
    for (let co = 0; co < cout; co++)
        for (let ci = 0; ci < cin; ci++)
            for (let k = 0; k < 9; k++) out[(k * cin + ci) * cout + co] = w[(co * cin + ci) * 9 + k];
    return out;
}

// torch [cout][cin][3][3] -> folded [parity py*2+px][ty][tx][ci][co]. Output row 2y+py reads source
// rows y-1+py+ty; kernel rows fold as parity 0: {0}, {1,2}; parity 1: {0,1}, {2} (same for columns).
const FOLD = [
    [[0], [1, 2]],
    [[0, 1], [2]],
];
function foldUp(w, cout, cin) {
    const out = new Float32Array(16 * cin * cout);
    for (let py = 0; py < 2; py++)
        for (let px = 0; px < 2; px++)
            for (let ty = 0; ty < 2; ty++)
                for (let tx = 0; tx < 2; tx++) {
                    const tap = (py * 2 + px) * 4 + ty * 2 + tx;
                    for (let co = 0; co < cout; co++)
                        for (let ci = 0; ci < cin; ci++) {
                            let s = 0;
                            for (const ky of FOLD[py][ty]) for (const kx of FOLD[px][tx]) s += w[(co * cin + ci) * 9 + ky * 3 + kx];
                            out[(tap * cin + ci) * cout + co] = s;
                        }
                }
    return out;
}
