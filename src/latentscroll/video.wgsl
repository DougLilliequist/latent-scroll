// validate-prepend: ../../lib/dgpu/src/core/engine.wgsl
// The decoded walk on the fullscreen quad, in a centred square framed in black:
// the two neighbouring frames crossfaded by `weights`; the third slot holds the
// prefetched frame and usually weighs nothing (see videowalk.js).
//
// With a side-by-side stream (colour left, Depth Pro 2 height right) the image
// is a heightfield and the pixel is found by parallax occlusion mapping: a ray
// from an eye `eyeDist` image widths above the plane (at `eye` in image uv)
// marches down through the height (white = near = top), first coarsely, then a
// linear refine between the last two steps. Height and colour are read from the
// same crossfaded frames, so the relief glides with the walk.
//
// The height comes from the side-by-side stream (hsrc 1); for the student network's image,
// from its box-averaged luminance mapped lumaLo..lumaHi -> 0..1 (hsrc 2, a cheap stand-in
// where bright reads as near), or from the depth student, a second small net trained on the
// Depth Pro height (hsrc 3, in tLuma / tLumaB, used as is).
//
// Height fade (Depth Pro height only): the colour fades to black with the height where the ray lands,
// from fadeLo (black) to fadeHi (full colour). The face sits high and stays
// untouched; the streaks POM smears down steep walls fall toward the backdrop
// and so dim as they drop.

struct Uniforms {
    resolution: vec2f,
    size: f32,       // square side as a share of the canvas's shorter side
    weights: vec3f,  // blend of the three frame slots (sums to 1)
    sbs: f32,        // 1: frames are colour | height side by side
    pom: f32,        // 1: raymarch the height (needs sbs)
    depthScale: f32, // relief depth, in image widths
    steps: f32,      // coarse march steps
    eye: vec2f,      // eye above the image, in image uv (0.5 = centred)
    eyeDist: f32,    // eye height above the plane, in image widths
    texel: f32,      // 1 / frame texture width
    fade: f32,       // 1: fade to black by height
    fadeLo: f32,     // height that is black
    fadeHi: f32,     // height at full colour
    hsrc: f32,       // height source: 0 none, 1 the stream's height half, 2 luminance, 3 depth net (tLuma)
    lumaLo: f32,     // luminance at height 0
    lumaHi: f32,     // luminance at height 1
    reveal: f32,     // 0..1: the intro fade from black
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var tFrameA: texture_2d<f32>;
@group(0) @binding(2) var tFrameB: texture_2d<f32>;
@group(0) @binding(3) var tFrameC: texture_2d<f32>;
@group(0) @binding(4) var frameSampler: sampler;
@group(0) @binding(5) var tLuma: texture_2d<f32>;   // luminance of frame A (student only)
@group(0) @binding(6) var tLumaB: texture_2d<f32>;  // ... and of frame B

struct Vertex {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
}

struct VertexOutput {
    @builtin(position) position: vec4f,
}

@vertex
fn vs(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4f(v.position, 1.0);
    return out;
}

fn blended(t: vec2f) -> vec4f {
    let w = uniforms.weights;
    var c = textureSampleLevel(tFrameA, frameSampler, t, 0.0) * w.x;
    if (w.y > 0.0) { c += textureSampleLevel(tFrameB, frameSampler, t, 0.0) * w.y; }
    if (w.z > 0.0) { c += textureSampleLevel(tFrameC, frameSampler, t, 0.0) * w.z; }
    return c;
}

// image uv -> texture uv of the colour half / the height half, kept a texel off the
// seam so linear filtering never mixes the two halves
fn colourUV(st: vec2f) -> vec2f {
    if (uniforms.sbs < 0.5) { return st; }
    return vec2f(min(st.x * 0.5, 0.5 - uniforms.texel), st.y);
}

fn heightAt(st: vec2f) -> f32 {
    if (any(st < vec2f(0.0)) || any(st > vec2f(1.0))) { return 0.0; }
    if (uniforms.hsrc > 2.5) {
        let w = uniforms.weights;
        var h = textureSampleLevel(tLuma, frameSampler, st, 0.0).r * w.x;
        if (w.y > 0.0) { h += textureSampleLevel(tLumaB, frameSampler, st, 0.0).r * w.y; }
        return h / max(w.x + w.y, 1e-6);
    }
    if (uniforms.hsrc > 1.5) {
        let w = uniforms.weights;
        var l = textureSampleLevel(tLuma, frameSampler, st, 0.0).r * w.x;
        if (w.y > 0.0) { l += textureSampleLevel(tLumaB, frameSampler, st, 0.0).r * w.y; }
        l /= max(w.x + w.y, 1e-6);
        let h = clamp((l - uniforms.lumaLo) / max(uniforms.lumaHi - uniforms.lumaLo, 1e-3), 0.0, 1.0);
        // bright shoulders reach the frame's edge: let the height fall to the floor over the last
        // few percent, so rays don't drop off a cliff at the border
        let edge = min(st, vec2f(1.0) - st);
        return h * smoothstep(0.0, 0.04, edge.x) * smoothstep(0.0, 0.04, edge.y);
    }
    return blended(vec2f(max(0.5 + st.x * 0.5, 0.5 + uniforms.texel), st.y)).r;
}

@fragment
fn fs(in: VertexOutput) -> @location(0) vec4f {
    let side = min(uniforms.resolution.x, uniforms.resolution.y) * uniforms.size;
    let origin = 0.5 * (uniforms.resolution - side);
    let st0 = (in.position.xy - origin) / side;
    if (any(st0 < vec2f(0.0)) || any(st0 >= vec2f(1.0))) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    var st = st0;
    if (uniforms.pom > 0.5 && uniforms.hsrc > 0.5) {
        // st(h) = st0 + dir * (1 - h): moving down the ray drifts away from the eye
        let dir = (st0 - uniforms.eye) * (uniforms.depthScale / uniforms.eyeDist);
        let n = max(uniforms.steps, 1.0);
        let dh = 1.0 / n;
        var hRay = 1.0;
        var prevRay = 1.0;
        var prevGap = 1.0 - heightAt(st0);
        st = st0;
        for (var i = 0; i < 256; i++) {
            if (f32(i) >= n) { break; }
            let gap = hRay - heightAt(st);
            if (gap <= 0.0) {
                // between the previous step (above the surface) and this one (below it)
                let t = prevGap / max(prevGap - gap, 1e-5);
                let hHit = mix(prevRay, hRay, t);
                st = st0 + dir * (1.0 - hHit);
                break;
            }
            prevGap = gap;
            prevRay = hRay;
            hRay -= dh;
            st = st0 + dir * (1.0 - hRay);
        }
        if (any(st < vec2f(0.0)) || any(st > vec2f(1.0))) {
            return vec4f(0.0, 0.0, 0.0, 1.0);
        }
    }

    var c = blended(colourUV(st)).rgb;
    // the fade range is set in Depth Pro heights: the stream's and the depth net's, not luminance
    if (uniforms.fade > 0.5 && uniforms.hsrc > 0.5 && (uniforms.hsrc < 1.5 || uniforms.hsrc > 2.5)) {
        c *= smoothstep(uniforms.fadeLo, uniforms.fadeHi, heightAt(st));
    }
    return vec4f(c * uniforms.reveal, 1.0);
}
