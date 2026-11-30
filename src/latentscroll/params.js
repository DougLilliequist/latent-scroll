// Defaults; any key can be overridden from the URL, e.g. ?drift=1&pomDepth=0.1
export const defaults = {
    // source of the walk: the distilled student network (6 MB, computed per frame) instead of the
    // decoded video (~100 MB, not in the repo: see README)
    student: true,
    // the net takes ~12 ms on an M1 Pro: run it every Nth frame, aimed where the walk will be, and
    // crossfade the last two images in between (1 = every frame)
    studentEvery: 2,
    // the student's height: a second small net trained on the Depth Pro height (256px, ~2-5 ms), or
    // with it off, the image's luminance box-averaged to 128^2
    depthNet: true,
    lumaLo: 0.05, // luminance at height 0
    lumaHi: 0.8, // luminance at height 1

    // walk
    theta0: 0, // where the walk starts, 0..1 around the loop
    drift: 0.17, // walk speed: playback rate in seconds of footage per second (1 = real time, 0 = hold)
    scrollPush: 4, // seconds of footage per 1000 px scrolled
    scrollGlide: 0.6, // seconds for scroll momentum to fade (1/e)
    blend: true, // video: crossfade neighbouring frames
    size: 0.55, // image side as a share of the window's shorter side

    // intro: the portrait fades in from black once its networks are loaded, then the SCROLL hint shows
    introFade: 1.6, // seconds of the fade-in
    introHint: 0.4, // seconds after the fade-in before the hint

    // depth (POM): the image as a heightfield, raymarched from an eye above it
    pom: true,
    pomDepth: 0.16, // relief depth in image widths
    pomSteps: 48, // coarse march steps (a linear refine follows)
    pomEyeDist: 1.2, // eye height above the image, in image widths
    pomFollow: 0.6, // how far the eye follows the pointer
    pomSway: 0, // slow automatic eye sway

    // fade to black by the height the ray lands on (Depth Pro heights): the face (~0.6-0.87) stays,
    // streaks sliding down toward the backdrop (0) dim as they drop
    fade: true,
    fadeLo: 0.15,
    fadeHi: 0.55,
};
