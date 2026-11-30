// A small "SCROLL" label centred below the portrait, in the type of the CLOSE hint on dougl: Geist
// Mono, 11px, uppercase. Its letters appear one at a time in a random order (at most `step` ms apart,
// `ms` in all). remove() fades it out and then takes it out of the page for good. Devices without a
// hovering pointer (touch) get no hint: the walk is driven by the wheel.
//
// Its place comes from index.html's CSS: the portrait is a square of side min(width, height) * size
// at the centre of the window, and --portrait-size carries `size`.

export class ScrollHint {
    constructor(text, { size = 0.55, step = 45, ms = 400 } = {}) {
        this.el = document.createElement('span');
        this.el.className = 'scroll-hint';
        this.el.setAttribute('aria-hidden', 'true');
        document.documentElement.style.setProperty('--portrait-size', String(size));
        const n = text.length;
        const gap = n > 1 ? Math.min(step, ms / (n - 1)) : 0;
        const slots = Array.from({ length: n }, (_, i) => i);
        for (let i = n - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [slots[i], slots[j]] = [slots[j], slots[i]];
        }
        this.el.replaceChildren(
            ...[...text].map((c, i) => {
                const s = document.createElement('span');
                s.className = 'c';
                s.style.setProperty('--d', `${Math.round(slots[i] * gap)}ms`);
                s.textContent = c;
                return s;
            })
        );
        document.body.appendChild(this.el);
    }

    // fade out, then gone
    remove() {
        const el = this.el;
        if (!el) return;
        this.el = null;
        const done = () => el.remove();
        if (getComputedStyle(el).transitionDuration === '0s') return done();
        el.addEventListener('transitionend', done, { once: true });
        setTimeout(done, 1000); // in case the transition never runs
        el.setAttribute('data-off', '');
    }

    destroy() {
        this.el?.remove();
        this.el = null;
    }
}
