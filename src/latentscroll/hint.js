// A small "SCROLL" label that follows the mouse (or pen), after the CLOSE hint on dougl: Geist Mono,
// 11px, uppercase, 14px below-right of the pointer. Each time it shows, its letters appear one at a
// time in a random order (at most `step` ms apart, `ms` in all); hidden, it fades as a whole. Touch
// gets no hint. The page decides when it should be on (here: not while the walk is being scrolled).

export class CursorHint {
    constructor(text, { step = 45, ms = 400 } = {}) {
        this.text = text;
        this.step = step;
        this.ms = ms;
        this.want = true; // the page's say
        this.inside = false; // a mouse or pen is over the window
        this.on = false;
        this.el = document.createElement('span');
        this.el.className = 'cursor-hint';
        this.el.setAttribute('aria-hidden', 'true');
        document.body.appendChild(this.el);

        const move = (e) => {
            if (e.pointerType === 'touch') return;
            this.el.style.translate = `${e.clientX}px ${e.clientY}px`;
            this.inside = true;
            this.sync();
        };
        const out = (e) => {
            if (e.relatedTarget) return; // still inside the window
            this.inside = false;
            this.sync();
        };
        addEventListener('pointermove', move, { passive: true });
        document.addEventListener('mouseout', out);
        this.removeListeners = () => {
            removeEventListener('pointermove', move);
            document.removeEventListener('mouseout', out);
        };
    }

    set(want) {
        if (want === this.want) return;
        this.want = want;
        this.sync();
    }

    sync() {
        const on = this.want && this.inside;
        if (on === this.on) return;
        this.on = on;
        if (on) this.reveal();
        this.el.toggleAttribute('data-on', on);
    }

    // the letters again, in a fresh random order
    reveal() {
        const n = this.text.length;
        const gap = n > 1 ? Math.min(this.step, this.ms / (n - 1)) : 0;
        const slots = Array.from({ length: n }, (_, i) => i);
        for (let i = n - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [slots[i], slots[j]] = [slots[j], slots[i]];
        }
        this.el.replaceChildren(
            ...[...this.text].map((c, i) => {
                const s = document.createElement('span');
                s.className = 'c';
                s.style.setProperty('--d', `${Math.round(slots[i] * gap)}ms`);
                s.textContent = c;
                return s;
            })
        );
    }

    destroy() {
        this.removeListeners();
        this.el.remove();
    }
}
