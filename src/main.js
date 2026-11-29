import { LatentScroll } from './latentscroll/latentscroll.js';

if (!navigator.gpu) {
    document.getElementById('nogpu').style.display = 'grid';
} else {
    const scroll = new LatentScroll({ el: document.getElementById('canvas') });
    addEventListener('resize', () => scroll.handleResize?.());
}
