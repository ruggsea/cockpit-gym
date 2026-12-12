// Canvas textures for look/chicken.js, and a small reference-counted cache so that two fighters
// (and rebuilt fighters) share textures and geometry.
import * as THREE from 'three';

const cache = new Map();   // key -> {value, refs, free}
export function acquire(key, make, free) {
  let e = cache.get(key);
  if (!e) { e = {value: make(), refs: 0, free}; cache.set(key, e); }
  e.refs++;
  return e.value;
}
export function release(key) {
  const e = cache.get(key);
  if (!e) return;
  if (--e.refs <= 0) { cache.delete(key); e.free(e.value); }
}
const freeTex = t => t.dispose();

function canvasTex(w, h, paint) {
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  paint(cv.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 4;
  return t;
}

// One tile holds two staggered rows of two feathers. Rows overlap like roof tiles, tips down.
function featherRows(g, S, each) {
  const h = S / 2;
  for (let r = 2; r >= -1; r--) for (let c = -1; c <= 2; c++) {
    const cx = c * h + h / 2 + (r & 1 ? h / 2 : 0), y0 = r * h;
    g.save();
    g.beginPath();
    g.moveTo(cx - h / 2, y0 - 6);
    g.lineTo(cx - h / 2, y0 + h * 0.5);
    g.bezierCurveTo(cx - h / 2, y0 + h * 1.0, cx - h * 0.2, y0 + h * 1.18, cx, y0 + h * 1.2);
    g.bezierCurveTo(cx + h * 0.2, y0 + h * 1.18, cx + h / 2, y0 + h * 1.0, cx + h / 2, y0 + h * 0.5);
    g.lineTo(cx + h / 2, y0 - 6);
    g.closePath();
    each(g, cx, y0, h);
    g.restore();
  }
}

// k is the strength of the painted detail: 1 on the torso, lower on limbs and head.
const PATTERNS = {
  // soft plumage: white feathers, a faint shadow under each row; the vertex colour gives the hue.
  // The darkest point is about 12 % below white at k = 1.
  scallop(g, S, k) {
    g.fillStyle = '#fff'; g.fillRect(0, 0, S, S);
    const top = Math.round(255 * (1 - 0.1 * k));
    featherRows(g, S, (g, cx, y0, h) => {
      const gr = g.createLinearGradient(0, y0, 0, y0 + h * 1.2);
      gr.addColorStop(0, `rgb(${top},${top},${top})`); gr.addColorStop(0.5, '#fcfcfc'); gr.addColorStop(1, '#ffffff');
      g.fillStyle = gr; g.fill();
      g.strokeStyle = `rgba(0,0,0,${0.07 * k})`; g.lineWidth = S / 36; g.stroke();
    });
  },
  // down: the same, with short soft strokes
  fluff(g, S, k) {
    PATTERNS.scallop(g, S, k * 0.8);
    let s = 7;
    const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
    g.strokeStyle = `rgba(0,0,0,${0.07 * k})`; g.lineWidth = S / 80; g.lineCap = 'round';
    for (let i = 0; i < 60; i++) {
      const x = rnd() * S, y = rnd() * S, l = S * (0.05 + rnd() * 0.06), q = (rnd() - 0.5) * l;
      for (const dx of [-S, 0, S]) for (const dy of [-S, 0, S]) {
        g.beginPath(); g.moveTo(x + dx, y + dy); g.quadraticCurveTo(x + dx + q, y + dy + l / 2, x + dx, y + dy + l); g.stroke();
      }
    }
  },
  // Barred Rock: fine, broken, uneven grey bars across every feather
  barred(g, S) {
    g.fillStyle = '#f4f2ec'; g.fillRect(0, 0, S, S);
    let s = 11;
    const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
    featherRows(g, S, (g, cx, y0, h) => {
      g.fillStyle = '#f4f2ec'; g.fill();
      g.save(); g.clip();
      // the same feather is drawn in several wrapped copies: seed by its place in the tile
      s = 11 + ((Math.round(cx / h * 2) + 8) % 4) * 97 + ((Math.round(y0 / h) + 4) % 2) * 389;
      g.lineCap = 'round';
      for (let b = 0; b < 6; b++) {
        const y = y0 + h * (0.12 + b * 0.19 + (rnd() - 0.5) * 0.06), sag = h * (0.1 + rnd() * 0.1), wd = h * (0.045 + rnd() * 0.035);
        const x0 = cx - h * (0.5 - rnd() * 0.12), x1 = cx + h * (0.5 - rnd() * 0.12);
        g.strokeStyle = `rgba(52,52,60,${0.6 + rnd() * 0.3})`; g.lineWidth = wd;
        g.beginPath(); g.moveTo(x0, y - sag * 0.4); g.quadraticCurveTo(cx + (rnd() - 0.5) * h * 0.2, y + sag, x1, y - sag * 0.4); g.stroke();
      }
      g.restore();
      g.strokeStyle = 'rgba(0,0,0,0.1)'; g.lineWidth = S / 60; g.stroke();
    });
  },
  // Black Australorp: near-black feathers, beetle-green rim
  sheen(g, S, k) {
    g.fillStyle = '#1d2028'; g.fillRect(0, 0, S, S);
    featherRows(g, S, (g, cx, y0, h) => {
      const gr = g.createLinearGradient(0, y0, 0, y0 + h * 1.2);
      gr.addColorStop(0, '#15161c'); gr.addColorStop(0.75, '#20232c'); gr.addColorStop(0.93, k > 0.6 ? '#1f4a3c' : '#1d3530'); gr.addColorStop(1, k > 0.6 ? '#2f9a70' : '#256e55');
      g.fillStyle = gr; g.fill();
      g.strokeStyle = k > 0.6 ? 'rgba(47,154,112,0.8)' : 'rgba(47,154,112,0.4)'; g.lineWidth = S / 80; g.stroke();
    });
  },
};

export const featherKey = (pattern, soft = false) => 'chicken/feather/' + pattern + (soft ? '/soft' : '');
export function featherTex(pattern, soft = false) {
  return acquire(featherKey(pattern, soft), () => canvasTex(256, 256, g => PATTERNS[pattern](g, 256, soft ? 0.45 : 1)), freeTex);
}

export const gradientKey = 'chicken/gradient';
/** Three flat steps for MeshToonMaterial: shade below the terminator, a narrow half tone, then light. */
export function gradientTex() {
  return acquire(gradientKey, () => {
    const steps = [138, 138, 138, 138, 138, 200, 255, 255, 255, 255], d = new Uint8Array(steps.length * 4);
    steps.forEach((v, i) => d.set([v, v, v, 255], i * 4));
    const t = new THREE.DataTexture(d, steps.length, 1, THREE.RGBAFormat);
    t.minFilter = t.magFilter = THREE.NearestFilter;
    t.generateMipmaps = false;
    t.needsUpdate = true;
    return t;
  }, freeTex);
}

const hex = c => '#' + new THREE.Color().setRGB(c[0], c[1], c[2]).getHexString();   // linear in, sRGB hex out
const shade = (c, k) => hex([c[0] * k, c[1] * k, c[2] * k]);

export const maskKey = (accent, face) => 'chicken/mask/' + hex(accent) + hex(face);
/**
 * Luchador mask for the skull. u = 0 is the front of the head and wraps; v runs bottom to top.
 * Eyes sit at u = 0.125 and 0.875. `accent` and `face` are linear [r, g, b].
 */
export function maskTex(accent, face, eyeV) {
  return acquire(maskKey(accent, face), () => canvasTex(512, 256, (g, W, H) => {
    g.fillStyle = hex(accent); g.fillRect(0, 0, W, H);
    // flames rising from the neck line, drawn twice so that they wrap
    const flame = (x0, wd, ht, colr) => {
      g.fillStyle = colr;
      for (const dx of [-W, 0, W]) {
        const x = x0 + dx;
        g.beginPath(); g.moveTo(x - wd, H);
        g.bezierCurveTo(x - wd, H - ht * 0.5, x - wd * 0.1, H - ht * 0.55, x - wd * 0.25, H - ht);
        g.bezierCurveTo(x + wd * 0.5, H - ht * 0.6, x + wd * 0.3, H - ht * 0.4, x + wd, H);
        g.fill();
      }
    };
    for (let i = 0; i < 8; i++) flame((i + 0.5) * W / 8, W / 13, H * (i % 2 ? 0.42 : 0.6), '#F4ECDD');
    for (let i = 0; i < 8; i++) flame((i + 0.5) * W / 8, W / 24, H * (i % 2 ? 0.27 : 0.4), '#F2B632');
    // crest stripe over the top
    g.fillStyle = shade(accent, 0.55); g.fillRect(0, 0, W, H * 0.12);
    // eye holes and beak hole
    const y = H * (1 - eyeV);
    for (const u of [0.125, 0.875]) for (const dx of [-W, 0, W]) {
      const x = u * W + dx, s = u < 0.5 ? 1 : -1;
      g.save(); g.translate(x, y); g.rotate(s * 0.35);
      g.beginPath(); g.ellipse(0, 0, W * 0.085, H * 0.15, 0, 0, 7);
      g.fillStyle = '#15110E'; g.fill();
      g.beginPath(); g.ellipse(0, 0, W * 0.07, H * 0.12, 0, 0, 7);
      g.fillStyle = hex(face); g.fill();
      g.restore();
    }
    for (const dx of [0, W]) {
      g.beginPath(); g.ellipse(dx, H * 0.56, W * 0.05, H * 0.15, 0, 0, 7);
      g.fillStyle = '#15110E'; g.fill();
      g.beginPath(); g.ellipse(dx, H * 0.56, W * 0.038, H * 0.12, 0, 0, 7);
      g.fillStyle = hex(face); g.fill();
    }
  }), freeTex);
}
