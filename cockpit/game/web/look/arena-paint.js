// Cockpit arena: every texture, drawn on a canvas at build time. No external assets.
import * as THREE from 'three';

export const PAL = {
  ink: '#15110E', night: '#141B33', plum: '#3A2A4A', haze: '#2B3350', ember: '#E8824A',
  earthLit: '#B9855A', earthShade: '#8C5E3C', chalk: '#F1E6D0', timber: '#6E4A2E',
  bamboo: '#C9A15E', lanternCore: '#FFC56B', lanternGlow: '#FF9A3D', key: '#FFD9A0',
  moon: '#7FA0FF', bone: '#F4ECDD',
};

// Small seeded generator, so the arena is the same on every load.
export function rng(seed) {
  let a = seed >>> 0;
  const f = () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  f.range = (lo, hi) => lo + (hi - lo) * f();
  f.pick = arr => arr[Math.floor(f() * arr.length)];
  f.gauss = () => (f() + f() + f() + f() - 2) / 2;      // roughly -1..1, bell shaped
  return f;
}

function canvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return [c, c.getContext('2d')];
}

function tex(c, o = {}) {
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  if (o.repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  if (o.repeatS) t.wrapS = THREE.RepeatWrapping;
  t.anisotropy = o.aniso || 4;
  t.needsUpdate = true;
  return t;
}

// Draw fn at (x, y) and at its wrapped copies, so a tile has no seam.
function wrapped(g, S, x, y, pad, fn) {
  for (const dx of [-S, 0, S]) for (const dy of [-S, 0, S]) {
    const X = x + dx, Y = y + dy;
    if (X < -pad || X > S + pad || Y < -pad || Y > S + pad) continue;
    fn(X, Y);
  }
}

// ---- floor -----------------------------------------------------------------------------------
// Tiling packed earth. One tile covers 3 m.
export function earthTile() {
  const S = 1024, [c, g] = canvas(S, S), r = rng(11);
  g.fillStyle = '#AE7E53';
  g.fillRect(0, 0, S, S);
  for (let i = 0; i < 260; i++) {           // soft blotches, light and dark
    const x = r() * S, y = r() * S, rad = r.range(40, 150), dark = r() < 0.55;
    wrapped(g, S, x, y, rad, (X, Y) => {
      const gr = g.createRadialGradient(X, Y, 0, X, Y, rad);
      gr.addColorStop(0, dark ? 'rgba(140,94,60,0.20)' : 'rgba(205,160,116,0.16)');
      gr.addColorStop(1, dark ? 'rgba(140,94,60,0)' : 'rgba(205,160,116,0)');
      g.fillStyle = gr;
      g.fillRect(X - rad, Y - rad, 2 * rad, 2 * rad);
    });
  }
  g.lineCap = 'round';
  for (let i = 0; i < 520; i++) {           // dry brush strokes
    const x = r() * S, y = r() * S, a = r() * Math.PI, len = r.range(18, 70);
    g.strokeStyle = r() < 0.5 ? 'rgba(120,80,50,0.13)' : 'rgba(214,172,128,0.11)';
    g.lineWidth = r.range(3, 9);
    wrapped(g, S, x, y, len, (X, Y) => {
      g.beginPath();
      g.moveTo(X, Y);
      g.lineTo(X + Math.cos(a) * len, Y + Math.sin(a) * len);
      g.stroke();
    });
  }
  for (let i = 0; i < 2600; i++) {          // grit
    const x = r() * S, y = r() * S, s = r.range(1, 2.6);
    g.fillStyle = r() < 0.6 ? 'rgba(96,62,38,0.22)' : 'rgba(226,190,150,0.20)';
    wrapped(g, S, x, y, 4, (X, Y) => { g.beginPath(); g.arc(X, Y, s, 0, 7); g.fill(); });
  }
  return tex(c, {repeat: true, aniso: 8});
}

// The pit itself: scratches, straw, stray feathers, the trodden edge. Transparent elsewhere.
// Covers size x size metres around the centre.
export function pitOverlay(size, pitR) {
  const S = 2048, [c, g] = canvas(S, S), r = rng(23), k = S / size, C = S / 2;
  g.lineCap = 'round';
  // trodden edge of the pit
  for (let pass = 0; pass < 3; pass++) {
    g.beginPath();
    for (let i = 0; i <= 240; i++) {
      const a = i / 240 * Math.PI * 2;
      const rr = (pitR + 0.05 * Math.sin(a * 7 + pass) + 0.03 * Math.sin(a * 19 + pass * 2) + pass * 0.07) * k;
      const x = C + Math.cos(a) * rr, y = C + Math.sin(a) * rr;
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.strokeStyle = ['rgba(98,64,38,0.40)', 'rgba(98,64,38,0.22)', 'rgba(205,165,120,0.16)'][pass];
    g.lineWidth = [10, 22, 6][pass];
    g.stroke();
  }
  // scuffs: wide soft arcs, most of them near the middle where the fight is
  for (let i = 0; i < 150; i++) {
    const d = Math.abs(r.gauss()) * 3.4, a = r() * 7, x = C + Math.cos(a) * d * k, y = C + Math.sin(a) * d * k;
    const rad = r.range(0.15, 0.7) * k, a0 = r() * 7, sweep = r.range(0.3, 1.2);
    g.strokeStyle = r() < 0.6 ? 'rgba(112,72,44,0.16)' : 'rgba(222,184,140,0.13)';
    g.lineWidth = r.range(4, 14);
    g.beginPath();
    g.arc(x, y, rad, a0, a0 + sweep);
    g.stroke();
  }
  // three-toed scratch marks
  for (let i = 0; i < 46; i++) {
    const d = Math.abs(r.gauss()) * 3.0 + 0.2, a = r() * 7, x = C + Math.cos(a) * d * k, y = C + Math.sin(a) * d * k;
    const dir = r() * 7, len = r.range(0.10, 0.24) * k;
    g.strokeStyle = 'rgba(92,58,34,0.30)';
    g.lineWidth = 2.2;
    for (const off of [-0.22, 0, 0.22]) {
      g.beginPath();
      g.moveTo(x, y);
      g.lineTo(x + Math.cos(dir + off) * len, y + Math.sin(dir + off) * len);
      g.stroke();
    }
  }
  // straw: thin near the middle, thick along the edge of the pit
  const strawCol = ['201,161,94', '182,140,78', '224,190,128', '150,112,62'];
  for (let i = 0; i < 1500; i++) {
    const d = r() < 0.6 ? pitR + r.gauss() * 0.75 : r.range(1.3, 6.6);
    if (d < 0.9 || d > size / 2 - 0.1) continue;
    const a = r() * 7, x = C + Math.cos(a) * d * k, y = C + Math.sin(a) * d * k;
    const dir = r() * 7, len = r.range(0.05, 0.17) * k;
    g.strokeStyle = `rgba(${r.pick(strawCol)},${r.range(0.45, 0.8).toFixed(2)})`;
    g.lineWidth = r.range(1.4, 2.6);
    g.beginPath();
    g.moveTo(x, y);
    g.quadraticCurveTo(x + Math.cos(dir + 0.3) * len * 0.5, y + Math.sin(dir + 0.3) * len * 0.5,
      x + Math.cos(dir) * len, y + Math.sin(dir) * len);
    g.stroke();
  }
  // stray feathers
  const featherCol = ['#CFC3AC', '#8A3B22', '#2E2925', '#CFC3AC', '#A9784A'];
  for (let i = 0; i < 11; i++) {
    const d = r.range(1.1, 4.3), a = r() * 7, x = C + Math.cos(a) * d * k, y = C + Math.sin(a) * d * k;
    const len = r.range(0.13, 0.2) * k, w = len * 0.2;
    g.save();
    g.translate(x, y);
    g.rotate(r() * 7);
    g.fillStyle = r.pick(featherCol);
    g.globalAlpha = 0.85;
    g.beginPath();
    g.moveTo(-len / 2, 0);
    g.quadraticCurveTo(0, -w * 1.5, len / 2, 0);
    g.quadraticCurveTo(0, w * 1.1, -len / 2, 0);
    g.fill();
    g.strokeStyle = 'rgba(21,17,14,0.55)';
    g.lineWidth = 1.2;
    g.beginPath();
    g.moveTo(-len * 0.62, 0);
    g.lineTo(len / 2, 0);
    g.stroke();
    g.restore();
  }
  return tex(c, {aniso: 8});
}

// A rough chalk stroke. u runs along the line.
export function chalkStrip() {
  const W = 512, H = 48, [c, g] = canvas(W, H), r = rng(5);
  for (let i = 0; i < 9000; i++) {
    const x = r() * W, y = H / 2 + r.gauss() * H * 0.34;
    g.fillStyle = `rgba(255,255,255,${r.range(0.25, 0.9).toFixed(2)})`;
    g.fillRect(x, y, r.range(1, 4), r.range(1, 2.5));
  }
  for (let i = 0; i < 150; i++) {           // worn gaps
    g.clearRect(r() * W, r() * H, r.range(2, 9), r.range(1, 4));
  }
  const t = tex(c, {repeatS: true});
  return t;
}

// ---- surround --------------------------------------------------------------------------------
// One panel of the woven bamboo fence.
export function weave() {
  const W = 256, H = 256, [c, g] = canvas(W, H), r = rng(31);
  g.fillStyle = '#7A5C36';
  g.fillRect(0, 0, W, H);
  const rows = 12, rh = H / rows, cols = 4, cw = W / cols;
  for (let j = 0; j < rows; j++) {
    for (let i = -1; i < cols; i++) {
      if ((i + j) % 2 === 0) continue;       // this strip passes behind the stake here
      const x = i * cw + cw / 2, y = j * rh;
      const gr = g.createLinearGradient(x, 0, x + cw * 2, 0);
      const tone = r.range(-10, 10);
      const col = (a, b2, d) => `rgb(${a + tone},${b2 + tone},${d + tone})`;
      gr.addColorStop(0, col(160, 124, 70));
      gr.addColorStop(0.5, col(201, 161, 94));
      gr.addColorStop(1, col(160, 124, 70));
      g.fillStyle = gr;
      g.fillRect(x, y + 1.5, cw * 2 - cw + cw, rh - 3);
      g.fillStyle = 'rgba(60,40,20,0.35)';
      g.fillRect(x, y + rh - 3.5, cw * 2, 2);
    }
  }
  for (let i = 0; i < cols; i++) {            // stakes, seen where the strips pass behind
    for (let j = 0; j < rows; j++) {
      if ((i + j) % 2 !== 0) continue;
      g.fillStyle = '#A07C48';
      g.fillRect(i * cw + cw * 0.3, j * rh, cw * 0.4, rh);
    }
  }
  g.fillStyle = 'rgba(150,116,66,0.42)';      // pull the weave together: it is background
  g.fillRect(0, 0, W, H);
  g.fillStyle = '#4E3420';                    // rails
  g.fillRect(0, 0, W, 16);
  g.fillRect(0, H - 10, W, 10);
  return tex(c, {repeatS: true});
}

export function timber() {
  const W = 64, H = 512, [c, g] = canvas(W, H), r = rng(41);
  const gr = g.createLinearGradient(0, 0, 0, H);   // canvas top is the top of the pillar
  gr.addColorStop(0, '#3C281A');
  gr.addColorStop(0.45, '#5E3F27');
  gr.addColorStop(1, '#7C5434');
  g.fillStyle = gr;
  g.fillRect(0, 0, W, H);
  for (let i = 0; i < 70; i++) {
    const x = r() * W;
    g.strokeStyle = r() < 0.6 ? 'rgba(40,24,14,0.30)' : 'rgba(170,120,76,0.20)';
    g.lineWidth = r.range(0.8, 2.4);
    g.beginPath();
    let y = r() * H;
    g.moveTo(x, y);
    const len = r.range(60, 260);
    g.bezierCurveTo(x + r.range(-3, 3), y + len * 0.3, x + r.range(-3, 3), y + len * 0.6, x + r.range(-2, 2), y + len);
    g.stroke();
  }
  return tex(c, {repeatS: true});
}

// Underside of the roof: rafters and battens. Canvas bottom is the inner (high) edge.
export function roofUnder() {
  const S = 256, [c, g] = canvas(S, S);
  g.fillStyle = '#21160F';
  g.fillRect(0, 0, S, S);
  g.fillStyle = '#281B13';
  for (let y = 6; y < S; y += 21) g.fillRect(0, y, S, 3);
  for (let x = 0; x < S; x += 64) {
    g.fillStyle = '#33241A';
    g.fillRect(x + 26, 0, 12, S);
    g.fillStyle = '#3C2A1D';
    g.fillRect(x + 26, 0, 3, S);
  }
  const gr = g.createLinearGradient(0, S, 0, 0);
  gr.addColorStop(0, 'rgba(150,92,48,0.22)');
  gr.addColorStop(0.8, 'rgba(160,100,50,0)');
  g.fillStyle = gr;
  g.fillRect(0, 0, S, S);
  return tex(c, {repeatS: true});
}

// Top of the roof: rows of thatch.
export function thatch() {
  const S = 256, [c, g] = canvas(S, S), r = rng(53);
  g.fillStyle = '#4A3A26';
  g.fillRect(0, 0, S, S);
  for (let row = 0; row < 8; row++) {
    const y0 = row * 32;
    for (let i = 0; i < 150; i++) {
      const x = r() * S;
      g.strokeStyle = r.pick(['rgba(120,96,58,0.7)', 'rgba(88,68,40,0.7)', 'rgba(150,122,76,0.6)']);
      g.lineWidth = r.range(1, 2.4);
      g.beginPath();
      g.moveTo(x, y0 + r.range(0, 6));
      g.lineTo(x + r.range(-3, 3), y0 + r.range(24, 34));
      g.stroke();
    }
    g.fillStyle = 'rgba(30,20,12,0.45)';
    g.fillRect(0, y0 + 29, S, 3);
  }
  return tex(c, {repeatS: true});
}

// Ragged straw that hangs from the edge of the eaves.
export function fringe() {
  const W = 256, H = 64, [c, g] = canvas(W, H), r = rng(59);
  g.lineCap = 'round';
  for (let i = 0; i < 420; i++) {
    const x = r() * W, len = r.range(0.45, 1) * H;
    g.strokeStyle = r.pick(['#5E4B2E', '#7A6340', '#4A3A24', '#8E7448']);
    g.lineWidth = r.range(2, 4);
    wrapped(g, W, x, 0, 6, (X) => {
      g.beginPath();
      g.moveTo(X, -2);
      g.lineTo(X + r.range(-3, 3), len);
      g.stroke();
    });
  }
  g.fillStyle = '#C9A15E';                    // the bamboo edge of the roof
  g.fillRect(0, 0, W, 7);
  return tex(c, {repeatS: true});
}

// Paper lantern. Canvas top is the top of the lantern.
export function lantern() {
  const W = 64, H = 128, [c, g] = canvas(W, H);
  const gr = g.createLinearGradient(0, 0, 0, H);
  gr.addColorStop(0, '#FF9A3D');
  gr.addColorStop(0.28, '#FFB658');
  gr.addColorStop(0.55, '#FFC56B');
  gr.addColorStop(0.8, '#FFAA4C');
  gr.addColorStop(1, '#F58A32');
  g.fillStyle = gr;
  g.fillRect(0, 0, W, H);
  g.fillStyle = 'rgba(200,96,30,0.35)';
  for (let y = 20; y < H - 14; y += 11) g.fillRect(0, y, W, 1.6);
  g.fillStyle = '#2C1A10';
  g.fillRect(0, 0, W, 15);
  g.fillRect(0, H - 13, W, 13);
  return tex(c);
}

export function glow() {
  const S = 64, [c, g] = canvas(S, S);
  const gr = g.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2);
  gr.addColorStop(0, 'rgba(255,255,255,1)');
  gr.addColorStop(0.25, 'rgba(255,255,255,0.45)');
  gr.addColorStop(0.6, 'rgba(255,255,255,0.10)');
  gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr;
  g.fillRect(0, 0, S, S);
  return tex(c);
}

// A cloth banner with a swallowtail. White, tinted by the material.
export function banner() {
  const W = 64, H = 160, [c, g] = canvas(W, H);
  g.beginPath();
  g.moveTo(0, 0); g.lineTo(W, 0); g.lineTo(W, H); g.lineTo(W / 2, H - 26); g.lineTo(0, H);
  g.closePath();
  g.fillStyle = '#E6E6E6';
  g.fill();
  g.save();
  g.clip();
  for (let i = 0; i < 4; i++) {
    const x = 6 + i * 16;
    const gr = g.createLinearGradient(x, 0, x + 14, 0);
    gr.addColorStop(0, 'rgba(0,0,0,0.20)');
    gr.addColorStop(0.5, 'rgba(0,0,0,0)');
    gr.addColorStop(1, 'rgba(0,0,0,0.12)');
    g.fillStyle = gr;
    g.fillRect(x, 0, 14, H);
  }
  g.fillStyle = 'rgba(0,0,0,0.35)';
  g.fillRect(0, 0, W, 9);
  g.restore();
  return tex(c);
}

// ---- crowd and beyond ------------------------------------------------------------------------
export const CROWD_CELLS = [4, 2];
export const CROWD_SIZE = [0.84, 1.5];        // metres that one cell covers

// Eight cut-out spectators, drawn light so that each instance can tint its own.
export function crowdAtlas() {
  const CW = 256, CH = 256, [nx, ny] = CROWD_CELLS, [c, g] = canvas(CW * nx, CH * ny), r = rng(71);
  const [mw, mh] = CROWD_SIZE;
  for (let cell = 0; cell < nx * ny; cell++) {
    const cx = cell % nx, cy = Math.floor(cell / nx);
    g.save();
    // metres, origin at the bottom centre of the cell, y up
    g.setTransform(CW / mw, 0, 0, -CH / mh, cx * CW + CW / 2, (ny - cy) * CH);
    g.beginPath();
    g.rect(-mw / 2, 0, mw, mh);
    g.clip();
    const small = cell === 5;
    const sh = small ? 0.74 : r.range(0.98, 1.1);          // shoulder height
    const headR = small ? 0.1 : 0.115, headZ = sh + 0.2;
    const lean = r.range(-0.03, 0.03);
    const grd = g.createLinearGradient(0, 0, 0, mh);
    grd.addColorStop(0, '#8C8C8C');
    grd.addColorStop(0.65, '#C8C8C8');
    grd.addColorStop(1, '#FFFFFF');
    g.fillStyle = grd;
    g.strokeStyle = grd;
    g.lineCap = 'round';
    // body
    g.beginPath();
    g.moveTo(-0.27, 0);
    g.bezierCurveTo(-0.29, sh * 0.8, -0.26, sh, -0.1 + lean, sh + 0.02);
    g.lineTo(0.1 + lean, sh + 0.02);
    g.bezierCurveTo(0.26, sh, 0.29, sh * 0.8, 0.27, 0);
    g.closePath();
    g.fill();
    // neck and head
    g.fillRect(-0.045 + lean, sh, 0.09, 0.12);
    g.beginPath();
    g.ellipse(lean, headZ, headR * 0.92, headR * 1.08, 0, 0, 7);
    g.fill();
    // arms
    const arm = (side, up) => {
      g.lineWidth = 0.085;
      g.beginPath();
      g.moveTo(side * 0.2 + lean, sh - 0.06);
      g.quadraticCurveTo(side * 0.36, sh + 0.05, side * (0.3 + 0.05 * up), sh + 0.16 + 0.2 * up);
      g.stroke();
    };
    if (cell === 1) arm(1, 1);
    if (cell === 2) { arm(-1, 0.9); arm(1, 1); }
    if (cell === 6) arm(-1, 0.7);
    // hats
    if (cell === 3 || cell === 6) {            // conical hat
      g.beginPath();
      g.moveTo(lean - 0.24, headZ + 0.03);
      g.lineTo(lean, headZ + 0.2);
      g.lineTo(lean + 0.24, headZ + 0.03);
      g.closePath();
      g.fill();
    }
    if (cell === 4) {                          // head cloth
      g.beginPath();
      g.ellipse(lean, headZ + 0.07, headR * 1.15, headR * 0.6, 0, 0, 7);
      g.fill();
      g.fillRect(lean + 0.07, headZ + 0.05, 0.08, 0.1);
    }
    if (cell === 7) {                          // a rooster under the arm, as a small in-joke
      g.beginPath();
      g.ellipse(0.25, sh - 0.2, 0.12, 0.1, 0, 0, 7);
      g.fill();
      g.beginPath();
      g.ellipse(0.33, sh - 0.05, 0.045, 0.06, 0, 0, 7);
      g.fill();
    }
    g.restore();
  }
  return tex(c);
}

export const PALM_CELLS = 2;

// Two palm silhouettes side by side. White on clear.
export function palms() {
  const CW = 384, H = 512, [c, g] = canvas(CW * PALM_CELLS, H), r = rng(83);
  g.fillStyle = g.strokeStyle = '#FFFFFF';
  g.lineCap = 'round';
  for (let p = 0; p < PALM_CELLS; p++) {
    const x0 = p * CW + CW / 2, bend = (p ? -1 : 1) * r.range(30, 60);
    const topX = x0 + bend, topY = H * 0.3;
    // trunk
    for (let i = 0; i <= 40; i++) {
      const t = i / 40, x = x0 + bend * t * t, y = H - (H - topY) * t;
      g.beginPath();
      g.arc(x, y, 9 - 4 * t, 0, 7);
      g.fill();
    }
    // fronds
    const n = 11;
    for (let f = 0; f < n; f++) {
      const a = -Math.PI * (0.02 + 0.96 * f / (n - 1)) + r.range(-0.08, 0.08);
      const len = r.range(120, 165), droop = 70 + 60 * Math.abs(Math.cos(a));
      let px = topX, py = topY;
      for (let i = 1; i <= 16; i++) {
        const t = i / 16;
        const x = topX + Math.cos(a) * len * t, y = topY + Math.sin(a) * len * t * 0.75 + droop * t * t;
        g.lineWidth = 5 * (1 - t) + 1.5;
        g.beginPath(); g.moveTo(px, py); g.lineTo(x, y); g.stroke();
        g.lineWidth = 2.2;                       // leaflets hang from the rib
        const ll = 26 * Math.sin(Math.PI * Math.min(1, t * 1.15)) + 5;
        g.beginPath(); g.moveTo(x, y); g.lineTo(x - Math.cos(a) * 8, y + ll); g.stroke();
        g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * 6, y + ll * 0.7); g.stroke();
        px = x; py = y;
      }
    }
  }
  return tex(c);
}
