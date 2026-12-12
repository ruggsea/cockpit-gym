// Geometry helpers for look/chicken.js. Everything is a "sweep": an ellipse carried along a curve.
// A sweep has welded smooth normals, so an inverted hull (hullOf) makes a clean ink outline.
import * as THREE from 'three';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';

export const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
export const X = V(1, 0, 0), Y = V(0, 1, 0), Z = V(0, 0, 1);
const _c = new THREE.Color();
/** '#rrggbb' (sRGB) -> [r, g, b] in the linear working space, for vertex colours. */
export function lin(hex) { _c.set(hex); return [_c.r, _c.g, _c.b]; }
export const mul = (c, k) => [c[0] * k, c[1] * k, c[2] * k];
export const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
export const WHITE = [1, 1, 1];
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;

export function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Sweep an ellipse along a curve.
 *   spine(t) -> Vector3, t in 0..1          r(t, a) -> radius or [rx, ry]
 *   hint: Vector3 or (t, P) -> Vector3. The ellipse's x axis (N) is the hint made perpendicular
 *         to the curve; its y axis is B = T x N. Point = P + N rx cos a + B ry sin a.
 *   ts: explicit list of t values (else segs + 1 even steps)   radial: steps around
 *   closed: the curve is a loop    arc: [a0, a1] for an open cross-section
 *   uv: [repeats around, repeats along]   v0: v offset   flip: v runs 1..0   col: [r,g,b] or (t, a) -> [r,g,b]
 *   tan: a fixed tangent, to keep every cross-section in parallel planes
 *   warp(p, t, a): move a finished point
 */
export function sweep(o) {
  const rad = o.radial ?? 10, segs = o.segs ?? 8;
  const ts = o.ts || Array.from({length: segs + 1}, (_, i) => i / segs);
  const n = ts.length, closed = !!o.closed;
  const a0 = o.arc ? o.arc[0] : 0, a1 = o.arc ? o.arc[1] : 2 * Math.PI, full = !o.arc;
  const hint = o.hint || X, uv = o.uv || [1, 1], col = o.col || WHITE, colFn = typeof col === 'function';
  const cnt = n * (rad + 1);
  const pos = new Float32Array(cnt * 3), uvs = new Float32Array(cnt * 2), cols = new Float32Array(cnt * 3);
  const T = V(), N = V(), B = V(), p = V(), lastN = V(0, 0, 0), tan = [], pole = [];
  for (let i = 0; i < n; i++) {
    const t = ts[i], e = 1e-3;
    let tA = t - e, tB = t + e;
    if (closed) { tA = (tA + 1) % 1; tB = tB % 1; } else { tA = Math.max(0, tA); tB = Math.min(1, tB); }
    if (o.tan) T.copy(o.tan); else T.copy(o.spine(tB)).sub(o.spine(tA)).normalize();
    tan.push(T.clone());
    const P = o.spine(t);
    const h = typeof hint === 'function' ? hint(t, P) : hint;
    N.copy(h).addScaledVector(T, -T.dot(h));
    if (N.lengthSq() < 1e-10) {
      N.copy(lastN).addScaledVector(T, -T.dot(lastN));
      if (N.lengthSq() < 1e-10) N.set(T.y, -T.x, 0).lengthSq() < 1e-10 && N.set(0, T.z, -T.y);
    }
    N.normalize(); lastN.copy(N);
    B.crossVectors(T, N);
    let rmax = 0;
    for (let j = 0; j <= rad; j++) {
      const a = a0 + (a1 - a0) * j / rad, r = o.r(t, a);
      const rx = typeof r === 'number' ? r : r[0], ry = typeof r === 'number' ? r : r[1];
      rmax = Math.max(rmax, Math.abs(rx), Math.abs(ry));
      p.copy(P).addScaledVector(N, rx * Math.cos(a)).addScaledVector(B, ry * Math.sin(a));
      if (o.warp) o.warp(p, t, a);
      const k = i * (rad + 1) + j;
      pos[3 * k] = p.x; pos[3 * k + 1] = p.y; pos[3 * k + 2] = p.z;
      uvs[2 * k] = j / rad * uv[0]; uvs[2 * k + 1] = (o.v0 || 0) + (o.flip ? 1 - t : t) * uv[1];
      const c = colFn ? col(t, a) : col;
      cols[3 * k] = c[0]; cols[3 * k + 1] = c[1]; cols[3 * k + 2] = c[2];
    }
    pole.push(rmax < 1e-6);
  }
  const idx = [];
  for (let i = 0; i < n - 1; i++) for (let j = 0; j < rad; j++) {
    const a = i * (rad + 1) + j, b = a + 1, c = a + rad + 1, d = c + 1;
    if (!pole[i]) idx.push(a, b, c);
    if (!pole[i + 1]) idx.push(b, d, c);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  g.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  const nm = g.attributes.normal.array;
  const weld = (k1, k2) => {
    const x = nm[3 * k1] + nm[3 * k2], y = nm[3 * k1 + 1] + nm[3 * k2 + 1], z = nm[3 * k1 + 2] + nm[3 * k2 + 2];
    const l = Math.hypot(x, y, z) || 1;
    nm[3 * k1] = nm[3 * k2] = x / l; nm[3 * k1 + 1] = nm[3 * k2 + 1] = y / l; nm[3 * k1 + 2] = nm[3 * k2 + 2] = z / l;
  };
  if (full) for (let i = 0; i < n; i++) weld(i * (rad + 1), i * (rad + 1) + rad);
  if (closed) for (let j = 0; j <= rad; j++) weld(j, (n - 1) * (rad + 1) + j);
  for (const i of [0, n - 1]) if (pole[i] && !closed) {
    const s = i === 0 ? -1 : 1, t = tan[i];
    for (let j = 0; j <= rad; j++) {
      const k = i * (rad + 1) + j;
      nm[3 * k] = s * t.x; nm[3 * k + 1] = s * t.y; nm[3 * k + 2] = s * t.z;
    }
  }
  return g;
}

/** An ellipsoid-like lump. radii [rx, ry, rz] along `hint` (default x), its cross axis, and `axis` (default z). */
export function blob(c, radii, o = {}) {
  const axis = o.axis || Z, [rx, ry, rz] = radii, mod = o.mod;
  return sweep({
    segs: 8, radial: 12, hint: X, ...o,
    spine: t => c.clone().addScaledVector(axis, -Math.cos(Math.PI * t) * rz),
    r: (t, a) => { const s = Math.sin(Math.PI * t) * (mod ? mod(t, a) : 1); return [rx * s, ry * s]; },
  });
}

/** A capsule-like limb from a to b with round ends. Radius runs r0 -> r1; mod(u, a) scales it, u in 0..1 along the shaft. */
export function limb(a, b, r0, r1, o = {}) {
  const d = b.clone().sub(a), L = d.length(), tot = L + r0 + r1, segs = o.segs ?? 6, mod = o.mod;
  d.normalize();
  const ts = [];
  for (let k = 0; k <= 3; k++) ts.push(r0 * (1 - Math.cos(k / 3 * Math.PI / 2)) / tot);
  for (let k = 1; k < segs; k++) ts.push((r0 + L * k / segs) / tot);
  for (let k = 3; k >= 0; k--) ts.push(1 - r1 * (1 - Math.cos(k / 3 * Math.PI / 2)) / tot);
  const start = a.clone().addScaledVector(d, -r0);
  const hint = o.hint || (Math.abs(d.x) > 0.9 ? Y : X);
  return sweep({
    radial: 12, ...o, hint, ts, segs: undefined,
    spine: t => start.clone().addScaledVector(d, tot * t),
    r: (t, ang) => {
      const s = tot * t;
      let r;
      if (s < r0) r = r0 * Math.sqrt(Math.max(0, 1 - ((r0 - s) / r0) ** 2));
      else if (s > tot - r1) r = r1 * Math.sqrt(Math.max(0, 1 - ((s - tot + r1) / r1) ** 2));
      else r = lerp(r0, r1, (s - r0) / L);
      const m = mod ? mod(clamp((s - r0) / L, 0, 1), ang) : 1;
      return typeof m === 'number' ? r * m : [r * m[0], r * m[1]];
    },
  });
}

/**
 * A feather-like blade: flat, round root, pointed tip.
 *   base, dir (unit), len; w: half width along `hint`; th: half thickness
 *   bend: Vector3 added as bend * len * t^2   tip: 1 = straight point, 2+ = rounder   root: where it is widest (0..1)
 */
export function blade(o) {
  const {base, dir, len, w, th} = o, bend = o.bend, tip = o.tip ?? 1.8, root = o.root ?? 0.3;
  const f = t => t < root ? Math.sin(t / root * Math.PI / 2) ** 0.6 : Math.max(0, 1 - ((t - root) / (1 - root)) ** tip);
  return sweep({
    segs: 5, radial: 6, ...o,
    spine: t => { const p = base.clone().addScaledVector(dir, len * t); if (bend) p.addScaledVector(bend, len * t * t); return p; },
    r: t => { const k = f(t); return [w * k, th * Math.sqrt(k)]; },
  });
}

/** A closed ring around `axis` through `c`: radius R (number or (ang) -> number), cross-section [radial half, axial half]. */
export function ring(c, R, sec, o = {}) {
  const axis = o.axis || Z;
  const u = V().crossVectors(axis, Math.abs(axis.x) > 0.9 ? Y : X).normalize(), v = V().crossVectors(axis, u);
  const Rf = typeof R === 'function' ? R : () => R;
  return sweep({
    segs: 20, radial: 6, ...o, closed: true,
    spine: t => { const a = 2 * Math.PI * t, r = Rf(a); return c.clone().addScaledVector(u, r * Math.cos(a)).addScaledVector(v, r * Math.sin(a)); },
    hint: (t, P) => P.clone().sub(c).addScaledVector(axis, -P.clone().sub(c).dot(axis)),
    r: () => sec,
  });
}

/** The inverted-hull outline of a sweep: the same triangles pushed out by w along the normals. */
export function hullOf(g, w) {
  const p = g.attributes.position.array, nm = g.attributes.normal.array, out = new Float32Array(p.length);
  for (let i = 0; i < p.length; i++) out[i] = p[i] + nm[i] * w;
  const h = new THREE.BufferGeometry();
  h.setAttribute('position', new THREE.BufferAttribute(out, 3));
  h.setIndex(g.index);
  return h;
}

/** Collects geometry by material bin for one rigid piece, then merges each bin into one mesh's worth. */
export class Bag {
  constructor() { this.bins = {}; this.hull = []; }
  /** ow: outline width. hull: a ready-made outline shell to use instead of pushing g out along its normals. */
  add(bin, g, ow = 0.014, hull = null) {
    (this.bins[bin] ||= []).push(g);
    if (hull) this.hull.push(hullOf(hull, 0)); else if (ow > 0) this.hull.push(hullOf(g, ow));
    if (hull) hull.dispose();
    return this;
  }
  finish(offset) {
    const out = {bins: {}, outline: null};
    const done = list => {
      const m = list.length === 1 ? list[0] : mergeGeometries(list, false);
      if (list.length > 1) for (const g of list) g.dispose();
      if (offset) m.translate(-offset.x, -offset.y, -offset.z);
      return m;
    };
    for (const k in this.bins) out.bins[k] = done(this.bins[k]);
    if (this.hull.length) out.outline = done(this.hull);
    return out;
  }
}

/** Is the point inside one of the collision shapes of a part (grown by `pad`)? */
export function insideShapes(sh, p, pad = 0) {
  if (!sh) return false;
  for (const s of sh.spheres) if (p.distanceTo(s.c) < s.r + pad) return true;
  for (const c of sh.caps) {
    const ab = c.b.clone().sub(c.a), t = clamp(p.clone().sub(c.a).dot(ab) / (ab.lengthSq() || 1), 0, 1);
    if (p.distanceTo(c.a.clone().addScaledVector(ab, t)) < c.r + pad) return true;
  }
  for (const b of sh.boxes) {
    const q = p.clone().sub(b.c).applyQuaternion(b.q.clone().invert());
    if (Math.abs(q.x) < b.h.x + pad && Math.abs(q.y) < b.h.y + pad && Math.abs(q.z) < b.h.z + pad) return true;
  }
  return false;
}
