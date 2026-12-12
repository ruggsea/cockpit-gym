// The plumage: every skeleton part of the chicken, drawn on its collision shapes.
// All coordinates are in the part's own frame: x forward, y the fighter's left, z up, metres.
// Only the right side (r_*) is modelled; chicken.js mirrors it for the left.
import {V, X, Y, Z, lin, mul, mix, clamp, lerp, sweep, blob, limb, blade, ring} from './chicken-geo.js';

export const INK = '#15110E';
const OW = 0.016, OWF = 0.01, OWS = 0.006;      // outline widths: body, feathers, small things
const uvr = (r, per = 0.22) => Math.max(2, Math.round(2 * Math.PI * r / per));   // scallop repeats around
const uvl = (len, per = 0.22) => len / per;

export const BREEDS = {
  shamo: {name: 'Shamo Red', body: '#DA5A2A', wing: '#8E3418', belly: 0.8, tail: '#14261F', sheen: '#2F8F68',
    brow: '#4A1A10', comb: 'pea', pattern: 'scallop', skin: '#F0A52A', beak: '#F5B83A', combCol: '#D8262B', fluff: 0, tailLen: 1},
  leghorn: {name: 'White Leghorn', body: '#FFF8EA', wing: '#E9DCC2', belly: 0.9, tail: '#EFE6D2', sheen: '#FFFFFF',
    brow: '#8F8168', comb: 'flop', pattern: 'scallop', skin: '#F0A52A', beak: '#F5B83A', combCol: '#D8262B', fluff: 0, tailLen: 1},
  barred: {name: 'Barred Rock', body: '#FFFFFF', wing: '#D2D2D2', belly: 0.9, tail: '#1D1E22', sheen: '#8E97A3',
    brow: '#1D1E22', comb: 'single', pattern: 'barred', skin: '#F0A52A', beak: '#F5B83A', combCol: '#D8262B', fluff: 0, tailLen: 0.92},
  australorp: {name: 'Black Australorp', body: '#FFFFFF', wing: '#C8C8C8', belly: 0.85, tail: '#14171C', sheen: '#35A87A',
    brow: '#0A0B0E', comb: 'single', pattern: 'sheen', skin: '#5B5F6B', beak: '#3B3D46', combCol: '#D8262B', fluff: 0, tailLen: 0.95,
    lid: '#2A2D36'},
  buff: {name: 'Buff Orpington', body: '#F0B048', wing: '#D08F2C', belly: 0.9, tail: '#C27F22', sheen: '#F6CF7A',
    brow: '#8A5712', comb: 'single', pattern: 'fluff', skin: '#F3C9A0', beak: '#F3D9B0', combCol: '#D8262B', fluff: 1, tailLen: 0.8},
  silkie: {name: 'Silkie', body: '#FFFBF2', wing: '#ECE5D6', belly: 0.92, tail: '#EFE9DC', sheen: '#FFFFFF',
    brow: '#6F7F93', comb: 'crest', pattern: 'fluff', skin: '#4E6278', beak: '#5F7590', combCol: '#7B3250', fluff: 2, tailLen: 0.6},
};

const bez = (p0, p1, p2) => t => p0.clone().multiplyScalar((1 - t) * (1 - t)).addScaledVector(p1, 2 * t * (1 - t)).addScaledVector(p2, t * t);

export function buildBody(cx) {
  const {S, B} = cx, C = cx.costume;
  const body = lin(B.body), wing = mul(lin(B.wing), 1), belly = mul(body, B.belly), skin = lin(B.skin);
  const beak = lin(B.beak), comb = lin(B.combCol), ink = lin(INK), bone = lin('#F4ECDD');
  const tailDark = lin(B.tail), tailSheen = lin(B.sheen), brow = lin(B.brow);
  const fluffy = B.fluff > 0, rnd = cx.rnd;
  // front lighter than the back, top lighter than the underside: a painted form shadow
  const form = (c, k = 1) => (t, a) => mul(c, k * (0.84 + 0.16 * Math.cos(a)) * (0.88 + 0.12 * t));

  // soft round tufts stuck on a sphere, for the fluffy breeds
  function tufts(bag, c, r, z, count, size, bin = 'feather', colr = body, skipFront = 0) {
    const rr = Math.sqrt(Math.max(0, r * r - z * z));
    for (let i = 0; i < count; i++) {
      const a = (i + 0.5 * (z > 0 ? 1 : 0)) / count * 2 * Math.PI;
      if (Math.cos(a) > 1 - skipFront) continue;
      const s = size * (0.9 + 0.2 * rnd()), o2 = V(Math.cos(a), Math.sin(a), 0);
      const p = V(c.x + o2.x * (rr - s * 0.3), c.y + o2.y * (rr - s * 0.3), c.z + z - s * 0.2);
      // a soft drop, flat against the body, wider than it is deep
      bag.add(bin, blob(p, [s * 0.75, s * 1.25, s * 1.5], {segs: 4, radial: 6, hint: o2, uv: [2, 1], col: mul(colr, 0.9 + 0.1 * rnd()),
        mod: t => 0.75 + 0.5 * (1 - t)}), OWF);
    }
  }

  // ---- torso: one teardrop mass, cut into four pieces at the spine joints ----------------------
  // Each piece follows the same smooth surface and tucks 7 cm under its neighbour, so no outline
  // shows at the seams while the spine is straight.
  const trunks = C === 'boxer';
  const TN = ['groin', 'stomach', 'chest', 'breast'];
  const mass = torsoMass(cx);
  const bags = {};
  if (mass) {
    cx.girth = mass.girth; cx.surf = mass.surf;
    TN.forEach((name, i) => {
      const bag = bags[name] = cx.part(name), O = mass.O[i], zJ0 = mass.cut[i], zJ1 = mass.cut[i + 1], m = 0.07;
      const zA = i === 0 ? zJ0 : zJ0 - m, zB = i === 3 ? zJ1 : zJ1 + m, zs = [];
      if (i > 0) zs.push([zA - 0.016, 0, 0.032], [zA - 0.012, 0.5, 0.032]);
      // rings sit exactly on the two joints, so both neighbours are at full size where they meet
      if (i > 0) for (const f of [1, 0.75, 0.43, 0.2]) zs.push([zJ0 - m * f, 1, 0.032 * Math.min(1, m * f / 0.03)]);
      for (let k = 0, n = Math.ceil((zJ1 - zJ0) / 0.022); k <= n; k++) zs.push([zJ0 + (zJ1 - zJ0) * k / n, 1, 0]);
      if (i < 3) for (const f of [0.2, 0.43, 0.75, 1]) zs.push([zJ1 + m * f, 1, 0.032 * Math.min(1, m * f / 0.03)]);
      if (i < 3) zs.push([zB + 0.012, 0.5, 0.032], [zB + 0.016, 0, 0.032]);
      const zLo = zs[0][0], zHi = zs[zs.length - 1][0], at = t => zs[Math.round(t * (zs.length - 1))];
      const isTrunk = trunks && i === 0, k = [B.belly, (1 + B.belly) / 2, 1, 1.04][i];
      bag.add(isTrunk ? 'accentP' : 'soft', sweep({
        radial: 18, ts: zs.map((_, j) => j / (zs.length - 1)), hint: X, tan: Z, uv: [4, (zHi - zLo) / 0.25], v0: zLo / 0.25,
        spine: t => { const j = clamp(t, 0, 1) * (zs.length - 1), j0 = Math.floor(j), j1 = Math.min(zs.length - 1, j0 + 1), z = lerp(zs[j0][0], zs[j1][0], j - j0);
          return V(mass.at(z).xc - O.x, -O.y, z - O.z); },
        r: t => { const [z, sc, inset = 0] = at(t), g = mass.at(z); return [Math.max(0, g.a - inset) * sc, Math.max(0, g.b - inset) * sc]; },
        col: isTrunk ? (t, a) => mul([1, 1, 1], 0.8 + 0.2 * Math.cos(a)) : (t, a) => mul(body, k * (0.86 + 0.14 * Math.cos(a))),
      }), OW, torsoHull(mass, i, O, OW));
    });
  } else {
    for (const name of TN) {
      const s = S[name]?.spheres[0];
      if (!s) { generic(cx, name); continue; }
      bags[name] = cx.part(name).add('feather', blob(s.c, [s.r + 0.004, s.r + 0.004, s.r + 0.03], {radial: 18, segs: 10, uv: [4, 2], col: form(body)}), OW);
    }
    cx.girth = (name, z) => { const s = S[name].spheres[0], h = Math.sqrt(Math.max(1e-4, s.r * s.r - (z - s.c.z) ** 2)); return {xc: s.c.x, a: h, b: h}; };
    cx.surf = (name, P) => P;
  }
  const groinBag = bags.groin, breastBag = bags.breast;
  // a point on the torso surface of a part: height z (part frame), angle a from the front
  const onTorso = (name, z, a, lift = 0) => { const g = cx.girth(name, z); return V(g.xc + (g.a + lift) * Math.cos(a), (g.b + lift) * Math.sin(a), z); };
  // soft tufts that break the outline: a few on the back, a bib under the breast
  const tuft = (bag, name, z, a, len, w, k = 0.85, droop = 0.75) => {
    const p = onTorso(name, z, a, -0.012), o2 = V(Math.cos(a), Math.sin(a), 0);
    bag.add('soft', blade({base: p, dir: V(o2.x * (1 - droop), o2.y * (1 - droop), -droop).normalize().add(o2.clone().multiplyScalar(0.35)).normalize(), len, w, th: 0.016,
      hint: V(-o2.y, o2.x, 0), tip: fluffy ? 2.8 : 1.5, radial: 4, uv: [1, 1], flip: true, col: mul(body, k)}), OWF);
  };
  const ss0 = S.stomach?.spheres[0], cs0 = S.chest?.spheres[0], gs = S.groin?.spheres[0], bs = S.breast?.spheres[0];
  if (cs0 && bags.chest) for (const a of [2.5, Math.PI, -2.5, 2.05, -2.05]) tuft(bags.chest, 'chest', cs0.c.z - 0.02 + 0.03 * Math.cos(a * 3), a, 0.12, 0.045);
  if (ss0 && bags.stomach) {
    for (const a of [2.7, -2.7, 2.2, -2.2]) tuft(bags.stomach, 'stomach', ss0.c.z + 0.01, a, 0.11, 0.045, 0.8);
    for (const a of [0.45, -0.45, 0, 1.0, -1.0]) tuft(bags.stomach, 'stomach', ss0.c.z + 0.05 - 0.03 * Math.abs(a), a, 0.09, 0.05, 0.92, 0.9);
  }
  if (fluffy) for (const [name, s] of [['stomach', ss0], ['chest', cs0]]) if (s && bags[name]) {
    for (let i = 0; i < 9 + 2 * B.fluff; i++) { const a = (i + 0.5) / (9 + 2 * B.fluff) * 2 * Math.PI; if (Math.cos(a) < 0.35) tuft(bags[name], name, s.c.z - 0.05, a, 0.1, 0.06, 0.95, 0.85); }   // the front belongs to the breast puff
  }
  // breast plumage: one smooth puff that rounds the breast forward, with a fringe of feather
  // tips under it. Soft, so it may stand off the body; no ink lines inside it.
  if (bs && breastBag && C !== 'karateka' && C !== 'punk') {
    const zc = bs.c.z - 0.075, g = cx.girth('breast', zc), c = V(g.xc + g.a - 0.05, 0, zc), R = [0.1 + 0.012 * B.fluff, g.b * 0.86, 0.17];
    breastBag.add('feather', blob(c, R, {segs: 10, radial: 16, hint: V(-1, 0.35, 0), uv: [3.4, 1.7], col: (t, a) => mul(body, 0.9 + 0.1 * Math.cos(a))}), OWS);
    for (let i = 0; i < 5; i++) {
      const u = i / 4 * 2 - 1, a = u * 0.95, o2 = V(Math.cos(a), Math.sin(a), 0);
      const base = V(c.x + R[0] * 0.8 * Math.cos(a), R[1] * 0.9 * Math.sin(a), c.z - R[2] * 0.42);
      breastBag.add('soft', blade({base, dir: V(-o2.x * 0.3, -o2.y * 0.3, -1).normalize(), len: 0.13 - 0.02 * Math.abs(u), w: 0.05, th: 0.01, hint: V(-o2.y, o2.x, 0), tip: fluffy ? 2.6 : 1.3, root: 0.3, radial: 4,
        uv: [1, 1], flip: true, col: mul(body, i % 2 ? 0.88 : 0.96)}), OWS);
    }
  }
  // belly skirt: hangs from the hips over the tops of the legs and hides the hip joints
  if (gs && groinBag && !trunks) {
    const n = 11;
    for (let i = 0; i < n; i++) {
      const a = (i + 0.5) / n * 2 * Math.PI, side = Math.abs(Math.sin(a));
      tuft(groinBag, 'groin', gs.c.z + 0.015, a, 0.15 + 0.05 * side, 0.062, B.belly * (i % 2 ? 0.88 : 0.97), 0.8);
    }
  }

  // ---- hackle cape on the breast: two rows of accent feathers over the shoulders ----------------
  if (bs && breastBag) {
    const row = (n, th0, th1f, lift, w, shade, phase) => {
      for (let i = 0; i < n; i++) {
        const phi = (i + phase) / n * 2 * Math.PI, front = Math.cos(phi), side = Math.sin(phi) ** 2;
        const th1 = th1f(front, side);
        const at = t => {
          const th = lerp(th0, th1, t), R = bs.r + lift + side * 0.085 * Math.sin(th) ** 2 + 0.014 * Math.sin(Math.PI * t);
          const P = V(bs.c.x + R * Math.sin(th) * Math.cos(phi), bs.c.y + R * Math.sin(th) * Math.sin(phi), bs.c.z + R * Math.cos(th));
          return cx.surf('breast', P, lift + 0.012 * Math.sin(Math.PI * t));
        };
        const f = t => t < 0.3 ? Math.sin(t / 0.3 * Math.PI / 2) ** 0.6 : Math.max(0, 1 - ((t - 0.3) / 0.7) ** 1.6);
        breastBag.add('accentF', sweep({segs: 6, radial: 4, spine: at, hint: (t, P) => P.clone().sub(bs.c),
          r: t => [0.012 * Math.sqrt(f(t)), w * f(t)], uv: [1, 1.2], flip: true, col: mul([1, 1, 1], shade * (i % 2 ? 0.84 : 1))}), OWF);
      }
    };
    row(13, 0.35, (front, side) => front > 0.3 ? 1.25 - 0.1 * side : front < -0.3 ? 1.55 : 1.32, 0.014, 0.07, 0.9, 0.5);
    row(10, 0.2, (front, side) => 0.85 + 0.1 * side, 0.03, 0.055, 1, 0);
  }

  // ---- tail: sickle feathers on a spring, saddle feathers over its root ------------------------
  if (gs && groinBag) {
    const zp = gs.c.z + gs.r * 0.45, gp = cx.girth('groin', zp);
    const piv = V(gp.xc - gp.a + 0.025, 0, zp);
    const tail = cx.sub('groin', 'tail', piv, {arm: [-0.3, 0, 0.32], k: 170, c: 8, max: 0.4});
    const N = B.fluff > 1 ? 7 : 9, L = 1.0 * B.tailLen;
    for (let i = 0; i < N; i++) {
      const u = i / (N - 1) * 2 - 1, au = Math.abs(u), yaw = u * 0.62, hi = i % 2 ? 0.86 : 1;
      const len = L * (1 - 0.3 * au) * hi, lift = (1 - 0.35 * au) * (i % 2 ? 0.8 : 1);
      const back = V(-Math.cos(yaw), Math.sin(yaw), 0), side = V(Math.sin(yaw), Math.cos(yaw), 0);
      const p0 = piv.clone().addScaledVector(side, u * 0.03);
      const p1 = p0.clone().addScaledVector(back, 0.3 * len).addScaledVector(Z, 0.85 * len * lift);
      const p2 = p0.clone().addScaledVector(back, 0.95 * len).addScaledVector(Z, (0.45 * lift - 0.3 * au) * len);
      const w = (B.fluff > 1 ? 0.08 : 0.062) * (1 - 0.15 * au);
      const f = t => Math.sin(Math.PI * Math.pow(t, 0.62)) ** 0.75 * (1 - 0.25 * t);
      const dark = i % 2 === 1;
      tail.add(dark ? 'plain' : 'accentF', sweep({segs: 9, radial: 6, spine: bez(p0, p1, p2), hint: side,
        r: t => [0.011 * Math.sqrt(f(t)), w * f(t)], uv: [1, 3], flip: true,
        col: dark ? (t, a) => mix(tailDark, tailSheen, 0.75 * Math.cos(a) ** 2 * Math.sin(Math.PI * t)) : (t, a) => mul([1, 1, 1], 0.8 + 0.2 * Math.cos(a) ** 2),
      }), OWF);
    }
    // saddle: long pointed feathers that drape over the root of the tail
    for (let i = 0; i < 7; i++) {
      const u = i / 6 * 2 - 1, a = Math.PI + u * 0.95;
      const base = onTorso('groin', zp + 0.035 - 0.02 * Math.abs(u), a, -0.01);
      const dir = V(-0.62 * Math.cos(u * 0.8), 0.62 * Math.sin(u * 0.9), -0.42).normalize();
      groinBag.add(trunks ? 'accentP' : 'soft', blade({base, dir, len: 0.27 - 0.06 * Math.abs(u), w: 0.04, th: 0.014, hint: V(Math.sin(u * 0.8), Math.cos(u * 0.8), 0), tip: 1.25, root: 0.25,
        bend: V(0.1, 0, -0.5), segs: 6, radial: 4, uv: [1, 1.5], flip: true, col: trunks ? [0.8, 0.8, 0.8] : mul(mix(body, wing, 0.35), i % 2 ? 0.85 : 1)}), OWF);
    }
  }

  // ---- head ---------------------------------------------------------------------------------
  head(cx, {body, comb, beak, ink, bone, brow, fluffy, form, tufts});

  // ---- wing (right): each arm segment is one flat wing panel with flight feathers under it -----
  const out = V(0, -1, 0), fdir = V(-0.8, 0, -0.6).normalize(), thin = V().crossVectors(out, fdir).normalize();
  cx.foil = {fdir};
  const pec = S.r_pec?.spheres[0];
  if (pec) {
    const bag = cx.part('r_pec');
    bag.add('soft', blob(pec.c, [pec.r + 0.008, pec.r + 0.012, pec.r + 0.012], {uv: [3, 1.5], col: form(body)}), OW);
    for (let k = 0; k < 3; k++) {   // scapulars: bridge the shoulder to the wing
      bag.add('soft', blade({base: pec.c.clone().add(V(0.01, 0.03 - 0.04 * k, 0.02)), dir: fdir.clone().addScaledVector(out, 0.15 * k).normalize(), len: 0.2, w: 0.05, th: 0.014, hint: out, tip: 2.4, root: 0.35, radial: 4,
        uv: [1, 1], flip: true, col: mul(mix(body, wing, 0.3), k % 2 ? 0.88 : 1)}), OWF);
    }
  } else generic(cx, 'r_pec');
  const wingSeg = (name, chord, nSec, secLen, tint) => {
    const c = S[name]?.caps[0];
    if (!c) return generic(cx, name);
    const bag = cx.part(name), d = c.b.clone().sub(c.a), L = d.length(), lead = c.r + 0.012;
    const rx = (chord + lead) / 2, off = (chord - lead) / 2, ry = c.r + 0.012;
    cx.foil[name] = {rx, off, ry};
    // the panel: the capsule sits in its leading edge, the rest is covert plumage
    bag.add('soft', limb(c.a.clone().addScaledVector(fdir, off), c.b.clone().addScaledVector(fdir, off), ry, ry - 0.006, {segs: 5, radial: 14, hint: fdir,
      mod: () => [rx / ry, 1], uv: [3, 1.6], flip: true, col: (t, a) => mul(mix(body, wing, clamp(tint * (0.55 + 0.6 * Math.cos(a)), 0, 1)), 0.9 + 0.1 * Math.abs(Math.sin(a)))}), OW);
    for (let k = 0; k < nSec; k++) {     // a row of coverts on the panel, for a feathered edge
      const base = c.a.clone().addScaledVector(d, 0.03 + 0.94 * (k + 0.5) / nSec).addScaledVector(fdir, off * 0.6).addScaledVector(thin, -ry * 0.55);
      bag.add('soft', blade({base, dir: fdir.clone().addScaledVector(out, 0.06 * k).normalize(), len: chord * 0.95, w: L / nSec * 0.7, th: 0.014, hint: out, tip: 2.6, root: 0.4, radial: 4,
        uv: [1, 1], flip: true, col: mul(mix(body, wing, tint * 0.7), k % 2 ? 0.86 : 1)}), OWF);
    }
    for (let k = 0; k < 3; k++) {        // marginal coverts on the leading edge: long points that lap over the next joint
      const base = c.a.clone().addScaledVector(d, (k + 0.1) / 3).add(V(ry * 0.78, 0, ry * 0.45));
      const dir = V(0.06, -0.93, -0.36).normalize();
      bag.add('soft', blade({base, dir, len: L / 3 * 1.9, w: ry * 0.62, th: 0.008, hint: V().crossVectors(dir, X).normalize(), tip: 1.1, root: 0.3, radial: 4, bend: V(-0.1, 0, -0.06),
        uv: [1, 1], flip: true, col: mul(mix(body, wing, tint * 0.45), k % 2 ? 0.88 : 0.97)}), OWS);
    }
    for (let k = 0; k < nSec; k++) {     // flight feathers: long, dark, shingled
      const base = c.a.clone().addScaledVector(d, 0.04 + 0.92 * (k + 0.5) / nSec).addScaledVector(fdir, chord * 0.45).addScaledVector(thin, 0.012 + 0.004 * k);
      const dir = fdir.clone().addScaledVector(out, 0.06 + 0.07 * k).normalize();
      bag.add('soft', blade({base, dir, len: secLen * (0.94 + 0.03 * k), w: L / nSec * 0.74, th: 0.011, hint: out, tip: 2.6, root: 0.35,
        uv: [1, 1.5], flip: true, col: mul(wing, k % 2 ? 0.74 : 0.9)}), OWF);
    }
    return bag;
  };
  wingSeg('r_bicep', 0.17, 4, 0.29, 0.7);
  wingSeg('r_tricep', 0.16, 4, 0.33, 1);
  const hand = S.r_hand?.spheres[0];
  if (hand) {
    const bag = cx.part('r_hand'), r = hand.r;
    if (C !== 'boxer') {
      bag.add('soft', blob(hand.c.clone().addScaledVector(fdir, 0.03), [0.095, r * 0.8, r + 0.004], {axis: out, hint: fdir, uv: [3, 1.5], col: form(wing), mod: t => 1 - 0.3 * t}), OW);
      for (let k = 0; k < 4; k++) {       // accent coverts over the wing tip
        const dir = fdir.clone().addScaledVector(out, 0.15 + 0.4 * k).normalize();
        bag.add('accentF', blade({base: hand.c.clone().addScaledVector(fdir, -0.02).addScaledVector(thin, -r * 0.55), dir, len: 0.2, w: 0.045, th: 0.013, hint: V().crossVectors(dir, thin).normalize(), tip: 2.4, root: 0.4, radial: 4,
          uv: [1, 1], flip: true, col: mul([1, 1, 1], k % 2 ? 0.75 : 0.9)}), OWF);
      }
      for (let k = 0; k < 6; k++) {       // primaries: an accent fan on the wing tip
        const ang = -0.05 + k * 0.25, dir = fdir.clone().multiplyScalar(Math.cos(ang)).addScaledVector(out, Math.sin(ang)).normalize();
        const base = hand.c.clone().addScaledVector(fdir, 0.03).addScaledVector(out, r * 0.12 * k / 5).addScaledVector(thin, 0.012 + 0.004 * k);
        bag.add('accentF', blade({base, dir, len: 0.36 + 0.05 * Math.sin(k * 0.75), w: 0.05, th: 0.011, hint: V().crossVectors(dir, thin).normalize(), tip: 2.3, root: 0.4, segs: 6,
          uv: [1, 1.5], flip: true, col: mul([1, 1, 1], k % 2 ? 0.82 : 1)}), OWF);
      }
    }
  } else generic(cx, 'r_hand');

  // ---- leg (right): pantaloons hide the hip and the upper leg ---------------------------------------
  const butt = S.r_butt?.spheres[0];
  if (butt) {
    const bag = cx.part('r_butt');
    bag.add(trunks ? 'accentP' : 'soft', blob(butt.c, [butt.r + 0.012, butt.r + 0.008, butt.r + 0.014], {uv: [3, 1.5], col: trunks ? [0.9, 0.9, 0.9] : form(belly)}), OW);
  } else generic(cx, 'r_butt');
  const th = S.r_thigh?.caps[0];
  if (th) {
    const bag = cx.part('r_thigh'), r = th.r, L = th.a.distanceTo(th.b), down = th.b.clone().sub(th.a).normalize();
    bag.add('soft', limb(th.a, th.b, r + 0.028, r - 0.03, {segs: 7, radial: 14, uv: [3, 2], flip: true, col: form(belly),
      mod: u => 1 + 0.1 * Math.sin(Math.PI * Math.min(1, u * 1.5))}), OW);
    // rows of soft feathers, widest at the top, ending in a fringe at the knee
    const rows = trunks ? [[0.72, 9, r - 0.05, 0.135, 0.044, 0.2]] : [[0.02, 8, r - 0.03, 0.17, 0.075, 0.5], [0.38, 8, r - 0.04, 0.16, 0.062, 0.34], [0.72, 9, r - 0.05, 0.135, 0.044, 0.2]];
    rows.forEach(([f, n, rr, len, w, flare], j) => {
      for (let i = 0; i < n; i++) {
        const a = (i + 0.5 * (j % 2)) / n * 2 * Math.PI, o2 = V(Math.cos(a), Math.sin(a), 0);
        const base = th.a.clone().lerp(th.b, f).addScaledVector(o2, rr);
        bag.add('soft', blade({base, dir: down.clone().addScaledVector(o2, flare).normalize(), len: len * (fluffy ? 1.08 : 1), w: w * (fluffy ? 1.15 : 1), th: 0.02 - 0.003 * j,
          hint: V(-Math.sin(a), Math.cos(a), 0), tip: fluffy ? 3 : j === 2 ? 1.5 : 2.2, root: 0.4, radial: 4, bend: V(-o2.x * 0.3, -o2.y * 0.3, 0), uv: [1, 1], flip: true,
          col: mul(belly, (i + j) % 2 ? 0.84 : 0.96)}), OWF);
      }
    });
  } else generic(cx, 'r_thigh');
  const lg = S.r_leg?.caps[0];
  if (lg) {
    const bag = cx.part('r_leg'), r = lg.r, L = lg.a.distanceTo(lg.b);
    bag.add('tint', limb(lg.a, lg.b, r * 0.8, r * 0.78, {segs: 8, radial: 10, uv: [2, uvl(L, 0.045)], flip: true,
      col: (t, a) => mul(skin, 0.86 + 0.14 * Math.cos(a)), mod: u => 0.86 + 0.2 * Math.abs(2 * u - 1) ** 2.5}), 0.011);
    // spur at the back
    const sb = lg.a.clone().lerp(lg.b, 0.72).add(V(-r * 0.4, 0, 0));
    bag.add('plain', sweep({segs: 4, radial: 7, spine: bez(sb, sb.clone().add(V(-0.045, 0, 0.004)), sb.clone().add(V(-0.085, 0, 0.04))), hint: Y,
      r: t => 0.017 * (1 - t) ** 0.8, col: t => mix(skin, bone, clamp(t * 1.6, 0, 1))}), OWS);
  } else generic(cx, 'r_leg');
  const ft = S.r_foot?.boxes[0];
  if (ft) {
    const bag = cx.part('r_foot'), c = ft.c, h = ft.h, zf = c.z - h.z;      // zf: the sole
    if (C !== 'boxer') {
      const pad = V(c.x - h.x * 0.38, c.y, zf + 0.03);
      bag.add('tint', limb(V(0, 0, 0.0), pad, 0.03, 0.034, {segs: 2, radial: 9, uv: [2, 1.5], flip: true, col: skin}), 0.01);
      const claw = lin(B.fluff > 1 ? '#2E3A4A' : '#F4ECDD');
      const toe = (tip, r0) => {
        const d = tip.clone().sub(pad), len = d.length(); d.normalize();
        const mid = pad.clone().addScaledVector(d, len * 0.5).add(V(0, 0, 0.014));
        bag.add('tint', sweep({segs: 7, radial: 8, spine: bez(pad, mid, tip), hint: Z, uv: [1, uvl(len, 0.04)], flip: true,
          r: t => { const k = (t < 0.1 ? Math.sqrt(t / 0.1) : 1) * lerp(r0, r0 * 0.62, t) * (1 + 0.13 * Math.sin(t * Math.PI * 3) ** 2); return t > 0.999 ? k : k; },
          col: skin}), 0.009);
        const cb = tip.clone().addScaledVector(d, -0.004);
        bag.add('plain', sweep({segs: 3, radial: 6, spine: bez(cb, cb.clone().addScaledVector(d, 0.024).add(V(0, 0, 0.004)), cb.clone().addScaledVector(d, 0.042).add(V(0, 0, -0.012))),
          hint: Z, r: t => r0 * 0.6 * (1 - t) ** 0.7, col: claw}), OWS);
      };
      const xt = c.x + h.x - 0.03, zt = zf + 0.019;
      toe(V(xt + 0.01, c.y, zt), 0.021);
      toe(V(xt - 0.015, c.y - (h.y - 0.014), zt), 0.019);
      toe(V(xt - 0.015, c.y + (h.y - 0.014), zt), 0.019);
      toe(V(c.x - h.x + 0.03, c.y, zt), 0.018);
    }
  } else generic(cx, 'r_foot');

  // any part that has shapes but that nothing above drew (a modded body)
  for (const name of cx.names) if (!cx.drawn(name) && !name.startsWith('l_')) generic(cx, name);
}

// The torso as one smooth teardrop around the four collision spheres, in the rest pose.
// Returns the outline at a height (groin frame is the world here: z is absolute) and helpers
// that give it in the frame of each torso part. null when the body is not the default one.
function torsoMass(cx) {
  const TN = ['groin', 'stomach', 'chest', 'breast'];
  const sph = TN.map(n => cx.S[n]?.spheres[0]);
  if (sph.some(s => !s) || TN.some(n => !cx.rest?.[n])) return null;
  const O = TN.map(n => V(...cx.rest[n][1]));
  const W = sph.map((s, i) => ({c: s.c.clone().add(O[i]), r: s.r}));
  const z0 = Math.min(...W.map(s => s.c.z - s.r)), z1 = Math.max(...W.map(s => s.c.z + s.r)), n = Math.ceil((z1 - z0) / 0.01);
  const F = [], Bk = [], Wd = [];
  for (let k = 0; k <= n; k++) {
    const z = z0 + (z1 - z0) * k / n;
    let f = -9, b = -9, w = 0;
    for (const s of W) { const d = z - s.c.z; if (Math.abs(d) > s.r + 1e-9) continue; const h = Math.sqrt(Math.max(0, s.r * s.r - d * d)); f = Math.max(f, s.c.x + h); b = Math.max(b, h - s.c.x); w = Math.max(w, h); }
    F.push(f); Bk.push(b); Wd.push(w);
  }
  // least concave curve above the samples: fills the notches between the spheres
  const hull = (A, cap) => {
    const st = [];
    for (let i = 0; i <= n; i++) {
      while (st.length >= 2) { const a = st[st.length - 2], b = st[st.length - 1]; if ((A[b] - A[a]) * (i - a) <= (A[i] - A[a]) * (b - a)) st.pop(); else break; }
      st.push(i);
    }
    const out = A.slice();
    for (let k = 0; k < st.length - 1; k++) for (let i = st[k]; i <= st[k + 1]; i++) out[i] = Math.min(A[i] + cap, lerp(A[st[k]], A[st[k + 1]], (i - st[k]) / (st[k + 1] - st[k] || 1)));
    return out;
  };
  const zb = W[3].c.z;
  const Fh = hull(F, 0.034).map((f, k) => { const z = z0 + (z1 - z0) * k / n, e = Math.sin(Math.PI * k / n) ** 0.5; return Math.min(F[k] + 0.04 * e, f + 0.03 * e * Math.exp(-(((z - zb + 0.03) / 0.12) ** 2))); });
  const Bh = hull(Bk, 0.034), Wh = hull(Wd, 0.034);
  const at = z => {
    const x = clamp((z - z0) / (z1 - z0), 0, 1) * n, i = Math.min(n - 1, Math.floor(x)), t = x - i;
    const f = lerp(Fh[i], Fh[i + 1], t), b = lerp(Bh[i], Bh[i + 1], t), w = lerp(Wh[i], Wh[i + 1], t);
    return {xc: (f - b) / 2, a: Math.max(0, (f + b) / 2), b: Math.max(0, w)};
  };
  const idx = name => TN.indexOf(name);
  const girth = (name, z) => { const o = O[idx(name)], g = at(z + o.z); return {xc: g.xc - o.x, a: g.a, b: g.b}; };
  // push a point of a part out to the torso surface plus a margin, if it lies inside
  const surf = (name, P, margin = 0) => {
    const g = girth(name, P.z), dx = P.x - g.xc, dy = P.y, d = Math.hypot(dx, dy) || 1e-6;
    const rho = g.a * g.b / (Math.hypot(g.b * dx / d, g.a * dy / d) || 1e-6) + margin;
    if (d < rho) { P.x = g.xc + dx / d * rho; P.y = dy / d * rho; }
    return P;
  };
  return {O, at, girth, surf, cut: [z0, O[1].z, O[2].z, O[3].z, z1]};
}

// The outline shell of one torso piece. It is full width inside the piece's own stretch of the
// spine and steps inside the body exactly at the joint, so no ink shows at a seam at rest.
function torsoHull(mass, i, O, ow) {
  const zJ0 = mass.cut[i], zJ1 = mass.cut[i + 1], rings = [];      // [z, radius scale, added to the radii, z to sample]
  // Past a joint the shell runs on over the neighbour and sinks into it over 6 cm. A slope that
  // gentle shows only at the silhouette, where the neighbour's own outline already is.
  const D = 0.06, sink = f => ow - (ow + 0.012) * f;
  if (i > 0) { rings.push([zJ0 - D - 0.008, 0, sink(1)]); for (const f of [1, 0.66, 0.33]) rings.push([zJ0 - D * f, 1, sink(f)]); }
  for (let k = 0, n = Math.ceil((zJ1 - zJ0) / 0.022); k <= n; k++) {
    const z = zJ0 + (zJ1 - zJ0) * k / n;
    // at a free end the shell closes one outline width beyond the surface
    const e0 = i === 0 ? clamp((z - zJ0) / 0.05, 0, 1) : 1, e1 = i === 3 ? clamp((zJ1 - z) / 0.05, 0, 1) : 1;
    rings.push([z - ow * (1 - e0) + ow * (1 - e1), 1, ow * Math.sqrt(Math.min(e0, e1)), z]);
  }
  if (i < 3) { for (const f of [0.33, 0.66, 1]) rings.push([zJ1 + D * f, 1, sink(f)]); rings.push([zJ1 + D + 0.008, 0, sink(1)]); }
  const m = rings.length - 1;
  return sweep({
    radial: 18, ts: rings.map((_, j) => j / m), hint: X, tan: Z,
    spine: t => { const j = clamp(t, 0, 1) * m, j0 = Math.floor(j), j1 = Math.min(m, j0 + 1), f = j - j0;
      const z = lerp(rings[j0][0], rings[j1][0], f), zs = lerp(rings[j0][3] ?? rings[j0][0], rings[j1][3] ?? rings[j1][0], f);
      return V(mass.at(zs).xc - O.x, -O.y, z - O.z); },
    r: t => { const [z, sc, add, zs = z] = rings[Math.round(t * m)], g = mass.at(zs); return [Math.max(0, g.a + add) * sc, Math.max(0, g.b + add) * sc]; },
  });
}

// ---- head ------------------------------------------------------------------------------------
function head(cx, K) {
  const {S, B} = cx, C = cx.costume, {body, comb, beak, ink, bone, brow, fluffy, form, tufts} = K;
  const nk = S.head?.caps[0], sk = S.head?.spheres[0];
  if (!nk || !sk) return generic(cx, 'head');
  const bag = cx.part('head'), c = sk.c, hr = sk.r * 1.0;
  cx.headInfo = {c, hr};
  // neck: the hackle, in the accent colour
  const n0 = nk.a.clone().add(V(-0.012, 0, -0.07));
  bag.add('accentF', limb(n0, c, nk.r + 0.034, nk.r + 0.012, {segs: 6, radial: 12, uv: [4, 2], col: (t, a) => mul([1, 1, 1], 0.82 + 0.18 * Math.cos(a))}), OW);
  // the fringe of the cape
  const nMid = nk.a.clone().lerp(nk.b, 0.72);
  for (let i = 0; i < 11; i++) {
    const phi = (i + 0.5) / 11 * 2 * Math.PI, o2 = V(Math.cos(phi), Math.sin(phi), 0), front = Math.cos(phi) > 0.45;
    const base = nMid.clone().addScaledVector(o2, nk.r * 0.95);
    bag.add('accentF', blade({base, dir: V(o2.x * 0.5, o2.y * 0.5, -0.86).normalize(), len: front ? 0.14 : 0.2, w: 0.048, th: 0.014, radial: 4, hint: V(-o2.y, o2.x, 0),
      tip: 1.4, uv: [1, 1.5], flip: true, col: mul([1, 1, 1], i % 2 ? 0.8 : 0.97)}), OWF);
  }
  // skull
  const eyeZ = hr * 0.26, eyeV = Math.acos(-eyeZ / (hr * 0.96)) / Math.PI;
  cx.eyeV = eyeV;
  bag.add(C === 'luchador' ? 'mask' : 'soft', blob(c, [hr * 1.03, hr * 0.93, hr * 0.96], {radial: 18, segs: 10,
    uv: C === 'luchador' ? [1, 1] : [4, 2], col: C === 'luchador' ? [1, 1, 1] : form(body, 1.04)}), OW);
  if (fluffy) tufts(bag, c, hr, -hr * 0.35, 7, 0.03, 'soft', body, 0.75);      // cheek muffs
  // beak: hooked upper part, short lower part
  const b0 = c.clone().add(V(hr * 0.74, 0, -0.004));
  bag.add('plain', sweep({segs: 7, radial: 10, spine: bez(b0, b0.clone().add(V(0.085, 0, 0.016)), b0.clone().add(V(0.125, 0, -0.045))), hint: Y,
    r: t => [0.04 * (1 - t) ** 0.62, 0.03 * (1 - t) ** 0.7], col: (t, a) => mix(beak, mul(beak, 0.72), clamp(t * 1.3 - 0.5, 0, 1))}), 0.008);
  const b1 = c.clone().add(V(hr * 0.72, 0, -0.03));
  bag.add('plain', sweep({segs: 4, radial: 8, spine: bez(b1, b1.clone().add(V(0.05, 0, -0.012)), b1.clone().add(V(0.085, 0, -0.012))), hint: Y,
    r: t => [0.031 * (1 - t) ** 0.6, 0.017 * (1 - t) ** 0.7], col: mul(beak, 0.82)}), 0.008);
  // eyes (the moving parts are made in chicken.js), with a brow ridge for attitude
  for (const s of [-1, 1]) {
    const e = c.clone().add(V(hr * 0.62, s * hr * 0.6, eyeZ));
    cx.eyes.push({c: e.toArray(), f: V(0.72, s * 0.68, 0.08).normalize().toArray(), r: 0.038});
    const p0 = e.clone().add(V(-0.034, s * 0.02, 0.04)), p2 = e.clone().add(V(0.046, -s * 0.012, 0.012));
    bag.add(C === 'luchador' ? 'accentP' : 'plain', sweep({segs: 5, radial: 7, spine: bez(p0, p0.clone().lerp(p2, 0.5).add(V(0.004, s * 0.014, 0.012)), p2), hint: Z,
      r: t => 0.0155 * Math.sin(Math.PI * clamp(t, 0.03, 0.97)) ** 0.5, col: C === 'luchador' ? [0.5, 0.5, 0.5] : brow}), OWS);
    // ear patch
    if (C !== 'luchador') bag.add('plain', blob(c.clone().add(V(-hr * 0.05, s * hr * 0.86, -hr * 0.12)), [0.02, 0.01, 0.026], {segs: 4, radial: 7, col: mul(comb, 0.9)}), 0);
    // wattle on a spring
    const pw = c.clone().add(V(hr * 0.72, s * 0.024, -hr * 0.5));
    const small = B.comb === 'pea' || B.comb === 'crest' ? 0.75 : B.comb === 'flop' ? 1.2 : 1;
    cx.sub('head', 'wattle' + s, pw, {arm: [0, 0, -0.07 * small], k: 750, c: 10, max: 0.7, sag: 0.3})
      .add('plain', limb(pw.clone().add(V(0, 0, 0.012)), pw.clone().add(V(0.004, 0, -0.07 * small)), 0.014, 0.027 * small, {segs: 3, radial: 8, col: t => mul(comb, 1 - 0.2 * t)}), 0.008);
  }
  // comb on a spring
  const top = a => c.clone().add(V(Math.sin(a) * hr * 1.0, 0, Math.cos(a) * hr * 0.93));
  const piv = top(0).add(V(0, 0, -0.01));
  const cb = cx.sub('head', 'comb', piv, {arm: [0, 0, 0.09], k: 1100, c: 12, max: 0.32});
  const kind = C === 'punk' ? 'mohawk' : B.comb;
  const lobes = (angs, hs, w, th, o = {}) => angs.forEach((a, i) => {
    const base = top(a).addScaledVector(V(Math.sin(a), 0, Math.cos(a)), -0.014);
    cb.add(o.bin || 'plain', blade({base, dir: V(Math.sin(a) * 0.75 - (o.lean ?? 0.18), 0, Math.cos(a) * 0.75 + 0.35).normalize(), len: hs[i], w, th, hint: X, tip: o.tip ?? 2.0, root: 0.35,
      bend: o.flop ? V(-0.1, o.flop * (0.25 + 0.75 * i / (angs.length - 1)), -o.flop * 0.6 * (i / (angs.length - 1))) : V(-0.12, 0, 0),
      segs: 6, radial: 8, col: o.col || (t => mul(comb, 0.85 + 0.2 * t))}), o.ow ?? 0.008);
  });
  const ridge = (a0, a1, hgt, th, y = 0, colr = comb) => cb.add('plain', sweep({segs: 8, radial: 7, spine: t => top(lerp(a0, a1, t)).add(V(0, y, -0.006)), hint: Y,
    r: t => { const k = Math.sin(Math.PI * clamp(t, 0.02, 0.98)) ** 0.5; return [th * k, hgt * k]; }, col: colr}), 0.008);
  if (kind === 'single') {
    ridge(1.05, -0.9, 0.024, 0.013);
    lobes([0.85, 0.45, 0.05, -0.35, -0.72], [0.05, 0.075, 0.09, 0.08, 0.06], 0.03, 0.012);
  } else if (kind === 'flop') {
    ridge(1.1, -1.0, 0.03, 0.015);
    lobes([0.9, 0.5, 0.1, -0.3, -0.7, -1.0], [0.06, 0.1, 0.125, 0.125, 0.105, 0.075], 0.038, 0.013, {flop: 0.55});
  } else if (kind === 'pea') {
    ridge(1.0, -0.5, 0.026, 0.013);
    ridge(0.95, -0.35, 0.017, 0.01, 0.017, mul(comb, 0.85));
    ridge(0.95, -0.35, 0.017, 0.01, -0.017, mul(comb, 0.85));
    lobes([0.7, 0.3, -0.1], [0.03, 0.036, 0.03], 0.022, 0.011, {lean: 0.05});
  } else if (kind === 'crest') {
    ridge(1.05, 0.55, 0.018, 0.016);
    const rr = cx.rnd;
    for (let i = 0; i < 11; i++) {
      const th = i === 0 ? 0 : 0.35 + 0.45 * (i % 2) + 0.1 * rr(), ph = i * 2.4;
      const d = V(Math.sin(th) * Math.cos(ph) - 0.25, Math.sin(th) * Math.sin(ph), Math.cos(th)).normalize();
      const s = 0.04 + 0.012 * rr();
      cb.add('feather', blob(c.clone().addScaledVector(d, hr * 0.92 + s * 0.35), [s, s, s * 1.1], {segs: 5, radial: 7, uv: [2, 1], col: mul(body, 0.92 + 0.08 * rr())}), OWF);
    }
  } else if (kind === 'mohawk') {
    lobes([0.95, 0.62, 0.3, 0.0, -0.3, -0.62, -0.95], [0.1, 0.145, 0.175, 0.185, 0.17, 0.14, 0.1], 0.034, 0.013,
      {bin: 'accentP', tip: 1.15, lean: 0.1, col: t => mul([1, 1, 1], 0.7 + 0.3 * t), ow: OWF});
  }
}

/** Fallback for a part of a modded body: a feathered lump on every collision shape. */
export function generic(cx, name) {
  const sh = cx.S[name];
  if (!sh) return null;
  const bag = cx.part(name), body = lin(cx.B.body);
  for (const s of sh.spheres) bag.add('feather', blob(s.c, [s.r + 0.005, s.r + 0.005, s.r + 0.005], {uv: [uvr(s.r), 3], col: body}), OW);
  for (const c of sh.caps) bag.add('feather', limb(c.a, c.b, c.r + 0.005, c.r + 0.005, {uv: [uvr(c.r), 3], col: body}), OW);
  for (const b of sh.boxes) {
    const g = blob(V(0, 0, 0), [b.h.x * 1.25, b.h.y * 1.25, b.h.z * 1.1], {uv: [4, 2], col: body});
    g.applyQuaternion(b.q); g.translate(b.c.x, b.c.y, b.c.z);
    bag.add('feather', g, OW);
  }
  return bag;
}
