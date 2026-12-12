// Costume pieces for look/chicken.js. Each piece is added to the skeleton part that it sits on, so
// it follows a limb that is torn off. Hard pieces stay within 4 cm of the collision shape.
// Only the right side of paired parts is modelled; chicken.js mirrors it.
import {V, X, Y, Z, lin, mul, clamp, lerp, sweep, blob, limb, blade, ring} from './chicken-geo.js';

export const COSTUMES = {
  none: {name: 'Bare'},
  boxer: {name: 'Boxer'},
  luchador: {name: 'Luchador'},
  karateka: {name: 'Karateka'},
  punk: {name: 'Punk'},
  champion: {name: 'Champion'},
};

const OW = 0.012, OWS = 0.007;
const bez = (p0, p1, p2) => t => p0.clone().multiplyScalar((1 - t) * (1 - t)).addScaledVector(p1, 2 * t * (1 - t)).addScaledVector(p2, t * t);
const W = [1, 1, 1];
const shadeA = (t, a) => mul(W, 0.82 + 0.18 * Math.cos(a));

export function buildCostume(cx) {
  const {S} = cx, C = cx.costume;
  const bone = lin('#F4ECDD'), gold = lin('#F2B632'), goldHi = lin('#FFD765'), dark = lin('#2B2733'), ink = lin('#15110E');
  const gs = S.groin?.spheres[0], ss = S.stomach?.spheres[0], cs = S.chest?.spheres[0], bs = S.breast?.spheres[0];
  const sk = S.head?.spheres[0], nk = S.head?.caps[0], hi = cx.headInfo;

  // a band lying on a sphere from direction (th0, ph0) to (th1, ph1); th from +z, ph from +x
  const band = (part, bin, s, d0, d1, w, col, lift = 0.016) => {
    const bag = cx.part(part);
    const dir = ([th, ph]) => V(Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th));
    const u0 = dir(d0), u1 = dir(d1), om = Math.acos(clamp(u0.dot(u1), -1, 1));
    bag.add(bin, sweep({segs: 10, radial: 6, hint: (t, P) => P.clone().sub(s.c), col,
      spine: t => {
        const d = u0.clone().multiplyScalar(Math.sin((1 - t) * om) / Math.sin(om)).addScaledVector(u1, Math.sin(t * om) / Math.sin(om));
        return cx.surf(part, s.c.clone().addScaledVector(d, s.r + lift), lift);
      },
      r: t => { const k = Math.sin(Math.PI * clamp(t, 0.02, 0.98)) ** 0.25; return [0.008 * k, w * k]; }}), OWS);
  };


  // a closed band around the torso of a part at height z, `lift` outside the plumage
  const girdle = (part, z, lift, sec, o) => {
    const g = cx.girth(part, z), a = g.a + lift, b = g.b + lift;
    return {g, geo: ring(V(g.xc, 0, z), ang => a * b / Math.hypot(b * Math.sin(ang), a * Math.cos(ang)), sec, o), front: V(g.xc + a, 0, z), a, b};
  };

  const cape = (trim) => {
    if (!bs) return;
    const p0 = bs.c.clone().add(V(-bs.r * 0.62, 0, bs.r * 0.74)), len = 0.36;
    const sub = cx.sub('breast', 'cape', p0, {arm: [-0.16, 0, -0.3], k: 90, c: 6, max: 0.3, sag: 0.2});
    const sp = bez(p0, bs.c.clone().add(V(-0.4, 0, 0.03)), bs.c.clone().add(V(-0.34, 0, -len)));
    sub.add('accentP', sweep({segs: 9, radial: 14, spine: sp, hint: Y,
      r: t => { const k = (t < 0.08 ? Math.sqrt(t / 0.08) : 1) * (t > 0.94 ? Math.sqrt(Math.max(0, 1 - ((t - 0.94) / 0.06) ** 2)) : 1); return [lerp(0.13, 0.25, t ** 0.7) * k, 0.011 * Math.sqrt(k)]; },
      warp: (p, t) => { p.x += 0.022 * Math.sin(p.y * 34) * t; },
      col: (t, a) => mul(W, (0.78 + 0.22 * Math.abs(Math.sin(a))) * (1 - 0.18 * t))}), OW);
    if (trim) {   // a rolled collar and an ermine hem
      sub.add('plain', limb(p0.clone().add(V(0.01, -0.12, 0)), p0.clone().add(V(0.01, 0.12, 0)), 0.024, 0.024, {segs: 4, radial: 8, hint: X, col: bone}), OWS);
      for (let i = 0; i < 7; i++) {
        const y = (i - 3) / 3 * 0.215, p = sp(0.95).add(V(0.022 * Math.sin(y * 34) * 0.95, y, 0));
        sub.add('plain', blob(p, [0.022, 0.036, 0.026], {segs: 4, radial: 7, col: mul(bone, i % 2 ? 0.9 : 1)}), OWS);
      }
    } else {
      sub.add('accentP', limb(p0.clone().add(V(0.01, -0.1, 0)), p0.clone().add(V(0.01, 0.1, 0)), 0.02, 0.02, {segs: 3, radial: 8, hint: X, col: mul(W, 0.7)}), OWS);
    }
  };

  if (C === 'boxer') {
    const hand = S.r_hand?.spheres[0];
    if (hand) {
      const bag = cx.part('r_hand'), r = hand.r, c = hand.c;
      bag.add('accentP', blob(c.clone().add(V(0.004, -0.006, 0)), [r + 0.024, r + 0.03, r + 0.02], {radial: 14, col: shadeA}), OW);
      bag.add('accentP', blob(c.clone().add(V(r * 0.8, r * 0.25, -0.004)), [0.03, 0.04, 0.032], {segs: 6, radial: 9, col: mul(W, 0.86)}), OWS);
      bag.add('plain', limb(V(0, -0.012, 0), V(0, 0.022, 0), 0.058, 0.058, {segs: 2, radial: 12, hint: X, col: bone, mod: () => 1.0}), OWS);
      bag.add('plain', limb(c.clone().add(V(r * 0.2, -r * 0.2, r + 0.016)), c.clone().add(V(r * 0.2, r * 0.5, r + 0.012)), 0.007, 0.007, {segs: 1, radial: 6, hint: X, col: bone}), 0);
    }
    if (gs) {
      cx.part('groin').add('plain', girdle('groin', gs.c.z + gs.r * 0.52, 0.012, [0.013, 0.024], {col: bone}).geo, OWS);
      // side stripes
      for (const s of [-1, 1]) band('groin', 'plain', gs, [1.25, s * 1.5], [2.2, s * 1.5], 0.016, bone, 0.01);
    }
    const th = S.r_thigh?.caps[0];
    if (th) {
      const bag = cx.part('r_thigh'), e = th.a.clone().lerp(th.b, 0.3);
      bag.add('accentP', limb(th.a, e, th.r + 0.036, th.r + 0.032, {segs: 3, radial: 14, col: shadeA}), OW);
      bag.add('plain', ring(th.a.clone().lerp(th.b, 0.36), th.r + 0.03, [0.008, 0.013], {col: bone, axis: th.b.clone().sub(th.a).normalize()}), OWS);
    }
    const ft = S.r_foot?.boxes[0];
    if (ft) {
      const bag = cx.part('r_foot'), c = ft.c, h = ft.h, zf = c.z - h.z, x0 = c.x - h.x + 0.004, x1 = c.x + h.x + 0.004;
      const ta = clamp((0 - x0) / (x1 - x0), 0, 1);
      bag.add('accentP', sweep({segs: 10, radial: 12, spine: t => V(lerp(x0, x1, t), c.y, zf + h.z), hint: Y,
        r: t => { const k = Math.sqrt(Math.max(0, 1 - Math.abs(2 * t - 1) ** 3.2)); return [h.y * (0.78 + 0.16 * t) * k, h.z * k]; },
        warp: (p, t) => { if (p.z > zf + h.z) p.z += 0.034 * Math.exp(-(((t - ta) / 0.2) ** 2)); },
        col: (t, a) => Math.sin(a) < -0.55 ? [0.22, 0.22, 0.22] : t > 0.8 ? mul(W, 0.75) : W}), OW);
      bag.add('accentP', limb(V(0, 0, 0.03), V(0, 0, -0.02), 0.053, 0.05, {segs: 2, radial: 12, col: shadeA}), OWS);
      bag.add('plain', ring(V(0, 0, 0.05), 0.05, [0.01, 0.012], {col: bone, segs: 14}), OWS);
      for (let k = 0; k < 3; k++) {
        const x = 0.05 + 0.03 * k, z = zf + 2 * h.z - 0.004 + 0.02 * Math.exp(-(((x - 0) / 0.055) ** 2));
        bag.add('plain', limb(V(x, c.y - 0.026, z), V(x, c.y + 0.026, z), 0.006, 0.006, {segs: 1, radial: 6, hint: X, col: bone}), 0);
      }
    }
  }

  if (C === 'luchador') {
    const tr = S.r_tricep?.caps[0];
    if (tr) {
      const bag = cx.part('r_tricep');
      const fo = cx.foil?.r_tricep, fd = cx.foil?.fdir || X, off = fo ? fo.off : 0, ry = (fo ? fo.ry : tr.r) + 0.014, k = fo ? (fo.rx + 0.014) / ry : 1;
      const at = f => tr.a.clone().lerp(tr.b, f).addScaledVector(fd, off);
      bag.add('accentP', limb(at(0.74), at(0.96), ry, ry, {segs: 2, radial: 14, hint: fd, mod: () => [k, 1], col: shadeA}), OWS);
      for (const f of [0.8, 0.9]) bag.add('plain', limb(at(f - 0.004), at(f + 0.004), ry + 0.004, ry + 0.004, {segs: 1, radial: 14, hint: fd, mod: () => [(fo ? fo.rx + 0.018 : ry + 0.004) / (ry + 0.004), 1], col: bone}), 0);
    }
    cape(false);
  }

  if (C === 'karateka') {
    if (bs) {
      band('breast', 'plain', bs, [0.8, -1.25], [1.95, 0.5], 0.034, mul(bone, 0.9), 0.012);
      band('breast', 'plain', bs, [0.8, 1.25], [1.95, -0.5], 0.034, bone, 0.02);
    }
    if (cs) {
      band('chest', 'plain', cs, [1.0, 0.42], [2.1, 0.1], 0.034, mul(bone, 0.9), 0.012);
      band('chest', 'plain', cs, [1.0, -0.42], [2.1, -0.05], 0.034, bone, 0.02);
    }
    if (ss) {
      const bag = cx.part('stomach'), gd = girdle('stomach', ss.c.z, 0.012, [0.011, 0.028], {col: shadeA, segs: 24});
      bag.add('accentP', gd.geo, OWS);
      const k = gd.front.clone().add(V(0.008, 0, 0));
      bag.add('accentP', blob(k, [0.022, 0.032, 0.028], {segs: 5, radial: 8, col: mul(W, 0.8)}), OWS);
      for (const s of [-1, 1]) bag.add('accentP', blade({base: k.clone().add(V(0, s * 0.012, -0.005)), dir: V(0.22, s * 0.42, -0.88).normalize(), len: 0.15, w: 0.022, th: 0.008,
        hint: Y, tip: 4, root: 0.2, bend: V(-0.15, 0, 0), col: mul(W, s > 0 ? 1 : 0.85)}), OWS);
    }
    if (sk && hi) {
      const bag = cx.part('head'), z = hi.hr * 0.64, k = Math.sqrt(1 - (z / (hi.hr * 0.96)) ** 2), a = hi.hr * 0.93 * k + 0.007, b = hi.hr * 1.03 * k + 0.007;
      const c = V(hi.c.x, hi.c.y, hi.c.z + z);
      bag.add('accentP', ring(c, ang => a * b / Math.hypot(b * Math.cos(ang), a * Math.sin(ang)), [0.008, 0.021], {col: shadeA, segs: 22}), OWS);
      const kn = c.clone().add(V(-b, 0, 0));
      bag.add('accentP', blob(kn, [0.016, 0.022, 0.02], {segs: 4, radial: 7, col: mul(W, 0.8)}), OWS);
      const sub = cx.sub('head', 'ribbon', kn, {arm: [-0.16, 0, -0.12], k: 160, c: 5, max: 0.8, sag: 0.4});
      for (const s of [-1, 1]) sub.add('accentP', blade({base: kn.clone(), dir: V(-0.8, s * 0.22, -0.5 - 0.12 * s).normalize(), len: 0.23 + 0.03 * s, w: 0.02, th: 0.006,
        hint: V(0.4, 0, -0.9).normalize(), tip: 5, root: 0.15, bend: V(0, 0, -0.2), segs: 6, col: mul(W, s > 0 ? 1 : 0.85)}), OWS);
    }
  }

  if (C === 'punk') {
    if (nk) {
      const bag = cx.part('head'), c = nk.a.clone().lerp(nk.b, 0.52), ax = nk.b.clone().sub(nk.a).normalize(), R = nk.r + 0.034;
      bag.add('plain', ring(c, R, [0.011, 0.02], {col: dark, axis: ax, segs: 16}), OWS);
      const u = V().crossVectors(ax, Y).normalize(), v = V().crossVectors(ax, u);
      for (let i = 0; i < 8; i++) {
        const an = (i + 0.5) / 8 * 2 * Math.PI, o = u.clone().multiplyScalar(Math.cos(an)).addScaledVector(v, Math.sin(an));
        const p = c.clone().addScaledVector(o, R + 0.006);
        bag.add('plain', sweep({segs: 2, radial: 6, spine: t => p.clone().addScaledVector(o, 0.034 * t), hint: ax, r: t => 0.012 * (1 - t), col: t => lerp3(gold, goldHi, t)}), 0.004);
      }
    }
    const vest = (name, s, z0, z1, open, hem) => {
      if (!s) return;
      const gz = t => cx.girth(name, s.c.z + lerp(z0, z1, t) * s.r);
      cx.part(name).add('plain', sweep({segs: 7, radial: 20, arc: [open, 2 * Math.PI - open], hint: X, tan: Z,
        spine: t => V(gz(t).xc, 0, s.c.z + lerp(z0, z1, t) * s.r),
        r: t => { const g = gz(t); return [g.a + 0.018, g.b + 0.018]; },
        warp: hem ? (p, t, a) => { if (t < 0.01) p.z += Math.sin(a * 7) > 0 ? -0.04 : 0.012; } : (p, t, a) => { p.x += 0; },
        col: (t, a) => mul(dark, 0.8 + 0.5 * t)}), OWS);
    };
    vest('chest', cs, -0.5, 0.42, 0.4, true);
    vest('breast', bs, -0.38, 0.2, 0.55, false);
    if (bs) for (const s of [-1, 1]) for (const z of [-0.45, -0.15]) {      // studs down the lapels
      const d = V(Math.cos(0.95), s * Math.sin(0.95), z).normalize();
      cx.part('breast').add('plain', blob(cx.surf('breast', bs.c.clone().addScaledVector(d, bs.r + 0.024), 0.026), [0.014, 0.014, 0.014], {segs: 4, radial: 6, col: gold}), 0.004);
    }
  }

  if (C === 'champion') {
    if (ss) {
      const bag = cx.part('stomach'), gd = girdle('stomach', ss.c.z, 0.012, [0.012, 0.036], {col: (t, a) => lerp3(gold, goldHi, 0.5 + 0.5 * Math.sin(a)), segs: 24});
      bag.add('plain', gd.geo, OWS);
      const p = gd.front.clone();
      bag.add('plain', blob(p, [0.02, 0.075, 0.062], {segs: 6, radial: 12, col: (t, a) => lerp3(gold, goldHi, t)}), OWS);
      bag.add('accentP', blob(p.clone().add(V(0.016, 0, 0)), [0.014, 0.03, 0.03], {segs: 5, radial: 8, col: W}), 0.004);
      for (const s of [-1, 1]) {
        const q = V(gd.g.xc + Math.cos(0.85) * gd.a, s * Math.sin(0.85) * gd.b, ss.c.z);
        bag.add('plain', blob(q, [0.026, 0.026, 0.045], {segs: 5, radial: 8, col: goldHi}), OWS);
      }
    }
    if (sk && hi) {
      const crest = cx.B.comb === 'crest';       // a crest carries the crown on top
      const bag = cx.part('head'), z = hi.hr * (crest ? 1.62 : 0.8), R = hi.hr * (crest ? 0.5 : 0.6) + 0.006, c = V(hi.c.x - (crest ? 0.02 : 0.004), hi.c.y, hi.c.z + z);
      bag.add('plain', ring(c, R, [0.009, 0.02], {col: (t, a) => lerp3(gold, goldHi, 0.5 + 0.5 * Math.sin(a)), segs: 18}), OWS);
      for (let i = 0; i < 6; i++) {
        const an = (i + 0.5) / 6 * 2 * Math.PI, o = V(Math.cos(an), Math.sin(an), 0), p = c.clone().addScaledVector(o, R).add(V(0, 0, 0.008));
        bag.add('plain', blade({base: p, dir: V(o.x * 0.25, o.y * 0.25, 1).normalize(), len: 0.062, w: 0.02, th: 0.008, hint: V(-o.y, o.x, 0), tip: 1.2, root: 0.25, segs: 4, col: t => lerp3(gold, goldHi, t)}), OWS);
        bag.add('accentP', blob(p.clone().addScaledVector(o, 0.008).add(V(0, 0, -0.008)), [0.008, 0.008, 0.008], {segs: 3, radial: 6, col: W}), 0);
      }
    }
    cape(true);
  }
}

function lerp3(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
