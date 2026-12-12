// Cockpit: the drawing of a chicken.
//
//   buildChicken(info, fighter, look, style) -> {parts, update(dt, ctx), dispose()}
//
// parts[name] is drawn in the frame of the skeleton part `name`; the caller adds it to the group
// that it moves with the physics. Nothing here feeds back into the physics.
// look.accent is [r, g, b] in 0..1, read as an sRGB colour (the numbers of a colour picker).
import * as THREE from 'three';
import {V, Z, Bag, rng, lin, blob, limb, hullOf, insideShapes, clamp} from './chicken-geo.js';
import {BREEDS as BREED_DEFS, buildBody, generic, INK} from './chicken-body.js';
import {COSTUMES as COSTUME_DEFS, buildCostume} from './chicken-costume.js';
import {acquire, release, featherTex, featherKey, gradientTex, gradientKey, maskTex, maskKey} from './chicken-tex.js';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';

const names = defs => Object.fromEntries(Object.entries(defs).map(([k, v]) => [k, {name: v.name}]));
export const BREEDS = names(BREED_DEFS);
export const COSTUMES = names(COSTUME_DEFS);
export const STYLES = {toon: {name: 'Toon'}, clay: {name: 'Clay'}, physics: {name: 'Physics'}};
// The colour of a loose body feather of each breed, [r, g, b] as sRGB floats, for the hit effects (look/fx.js).
// The `sheen` pattern paints a near-black feather over a white body colour.
export const FEATHERS = Object.fromEntries(Object.entries(BREED_DEFS).map(([k, b]) =>
  [k, new THREE.Color(b.pattern === 'sheen' ? '#20232C' : b.body).convertLinearToSRGB().toArray()]));

// The default skeleton (mods.py BODY): parent and rest origin of each part, right side written as
// y = -1 * value. Used only to place the caps of a torn joint.
const REST = {
  groin: [null, [0, 0, 0.95]], stomach: ['groin', [0, 0, 1.04]], chest: ['stomach', [0, 0, 1.20]],
  breast: ['chest', [0, 0, 1.38]], head: ['breast', [0.06, 0, 1.56]],
  pec: ['breast', [0, 0.13, 1.44]], shoulderball: ['pec', [0, 0.26, 1.44]], bicep: ['shoulderball', [0, 0.26, 1.44]],
  tricep: ['bicep', [0, 0.56, 1.44]], hand: ['tricep', [0, 0.81, 1.44]],
  butt: ['groin', [0, 0.09, 0.92]], hipball: ['butt', [0, 0.13, 0.84]], thigh: ['hipball', [0, 0.13, 0.84]],
  leg: ['thigh', [0, 0.13, 0.48]], foot: ['leg', [0, 0.13, 0.09]],
};
const NEXT = {shoulderball: 'bicep', hipball: 'thigh'};      // a part with no shapes shares its anchor with this one
const ARM = new Set(['pec', 'shoulderball', 'bicep', 'tricep', 'hand']);
const LEG = new Set(['butt', 'hipball', 'thigh', 'leg', 'foot']);

function readShapes(info, fighter) {
  const S = {};
  for (const g of info.geoms) {
    if (g.fighter !== fighter || !g.collides) continue;
    const sh = S[g.part] ||= {spheres: [], caps: [], boxes: []};
    const c = V(...g.pos), q = new THREE.Quaternion(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    if (g.type === 'sphere') sh.spheres.push({c, r: g.size[0]});
    else if (g.type === 'capsule') {
      const ax = V(0, 0, 1).applyQuaternion(q).multiplyScalar(g.size[1]);
      let a = c.clone().sub(ax), b = c.clone().add(ax);
      if (a.lengthSq() > b.lengthSq()) [a, b] = [b, a];       // a is the end nearer the joint
      sh.caps.push({a, b, r: g.size[0]});
    } else if (g.type === 'ellipsoid') sh.spheres.push({c, r: Math.max(g.size[0], g.size[1], g.size[2])});
    else sh.boxes.push({c, h: V(g.size[0], g.size[1], g.size[2]), q});
  }
  return S;
}

function shapeKey(info, fighter) {
  let s = '';
  for (const g of info.geoms) if (g.fighter === fighter && g.collides) {
    s += g.part + g.type + [...g.size, ...g.pos, ...g.quat].map(x => x.toFixed(3)).join(',') + ';';
  }
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (Math.imul(h, 31) + s.charCodeAt(i)) | 0;
  return (h >>> 0).toString(36);
}

// ---- blueprint: all the merged geometry of one breed in one costume. Shared by both fighters. ----
function makeBlueprint(info, fighter, breed, costume) {
  const S = readShapes(info, fighter), B = BREED_DEFS[breed], bags = {}, subs = [];
  const cx = {
    S, B, costume, rest: REST, rnd: rng(20261212), names: info.parts, eyes: [], headInfo: null, eyeV: 0.5,
    part: n => bags[n] ||= new Bag(),
    drawn: n => !!bags[n] || !S[n],
    sub: (part, id, pivot, spring) => { const bag = new Bag(); subs.push({part, id, pivot: pivot.clone(), spring, bag}); return bag; },
  };
  buildBody(cx);
  buildCostume(cx);
  for (const n of info.parts) if (n.startsWith('l_') && !bags['r_' + n.slice(2)] && !bags[n]) generic(cx, n);
  const bp = {S, parts: {}, subs: [], eyes: cx.eyes, eyeV: cx.eyeV, eye: null};
  for (const n in bags) bp.parts[n] = bags[n].finish();
  for (const s of subs) bp.subs.push({part: s.part, id: s.id, pivot: s.pivot.toArray(), spring: s.spring, ...s.bag.finish(s.pivot)});
  if (cx.eyes.length) {
    const r = cx.eyes[0].r, o = V(0, 0, 0), ink = lin(INK);
    const ball = blob(o, [r, r, r], {segs: 9, radial: 18, col: lin('#FFFBF0')});
    const bar = (s) => limb(V(-0.62 * r, -0.62 * r * s, 0), V(0.62 * r, 0.62 * r * s, 0), 0.2 * r, 0.2 * r, {segs: 1, radial: 6, col: ink});
    bp.eye = {
      ball, ballHull: hullOf(ball, 0.007),
      pupil: blob(o, [0.56 * r, 0.56 * r, 0.24 * r], {segs: 6, radial: 16, col: ink}),
      lid: blob(o, [r * 1.1, r * 1.1, r * 1.1], {segs: 6, radial: 10, col: (t) => { const c = lin(B.lid || B.brow); return t > 0.47 && t < 0.53 ? ink : c; }}),
      cross: mergeGeometries([bar(1), bar(-1)], false),
    };
  }
  return bp;
}
function freeBlueprint(bp) {
  const piece = p => { for (const k in p.bins) p.bins[k].dispose(); p.outline?.dispose(); };
  for (const n in bp.parts) piece(bp.parts[n]);
  bp.subs.forEach(piece);
  if (bp.eye) for (const k in bp.eye) bp.eye[k].dispose();
}

// ---- the physics style: the bare collision shapes, as app.js drew them --------------------------
function buildPhysics(info, fighter) {
  const parts = {}, owned = [];
  for (const n of info.parts) parts[n] = new THREE.Group();
  for (const g of info.geoms) {
    if (g.fighter !== fighter || !g.collides) continue;
    let geo;
    if (g.type === 'sphere') geo = new THREE.SphereGeometry(g.size[0], 24, 16);
    else if (g.type === 'capsule') { geo = new THREE.CapsuleGeometry(g.size[0], 2 * g.size[1], 8, 16); geo.rotateX(Math.PI / 2); }
    else if (g.type === 'ellipsoid') { geo = new THREE.SphereGeometry(1, 24, 16); geo.scale(g.size[0], g.size[1], g.size[2]); }
    else geo = new THREE.BoxGeometry(2 * g.size[0], 2 * g.size[1], 2 * g.size[2]);
    const mat = new THREE.MeshStandardMaterial({color: new THREE.Color(g.rgba[0], g.rgba[1], g.rgba[2]), roughness: 0.82, metalness: 0});
    const m = new THREE.Mesh(geo, mat);
    m.position.set(...g.pos);
    m.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    m.castShadow = m.receiveShadow = true;
    parts[g.part]?.add(m);
    owned.push(geo, mat);
  }
  return {
    parts,
    update() {},
    dispose() { for (const n in parts) parts[n].removeFromParent(); owned.forEach(x => x.dispose()); },
  };
}

const _a = V(), _b = V(), _d = V(), _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _s = V(), _m = new THREE.Matrix4();
const DOWN = V(0, 0, -1);

export function buildChicken(info, fighter, look = {}, style = 'toon') {
  if (style === 'physics') return buildPhysics(info, fighter);
  const breed = BREED_DEFS[look.breed] ? look.breed : 'shamo';
  const costume = COSTUME_DEFS[look.costume] ? look.costume : 'none';
  const B = BREED_DEFS[breed], toon = style !== 'clay';
  const ac = look.accent || (info.accent && info.accent[fighter]) || [0.886, 0.239, 0.18];
  const accent = new THREE.Color().setRGB(ac[0], ac[1], ac[2], THREE.SRGBColorSpace);

  const keys = [];
  const take = (key, value) => { keys.push(key); return value; };
  const bpKey = `chicken/bp/${breed}/${costume}/${shapeKey(info, fighter)}`;
  const bp = take(bpKey, acquire(bpKey, () => makeBlueprint(info, fighter, breed, costume), freeBlueprint));

  // ---- materials ----
  const grad = toon ? take(gradientKey, gradientTex()) : null;
  const mk = o => toon ? new THREE.MeshToonMaterial({gradientMap: grad, ...o})
                       : new THREE.MeshStandardMaterial({roughness: 0.9, metalness: 0, ...o});
  const scal = take(featherKey('scallop'), featherTex('scallop'));
  const M = {
    feather: mk({map: take(featherKey(B.pattern), featherTex(B.pattern)), vertexColors: true}),
    soft: mk({map: take(featherKey(B.pattern, true), featherTex(B.pattern, true)), vertexColors: true}),
    tint: mk({map: scal, vertexColors: true}),
    plain: mk({vertexColors: true}),
    accentF: mk({map: scal, color: accent, vertexColors: true}),
    accentP: mk({color: accent, vertexColors: true}),
    outline: new THREE.MeshBasicMaterial({color: INK, side: THREE.BackSide}),
  };
  if (costume === 'luchador') {
    const al = [accent.r, accent.g, accent.b], face = lin(B.lid || B.body);
    M.mask = mk({map: take(maskKey(al, face), maskTex(al, face, bp.eyeV))});
  }

  const mesh = (geo, mat, shadow = true) => {
    const m = new THREE.Mesh(geo, mat);
    m.castShadow = m.receiveShadow = shadow;
    return m;
  };
  const fill = (grp, piece) => {
    for (const bin in piece.bins) grp.add(mesh(piece.bins[bin], M[bin] || M.plain));
    if (toon && piece.outline) grp.add(mesh(piece.outline, M.outline, false));
    return grp;
  };

  // ---- parts ----
  const parts = {};
  for (const n of info.parts) {
    const root = parts[n] = new THREE.Group();
    root.name = 'chicken:' + n;
    const twin = n.startsWith('l_') ? 'r_' + n.slice(2) : null;
    if (bp.parts[n]) fill(root, bp.parts[n]);
    else if (twin && bp.parts[twin]) {           // the left side is the right side, mirrored
      const inner = fill(new THREE.Group(), bp.parts[twin]);
      inner.scale.y = -1;
      root.add(inner);
    }
  }

  // ---- sprung pieces: tail, comb, wattles, cape, ribbons ----
  const springs = [];
  for (const s of bp.subs) {
    if (!parts[s.part]) continue;
    const obj = fill(new THREE.Group(), s);
    obj.position.fromArray(s.pivot);
    parts[s.part].add(obj);
    const arm = V(...s.spring.arm);
    springs.push({obj, arm, len: arm.length(), dir: arm.clone().normalize(), k: s.spring.k, c: s.spring.c, max: s.spring.max,
      sag: s.spring.sag ?? 0.12, p: V(), v: V(), live: false});
  }

  // ---- eyes ----
  const eyes = [];
  if (bp.eye && parts.head) for (const e of bp.eyes) {
    const g = new THREE.Group();
    g.position.fromArray(e.c);
    g.add(mesh(bp.eye.ball, M.plain));
    if (toon) g.add(mesh(bp.eye.ballHull, M.outline, false));
    const pupil = mesh(bp.eye.pupil, M.plain, false), lid = mesh(bp.eye.lid, M.plain, false), cross = mesh(bp.eye.cross, M.plain, false);
    const f = V(...e.f);
    lid.visible = cross.visible = false;
    lid.quaternion.setFromUnitVectors(Z, V(0.2, 0, 1).normalize());
    cross.position.copy(f).multiplyScalar(e.r * 0.95);
    // keep the bars diagonal to the head's up axis, so the cross is always an "x"
    const cxAxis = V().crossVectors(Z, f).normalize(), cyAxis = V().crossVectors(f, cxAxis);
    cross.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(cxAxis, cyAxis, f));
    g.add(pupil, lid, cross);
    parts.head.add(g);
    eyes.push({c: V(...e.c), f, r: e.r, dir: f.clone(), pupil, lid, cross});
  }
  const rnd = rng(977 + fighter * 131);
  let time = 0, nextBlink = 1 + rnd() * 3, blinkEnd = 0;

  // ---- caps for torn joints ----
  let capGeo = null;
  const caps = new Map();       // joint -> [Object3D]
  function makeCaps(joint) {
    const out = [], child = info.joints[joint]?.part;
    if (!child) return out;
    const sideOf = n => n.startsWith('r_') ? -1 : n.startsWith('l_') ? 1 : 0;
    const side = sideOf(child), pre = side < 0 ? 'r_' : side > 0 ? 'l_' : '', base = side ? child.slice(2) : child;
    if (!REST[base]) return out;
    const full = b => (ARM.has(b) || LEG.has(b)) ? pre + b : b;
    const origin = b => { const o = REST[b][1]; return V(o[0], o[1] * (ARM.has(b) || LEG.has(b) ? side : 1), o[2]); };
    const axis = ARM.has(base) ? V(0, side, 0) : LEG.has(base) ? V(0, 0, -1) : V(0, 0, 1);
    let cb = base;
    while (!bp.S[full(cb)] && NEXT[cb]) cb = NEXT[cb];
    let pb = REST[base][0];
    while (pb && !bp.S[full(pb)] && REST[pb][0]) pb = REST[pb][0];
    const sh = bp.S[full(cb)], s0 = sh && (sh.spheres[0] || sh.caps[0]);
    const R = clamp((s0 ? s0.r : sh?.boxes[0] ? Math.min(sh.boxes[0].h.y, sh.boxes[0].h.x) : 0.06) * 0.85, 0.03, 0.09);
    if (!capGeo) {
      const dome = blob(V(0, 0, 0), [1, 1, 0.5], {segs: 5, radial: 10, col: lin('#F6DFAE')});
      const dot = blob(V(0, 0, 0.36), [0.42, 0.42, 0.22], {segs: 3, radial: 8, col: lin('#FFFDF4')});
      capGeo = {hull: hullOf(dome, 0.17), fill: mergeGeometries([dome, dot], false)};
      dome.dispose(); dot.dispose();
    }
    const place = (partName, from, dir, shapes) => {
      const root = parts[partName];
      if (!root) return;
      let d = 0;
      for (let k = 0.3; k >= -0.2; k -= 0.01) if (insideShapes(shapes, _a.copy(from).addScaledVector(dir, k), 0.008)) { d = k; break; }
      const g = new THREE.Group();
      g.add(mesh(capGeo.fill, M.plain));
      if (toon) g.add(mesh(capGeo.hull, M.outline, false));
      g.position.copy(from).addScaledVector(dir, d - R * 0.15);
      g.quaternion.setFromUnitVectors(Z, dir);
      g.scale.setScalar(R);
      root.add(g);
      out.push(g);
    };
    // on the torn-off part: at its joint anchor, facing back along the limb
    if (parts[full(cb)]) place(full(cb), V(0, 0, 0), axis.clone().negate(), bp.S[full(cb)]);
    // on the stump: at the anchor in the parent's frame, facing along the limb
    if (pb && parts[full(pb)]) place(full(pb), origin(base).sub(origin(pb)), axis, bp.S[full(pb)]);
    return out;
  }

  function update(dt, ctx = {}) {
    dt = clamp(dt || 0, 0, 0.1);
    time += dt;
    // springs, driven by the world motion of the part that carries them
    for (const s of springs) {
      const par = s.obj.parent;
      par.updateWorldMatrix(true, false);
      _a.copy(s.obj.position).add(s.arm).applyMatrix4(par.matrixWorld);       // where the tip wants to be
      if (!s.live || s.p.distanceToSquared(_a) > 0.36 || dt === 0) { s.p.copy(_a); s.v.set(0, 0, 0); s.live = true; }
      const n = Math.max(1, Math.ceil(dt * 120)), h = dt / n;
      for (let i = 0; i < n; i++) {
        s.v.addScaledVector(_d.copy(_a).sub(s.p), s.k * h).multiplyScalar(Math.max(0, 1 - s.c * h));
        s.p.addScaledVector(s.v, h);
      }
      par.matrixWorld.decompose(_b, _q, _s);
      _q.invert();
      const lim = s.max * s.len;
      _d.copy(s.p).sub(_a);
      if (_d.length() > lim * 1.5) { _d.setLength(lim * 1.5); s.p.copy(_a).add(_d); }      // the tip cannot lag further than this
      _d.addScaledVector(DOWN, s.sag * s.len).applyQuaternion(_q).clampLength(0, lim);       // gravity makes it droop a little
      _b.copy(s.arm).add(_d).normalize();
      s.obj.quaternion.setFromUnitVectors(s.dir, _b);
    }
    // eyes
    if (eyes.length) {
      const head = parts.head, ko = !!ctx.ko;
      if (time > nextBlink) { blinkEnd = time + 0.13; nextBlink = time + 2 + rnd() * 4; }
      const blink = !ko && time < blinkEnd;
      let tl = null;
      if (ctx.lookAt) {
        head.updateWorldMatrix(true, false);
        tl = _b.copy(ctx.lookAt).applyMatrix4(_m.copy(head.matrixWorld).invert());
      }
      for (const e of eyes) {
        if (tl) {
          _d.copy(tl).sub(e.c);
          if (_d.lengthSq() > 1e-6) {
            _d.normalize();
            const cs = _d.dot(e.f), lim = 0.62;
            if (cs < Math.cos(lim)) {
              _a.copy(_d).addScaledVector(e.f, -cs);
              if (_a.lengthSq() < 1e-8) _a.set(0, 0, 1);
              _d.copy(e.f).multiplyScalar(Math.cos(lim)).addScaledVector(_a.normalize(), Math.sin(lim));
            }
            e.dir.lerp(_d, 1 - Math.exp(-dt * 14)).normalize();
          }
        }
        e.pupil.position.copy(e.dir).multiplyScalar(e.r * 0.86);
        e.pupil.quaternion.setFromUnitVectors(Z, e.dir);
        e.pupil.visible = !ko && !blink;
        e.cross.visible = ko;
        e.lid.visible = blink;
      }
    }
    // caps on torn joints
    const broken = ctx.broken || [];
    for (const j of broken) if (!caps.has(j)) caps.set(j, makeCaps(j));
    for (const [j, list] of caps) { const on = broken.includes(j); for (const g of list) g.visible = on; }
  }

  function dispose() {
    for (const n in parts) parts[n].removeFromParent();
    for (const k in M) M[k].dispose();
    if (capGeo) { capGeo.fill.dispose(); capGeo.hull.dispose(); }
    keys.forEach(release);
  }

  return {parts, update, dispose};
}
