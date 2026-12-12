// Cockpit fight camera: the side-on camera of a 3D fighting game, plus a free orbit.
// World units are metres, Z is up.
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const RAD = Math.PI / 180;
const FOV = 32;              // vertical field of view, degrees
const CAM_Z = 1.05;          // camera height in the fight framing
const MIN_Z = 0.25;          // the camera never goes below this
const D_MIN = 3.4, D_MAX = 9;
const EDGE = 0.04;            // past the far limit: the least free picture on each side
const D_HARD = 16;            // the camera never pulls back further than this
const MARGIN = 0.18;         // free picture on each side of the fighters
const V_MARGIN = 0.08;       // free picture above the highest and below the lowest point
const BODY = 0.35;           // half-width of one fighter seen side-on
const HEAD_PAD = 0.38;       // the `head` part is the neck base; the skull and comb sit above it
const LEG = 0.95;            // a standing fighter reaches this far below its groin
const T_POS = 0.35, T_TURN = 0.6, TURN_MAX = 60 * RAD;
const DEAD_GAP = 0.3;        // closer than this, the line between the fighters is unstable
const START_BEAT = 2.2;
const FINISH_DELAY = 1.2;    // the end-of-bout slow motion runs first
const ORBIT_RATE = 14 * RAD, ORBIT_Z = 0.55, ORBIT_DIST = 3.8;
const RETURN_TIME = 0.9;     // free camera -> fight camera
const DRAG_PX = 4;

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = t => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const smoother = t => { t = clamp(t, 0, 1); return t * t * t * (t * (t * 6 - 15) + 10); };
const wrapPi = a => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));

// Critically damped spring, integrated exactly, so the result does not depend on the frame rate.
// `time` is the time to close about 90 % of a step.
class Spring {
  constructor(time) { this.x = 0; this.v = 0; this.time = time; }
  snap(x) { this.x = x; this.v = 0; }
  step(target, dt, time = this.time) {
    const w = 4 / time, d = this.x - target, e = Math.exp(-w * dt), t = (this.v + w * d) * dt;
    this.x = target + (d + t) * e;
    this.v = (this.v - w * t) * e;
    return this.x;
  }
}

export class FightCamera {
  constructor(camera, domElement) {
    this.camera = camera;
    this.domElement = domElement;
    this.mode = 'fight';
    this.onModeChange = null;          // (mode) => void
    this.dragSwitches = true;          // a drag or the wheel in fight mode switches to free mode
    const mq = typeof matchMedia === 'function' ? matchMedia('(prefers-reduced-motion: reduce)') : null;
    this.reducedMotion = !!(mq && mq.matches);
    this._mq = mq;
    this._onMq = e => { this.reducedMotion = e.matches; };
    if (mq && mq.addEventListener) mq.addEventListener('change', this._onMq);

    camera.up.set(0, 0, 1);
    camera.fov = FOV;
    camera.updateProjectionMatrix();

    const c = this.controls = new OrbitControls(camera, domElement);
    c.mouseButtons = {LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: null};
    c.touches = {ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_ROTATE};
    c.enablePan = false;
    c.minDistance = 1.0;
    c.maxDistance = 16;
    c.maxPolarAngle = Math.PI / 2 - 0.04;   // stay above the floor
    c.target.set(0, 0, 0.9);

    // springs of the fight framing
    this._cx = new Spring(T_POS); this._cy = new Spring(T_POS); this._lz = new Spring(T_POS);
    this._dist = new Spring(0.3); this._yaw = new Spring(T_TURN); this._cz = new Spring(0.6);
    this._cz.snap(CAM_Z); this._dist.snap(D_MIN); this._lz.snap(1);
    this._turn = 1;           // 0..1: how much of the turning speed is allowed now
    this._theta = 0;          // unwrapped angle of the line fighter 0 -> fighter 1
    this._inited = false; this._snap = false;
    this._beat = null;        // {t} while the bout-start beat plays
    this._fin = null;         // {t, winner, orbit, theta}
    this._blend = null;       // {t, from: pose} while easing back from the free camera
    this._hit = null;         // {t, s, ph}
    this._focus = null;       // {pos, t, dur}
    this._over = false;
    this._pose = {cx: 0, cy: 0, lz: 1, yaw: 0, dist: D_MIN, cz: CAM_Z};
    this._pos = new THREE.Vector3(); this._look = new THREE.Vector3();
    this._a = new THREE.Vector3(); this._b = new THREE.Vector3();
    this._mid = new THREE.Vector3(0, 0, 0.9);

    // a real drag (not a click on a joint marker) switches to the free camera
    this._down = null;
    this._onDown = ev => { if (ev.button === 0 || ev.pointerType === 'touch') this._down = {x: ev.clientX, y: ev.clientY, id: ev.pointerId}; };
    this._onMove = ev => {
      const d = this._down;
      if (!d || d.id !== ev.pointerId || this.mode !== 'fight' || !this.dragSwitches) return;
      if (Math.hypot(ev.clientX - d.x, ev.clientY - d.y) > DRAG_PX) this.setMode('free');
    };
    this._onUp = ev => { if (this._down && this._down.id === ev.pointerId) this._down = null; };
    this._onWheel = () => { if (this.mode === 'fight' && this.dragSwitches) this.setMode('free'); };
    domElement.addEventListener('pointerdown', this._onDown);
    domElement.addEventListener('pointermove', this._onMove);
    domElement.addEventListener('pointerup', this._onUp);
    domElement.addEventListener('pointercancel', this._onUp);
    domElement.addEventListener('wheel', this._onWheel, {passive: true});
  }

  // 'start' | 'finish' | null: the scripted move that is playing now
  get beat() {
    if (this._beat) return 'start';
    if (this._fin && this._fin.t > 0) return 'finish';
    return null;
  }

  setMode(mode) {
    if (mode !== 'fight' && mode !== 'free') return;
    if (mode === this.mode) return;
    this.mode = mode;
    if (mode === 'free') {
      this._blend = null;
    } else {
      // describe where the free camera is in the terms of the fight framing, then ease from there
      const p = this.camera.position, t = this.controls.target;
      const dx = p.x - t.x, dy = p.y - t.y, d = Math.hypot(dx, dy);
      const yaw = d > 1e-4 ? Math.atan2(dx, -dy) : this._yaw.x;
      this._blend = {t: 0, from: {cx: t.x, cy: t.y, lz: t.z, yaw, dist: d, cz: p.z}};
    }
    if (this.onModeChange) this.onModeChange(mode);
  }

  // Play the bout-start beat. Chooses the side: fighter 0 on the left. The first picture is a cut.
  start(p0, p1) {
    this._theta = Math.atan2(p1.y - p0.y, p1.x - p0.x);
    this._inited = true;
    this._snap = true;
    this._fin = null; this._hit = null; this._focus = null; this._blend = null; this._over = false;
    this._beat = this.reducedMotion ? null : {t: 0};
  }

  // Stop every scripted move (start beat, end orbit, lean, shake). The fight framing stays.
  reset() { this._beat = null; this._fin = null; this._hit = null; this._focus = null; }

  // Push in and shake. strength 0..1; 1 is a hit of 600 damage or more.
  hit(pos, strength = 1) {
    const s = clamp(strength, 0, 1);
    if (s <= 0) return;
    if (this._hit && this._hit.t < 0.1 && this._hit.s >= s) return;
    this._hit = {t: 0, s, ph: (pos ? pos.x * 12.9898 + pos.y * 78.233 + pos.z * 37.719 : 0) % 6.283};
  }

  // Lean toward a place for some seconds.
  focus(pos, seconds = 0.7) {
    this._focus = {pos: new THREE.Vector3(pos.x, pos.y, pos.z), t: 0, dur: Math.max(0.2, seconds)};
  }

  // The end-of-bout orbit around the winner (0 or 1), or around the middle for a draw (null).
  // It starts after `delay` seconds, the length of the end-of-bout slow motion.
  finish(winner = null, delay = FINISH_DELAY) {
    if (this._fin) { this._fin.winner = winner; return; }
    this._beat = null;
    this._fin = {t: -Math.max(0, delay), winner, orbit: 0};
  }

  // dt: real seconds. ctx: {p0, p1, head0, head1: Vector3, playing, over, winner}
  //   over: the bout has ended and the frame on screen is at or after its last frame.
  update(dt, ctx) {
    dt = clamp(dt || 0, 0, 0.1);
    const {p0, p1} = ctx, h0 = ctx.head0 || p0, h1 = ctx.head1 || p1;
    if (!this._inited) { this._theta = Math.atan2(p1.y - p0.y, p1.x - p0.x); this._inited = true; this._snap = true; }

    // the end orbit follows `over`: it starts when the bout ends and stops when the bout is taken back
    const over = !!ctx.over;
    if (over && !this._over && !this._fin) this.finish(ctx.winner ?? null, 0);
    if (!over && this._over) this._fin = null;
    this._over = over;

    this._solve(dt, p0, p1, h0, h1);
    this._mid.set((p0.x + p1.x) / 2, (p0.y + p1.y) / 2, 0.8);

    if (this.mode === 'free') {
      // as before: the orbit target follows the middle of the two fighters
      const c = this.controls, k = 1 - Math.exp(-3 * dt);
      const sx = (this._mid.x - c.target.x) * k, sy = (this._mid.y - c.target.y) * k, sz = (this._mid.z - c.target.z) * k;
      c.target.x += sx; c.target.y += sy; c.target.z += sz;
      this.camera.position.x += sx; this.camera.position.y += sy; this.camera.position.z += sz;
      if (this._beat) { this._beat.t += dt; if (this._beat.t >= START_BEAT) this._beat = null; }
      if (this._hit) { this._hit.t += dt; if (this._hit.t > 0.45) this._hit = null; }
      c.update();
      return;
    }

    // fight mode: the pose from the springs, then the return blend, the beat, and the hit on top
    let P = {cx: this._cx.x, cy: this._cy.x, lz: this._lz.x, yaw: this._yaw.x, dist: this._dist.x, cz: this._cz.x};
    if (this._blend) {
      const b = this._blend;
      b.t += dt;
      const w = smoother(b.t / RETURN_TIME), f = b.from;
      const yawFrom = P.yaw + wrapPi(f.yaw - P.yaw);
      P = {cx: lerp(f.cx, P.cx, w), cy: lerp(f.cy, P.cy, w), lz: lerp(f.lz, P.lz, w), yaw: lerp(yawFrom, P.yaw, w),
           dist: lerp(f.dist, P.dist, w), cz: lerp(f.cz, P.cz, w)};
      if (b.t >= RETURN_TIME) this._blend = null;
    }
    this._pose = P;
    const pos = this._pos, look = this._look;
    const sn = Math.sin(P.yaw), cs = Math.cos(P.yaw);

    // hit: push in, then shake
    let dist = P.dist, shR = 0, shU = 0;
    if (this._hit) {
      const h = this._hit;
      h.t += dt;
      const env = h.t < 0.04 ? h.t / 0.04 : 1 - smooth((h.t - 0.04) / 0.36);
      dist *= 1 - 0.06 * h.s * env;
      if (!this.reducedMotion && h.t < 0.25) {
        const a = 0.03 * h.s * Math.pow(1 - h.t / 0.25, 2);
        shR = a * Math.sin(h.t * 88 + h.ph);
        shU = a * Math.sin(h.t * 67 + h.ph * 1.7 + 1.3);
      }
      if (h.t > 0.45) this._hit = null;
    }
    look.set(P.cx, P.cy, P.lz);
    pos.set(P.cx + dist * sn, P.cy - dist * cs, P.cz);

    if (this._beat) this._startBeat(dt, p0, p1, h0, h1, sn, cs, pos, look, !!ctx.playing);

    // shake: slide the camera and its target together, across the view
    pos.x += shR * cs; pos.y += shR * sn; pos.z += shU;
    look.x += shR * cs; look.y += shR * sn; look.z += shU;
    if (pos.z < MIN_Z) pos.z = MIN_Z;

    this.camera.position.copy(pos);
    this.camera.up.set(0, 0, 1);
    this.camera.lookAt(look);
    this.controls.target.copy(look);     // so a drag starts the free orbit from this picture
  }

  dispose() {
    const d = this.domElement;
    d.removeEventListener('pointerdown', this._onDown);
    d.removeEventListener('pointermove', this._onMove);
    d.removeEventListener('pointerup', this._onUp);
    d.removeEventListener('pointercancel', this._onUp);
    d.removeEventListener('wheel', this._onWheel);
    if (this._mq && this._mq.removeEventListener) this._mq.removeEventListener('change', this._onMq);
    this.controls.dispose();
  }

  // ---- the fight framing: targets, then springs ------------------------------------------------
  _solve(dt, p0, p1, h0, h1) {
    const dx = p1.x - p0.x, dy = p1.y - p0.y, gap = Math.hypot(dx, dy);
    let mx = (p0.x + p1.x) / 2, my = (p0.y + p1.y) / 2;
    const fin = this._fin;
    if (fin) fin.t += dt;
    const orbitW = fin && fin.t > 0 ? smooth(fin.t / 1.6) : 0;

    // turning: follow the line between the fighters as an unwrapped angle; hold it when they tangle
    if (gap > DEAD_GAP && orbitW === 0) this._theta += wrapPi(Math.atan2(dy, dx) - this._theta);
    if (fin && fin.t > 0) fin.orbit += ORBIT_RATE * orbitW * dt;
    const yawT = this._theta + (fin ? fin.orbit : 0);

    // look height: 0.45 m when both are down, 1.0 m when both stand
    const stand = smooth(((p0.z + p1.z) / 2 - 0.25) / 0.6);
    let lz = lerp(0.45, 1.0, stand);
    const hi = Math.max(p0.z + 0.2, p1.z + 0.2, h0.z + HEAD_PAD, h1.z + HEAD_PAD);
    const lo = Math.max(0, Math.min(p0.z, p1.z, h0.z + 0.2, h1.z + 0.2) - LEG);
    const tanV = Math.tan(FOV * RAD / 2), tanH = tanV * this.camera.aspect;
    const reach = D_MAX * tanV * (1 - V_MARGIN);
    lz = clamp(lz, hi - reach, Math.max(hi - reach, lo + reach));    // a fighter thrown high lifts the view

    // lean toward a place (fracture, torn limb)
    let zoom = 1;
    if (this._focus) {
      const f = this._focus;
      f.t += dt;
      const w = 0.4 * smooth(f.t / 0.15) * (1 - smooth((f.t - f.dur * 0.6) / (f.dur * 0.4)));
      mx = lerp(mx, f.pos.x, w); my = lerp(my, f.pos.y, w); lz = lerp(lz, clamp(f.pos.z, 0.3, 2.5), w);
      zoom = 1 - 0.3 * w;
      if (f.t >= f.dur) this._focus = null;
    }

    // distance: every point fits across the picture with the side margin, and from top to bottom
    const yaw = this._yaw.x, rx = Math.cos(yaw), ry = Math.sin(yaw), fx = -ry, fy = rx;
    const cx = this._snap ? mx : this._cx.x, cy = this._snap ? my : this._cy.x;
    // A point nearer the camera than the centre needs more distance; `depth` is how far behind the centre it is.
    const kH = tanH * (1 - 2 * MARGIN), kEdge = tanH * (1 - 2 * EDGE), kV = tanV * (1 - V_MARGIN);
    let dH = (gap / 2 + BODY) / kH, dEdge = 0, dV = 0;
    for (const [p, h] of [[p0, h0], [p1, h1]]) {
      for (const q of [p, h]) {
        const ox = q.x - cx, oy = q.y - cy, side = Math.abs(ox * rx + oy * ry) + BODY, depth = ox * fx + oy * fy;
        dH = Math.max(dH, side / kH - depth);
        dEdge = Math.max(dEdge, (side + (q === p ? LEG - BODY : 0)) / kEdge - depth);    // a fallen fighter's legs reach out sideways
      }
      const depth = Math.min((p.x - cx) * fx + (p.y - cy) * fy, (h.x - cx) * fx + (h.y - cy) * fy);
      const top = Math.max(p.z + 0.2, h.z + HEAD_PAD), bottom = Math.max(0, Math.min(p.z, h.z + 0.2) - LEG);
      dV = Math.max(dV, (top - lz) / kV - depth, (lz - bottom) / kV - depth);
    }
    // 3.4 m to 9 m. Beyond 9 m only when a fighter would otherwise leave the picture.
    let dist = Math.max(clamp(Math.max(dH, dV), D_MIN, D_MAX), Math.min(dEdge, D_HARD)) * zoom;
    let cz = CAM_Z;

    // end of bout: a slow low orbit around the winner
    if (orbitW > 0) {
      const w = fin.winner === 0 ? [p0, h0] : fin.winner === 1 ? [p1, h1] : null;
      if (w) {
        mx = lerp(mx, w[0].x, 0.8 * orbitW); my = lerp(my, w[0].y, 0.8 * orbitW);
        lz = lerp(lz, clamp((w[0].z + w[1].z) / 2 + 0.05, 0.3, 1.3), orbitW);
      }
      // close on the winner; the loser stays in the picture when it lies within about 2 m
      dist = lerp(dist, w ? clamp((0.8 * gap + BODY) / (tanH * 0.9), ORBIT_DIST, 5.5) : Math.max(dist, ORBIT_DIST), orbitW);
      cz = lerp(CAM_Z, ORBIT_Z, orbitW);
    }

    if (this._snap) {
      this._cx.snap(mx); this._cy.snap(my); this._lz.snap(lz); this._dist.snap(dist); this._cz.snap(cz);
      this._yaw.snap(yawT);
      this._snap = false;
      return;
    }
    this._cx.step(mx, dt); this._cy.step(my, dt); this._lz.step(lz, dt); this._cz.step(cz, dt);
    this._dist.step(dist, dt, dist > this._dist.x ? 0.3 : 0.8);    // pull back fast, push in slowly

    // turning: slower spring, at most 60 degrees per second, and none while the fighters are tangled
    if (Math.abs(yawT - this._yaw.x) > Math.PI) {                  // more than half a turn behind: same picture, shorter way
      this._yaw.x += 2 * Math.PI * Math.round((yawT - this._yaw.x) / (2 * Math.PI));
    }
    this._turn += ((orbitW > 0 || gap > DEAD_GAP ? 1 : 0) - this._turn) * (1 - Math.exp(-dt / 0.12));   // start and stop softly
    const before = this._yaw.x, maxV = TURN_MAX * this._turn;
    this._yaw.step(yawT, dt);
    const step = this._yaw.x - before;
    if (Math.abs(step) > maxV * dt) { this._yaw.x = before + Math.sign(step) * maxV * dt; this._yaw.v = Math.sign(step) * maxV; }
  }

  // ---- bout start: close on fighter 0's head, whip to fighter 1, pull back -------------------------
  _startBeat(dt, p0, p1, h0, h1, sn, cs, pos, look, playing) {
    const b = this._beat;
    b.t += dt;
    const t = b.t;
    if (t >= START_BEAT) { this._beat = null; return; }
    const A = this._a, B = this._b;
    // playback began before the beat ended: leave it now, easing from the last beat picture in 0.5 s
    if (playing && !b.exit && b.pos && t < 1.5) b.exit = {t: 0};
    if (b.exit) {
      b.exit.t += dt;
      const w = smoother(b.exit.t / 0.5);
      pos.set(lerp(b.pos.x, pos.x, w), lerp(b.pos.y, pos.y, w), lerp(b.pos.z, pos.z, w));
      look.set(lerp(b.look.x, look.x, w), lerp(b.look.y, look.y, w), lerp(b.look.z, look.z, w));
      if (b.exit.t >= 0.5) this._beat = null;
      return;
    }
    // the camera's side of the line is (sn, -cs); fighter 0 faces (cs, sn)
    const close = (out, head, face, push) => {
      const d = 1.5 - 0.18 * push;
      out.set(head.x + sn * d * 0.8 + cs * face * d * 0.6, head.y - cs * d * 0.8 + sn * face * d * 0.6, head.z + 0.16);
    };
    const hz = 0.13;   // the skull sits above the `head` part's origin
    if (t < 0.75) {
      close(pos, h0, 1, t / 0.75);
      look.set(h0.x, h0.y, h0.z + hz);
    } else if (t < 1.05) {
      const w = smoother((t - 0.75) / 0.3);
      close(A, h0, 1, 1); close(B, h1, -1, 0);
      pos.lerpVectors(A, B, w);
      look.set(lerp(h0.x, h1.x, w), lerp(h0.y, h1.y, w), lerp(h0.z, h1.z, w) + hz);
    } else if (t < 1.5) {
      close(pos, h1, -1, (t - 1.05) / 0.45);
      look.set(h1.x, h1.y, h1.z + hz);
    } else {
      const w = smoother((t - 1.5) / (START_BEAT - 1.5));
      close(A, h1, -1, 1);
      pos.set(lerp(A.x, pos.x, w), lerp(A.y, pos.y, w), lerp(A.z, pos.z, w));
      look.set(lerp(h1.x, look.x, w), lerp(h1.y, look.y, w), lerp(h1.z + hz, look.z, w));
    }
    if (!b.pos) { b.pos = new THREE.Vector3(); b.look = new THREE.Vector3(); }
    b.pos.copy(pos); b.look.copy(look);
  }
}
