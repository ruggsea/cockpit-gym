// Cockpit hit effects: feathers, impact stars, dust, damage numbers, hit-stop, slow motion, sound.
// Feathers, never blood. World units are metres, Z is up.
import * as THREE from 'three';

const INK = '#15110E', BONE = '#F4ECDD', GOLD = '#F2B632';
const FONT = '"Barlow Condensed", "Arial Narrow", sans-serif';
const BIG_HIT = 600;          // damage of a "big hit": freeze, dust, gold number
const SHOW_MIN = 50;          // smaller hits get feathers only
const FREEZE = 0.08, FREEZE_COOLDOWN = 0.35;
const MAX_FEATHERS = 480, MAX_STARS = 4, MAX_DUST = 16, MAX_NUMBERS = 8;
const FEATHER_LEN = 0.1;      // metres, before the per-feather size factor
const DEFAULT_LOOKS = [
  {accent: [0.886, 0.239, 0.180], feather: [0.957, 0.925, 0.867]},
  {accent: [0.184, 0.420, 0.918], feather: [0.957, 0.925, 0.867]},
];

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const rnd = (a, b) => a + Math.random() * (b - a);

// One feather: a bare quill, then a leaf-shaped vane with a shallow V section and a slight bend.
// It lies in the XY plane, its length along X and centred on the origin, one unit long.
function featherGeometry() {
  const us = [0, 0.13, 0.26, 0.45, 0.64, 0.8, 0.92, 1];
  const pos = [], col = [], idx = [];
  us.forEach((u, i) => {
    const w = u < 0.13 ? 0.012 : 0.02 + 0.15 * Math.pow(Math.sin(Math.PI * Math.pow((u - 0.13) / 0.87, 0.75)), 0.7);
    const z = 0.14 * u * u - 0.05, x = u - 0.5;
    const shade = 1 - 0.28 * u;
    pos.push(x - 0.03, w, z - w * 0.35, x, 0, z, x - 0.03, -w, z - w * 0.35);
    col.push(shade * 0.86, shade * 0.86, shade * 0.86, 1, 1, 1, shade * 0.8, shade * 0.8, shade * 0.8);
    if (i) { const a = (i - 1) * 3, b = i * 3; idx.push(a, a + 1, b, a + 1, b + 1, b, a + 1, a + 2, b + 1, a + 2, b + 2, b + 1); }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

function canvasTexture(w, h, draw) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  if (draw) draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// A comic impact star: a spiky bone-white burst with an Ink outline and a gold core.
function drawStar(g, w) {
  const c = w / 2, spikes = 11;
  const ring = (r1, r2, jitter) => {
    g.beginPath();
    for (let i = 0; i < spikes * 2; i++) {
      const a = (i / (spikes * 2)) * Math.PI * 2 + 0.2;
      const k = 1 + jitter * Math.sin(i * 7.31 + 1.7);
      const r = (i % 2 ? r2 : r1 * k);
      g[i ? 'lineTo' : 'moveTo'](c + Math.cos(a) * r, c + Math.sin(a) * r);
    }
    g.closePath();
  };
  g.lineJoin = 'miter'; g.miterLimit = 6;
  ring(c * 0.9, c * 0.42, 0.14);
  g.lineWidth = w * 0.045; g.strokeStyle = INK; g.stroke();
  g.fillStyle = BONE; g.fill();
  ring(c * 0.5, c * 0.24, 0.12);
  g.fillStyle = GOLD; g.fill();
}

function drawPuff(g, w) {
  const c = w / 2, grad = g.createRadialGradient(c, c, 0, c, c, c);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.55, 'rgba(255,255,255,0.75)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, w, w);
}

export class Fx {
  constructor(scene, camera) {
    this.scene = scene;
    this.viewCamera = camera;      // the THREE camera: damage numbers keep their size on screen
    this.camera = null;            // optional link: a FightCamera; event() calls its hit/focus/finish
    this.onImpact = null;          // optional: (strength 0..1) => void, for example arena.react
    this.muted = false;
    const mq = typeof matchMedia === 'function' ? matchMedia('(prefers-reduced-motion: reduce)') : null;
    this.reducedMotion = !!(mq && mq.matches);
    this._mq = mq;
    this._onMq = e => { this.reducedMotion = e.matches; };
    if (mq && mq.addEventListener) mq.addEventListener('change', this._onMq);

    this._freeze = 0; this._freezeCool = 0; this._slowLimb = 0; this._slowEnd = 0;
    this._slowScale = 0.35; this._endScale = 0.25;
    this._looks = null; this._dq = new Set();
    this.root = new THREE.Group();
    this.root.name = 'fx';
    scene.add(this.root);

    // feathers: one instanced mesh
    this._fGeo = featherGeometry();
    this._fMat = new THREE.MeshLambertMaterial({vertexColors: true, side: THREE.DoubleSide});
    this._feathers = new THREE.InstancedMesh(this._fGeo, this._fMat, MAX_FEATHERS);
    this._feathers.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this._feathers.setColorAt(0, new THREE.Color(1, 1, 1));
    this._feathers.instanceColor.setUsage(THREE.DynamicDrawUsage);
    this._feathers.count = 0;
    this._feathers.frustumCulled = false;
    this.root.add(this._feathers);
    this._f = [];
    for (let i = 0; i < MAX_FEATHERS; i++) {
      this._f.push({x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, yaw: 0, yawV: 0, tum: 0, spin: 0, ph: 0, phV: 0, sx: 0, sy: 0,
                    size: 1, age: 0, life: 0, landed: false, lp: 0, lr: 0, r: 1, g: 1, b: 1});
    }
    this._nF = 0;

    // impact stars, dust puffs, damage numbers: pooled sprites, each with its own material made once
    this._starTex = canvasTexture(256, 256, drawStar);
    this._puffTex = canvasTexture(64, 64, drawPuff);
    const pool = (n, make) => Array.from({length: n}, () => {
      const o = make();
      o.sprite.visible = false;
      this.root.add(o.sprite);
      return o;
    });
    this._stars = pool(MAX_STARS, () => {
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({map: this._starTex, transparent: true, depthTest: false, depthWrite: false, fog: false}));
      sprite.renderOrder = 20;
      return {sprite, t: 0, life: 0, size: 1};
    });
    this._dust = pool(MAX_DUST, () => {
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({map: this._puffTex, color: 0xcdb494, transparent: true, depthWrite: false, opacity: 0}));
      sprite.renderOrder = 5;
      return {sprite, t: 0, life: 0, size: 1, vx: 0, vy: 0, vz: 0};
    });
    this._numbers = pool(MAX_NUMBERS, () => {
      const tex = canvasTexture(256, 128, null);
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({map: tex, transparent: true, depthTest: false, depthWrite: false, fog: false}));
      sprite.renderOrder = 21;
      return {sprite, tex, t: 0, life: 0, size: 1, vz: 0};
    });

    this._m = new THREE.Matrix4(); this._q = new THREE.Quaternion(); this._e = new THREE.Euler(0, 0, 0, 'ZYX');
    this._p = new THREE.Vector3(); this._s = new THREE.Vector3(); this._c = new THREE.Color();
    this._audio = null; this._noise = null; this._lastThump = 0;
  }

  // 1 normally; 0 during the 80 ms freeze of a big hit; 0.35 or 0.25 during slow motion.
  // It runs on real time. The playback loop multiplies its clock by it.
  get timeScale() {
    if (this.reducedMotion) return 1;
    if (this._freeze > 0) return 0;
    if (this._slowEnd > 0) return this._endScale;
    if (this._slowLimb > 0) return this._slowScale;
    return 1;
  }

  // Each bird's colours, as 0..1 sRGB floats: [{accent: [r,g,b], feather: [r,g,b]}, {...}]
  setFighters(list) {
    this._looks = [0, 1].map(i => {
      const l = (list && list[i]) || {}, d = DEFAULT_LOOKS[i];
      const a = l.accent || d.accent, f = l.feather || d.feather;
      return {accent: new THREE.Color().setRGB(a[0], a[1], a[2], THREE.SRGBColorSpace),
              feather: new THREE.Color().setRGB(f[0], f[1], f[2], THREE.SRGBColorSpace),
              bone: new THREE.Color(BONE)};
    });
  }

  // Slow playback to `scale` for `seconds` of real time. kind 'end' is the end-of-bout slow motion.
  slow(scale, seconds, kind = 'limb') {
    if (kind === 'end') { this._endScale = scale; this._slowEnd = Math.max(this._slowEnd, seconds); }
    else { this._slowScale = scale; this._slowLimb = Math.max(this._slowLimb, seconds); }
  }

  // Stop playback for `seconds` of real time (hit-stop).
  freeze(seconds = FREEZE) {
    if (this._freezeCool > 0) return;
    this._freeze = seconds;
    this._freezeCool = seconds + FREEZE_COOLDOWN;
  }

  // One event from frame.events. info: the bout info from the server (only info.accent is read,
  // and only when setFighters was not called).
  event(e, info) {
    if (!e) return;
    if (!this._looks) {
      this.setFighters(info && info.accent ? info.accent.map(a => ({accent: a})) : null);
      if (!(info && info.accent)) this._looksDefault = true;
    }
    const cam = this.camera;
    const pos = e.pos ? this._p.set(e.pos[0], e.pos[1], e.pos[2]) : null;
    const look = this._looks[e.victim === 1 ? 1 : 0];
    switch (e.type) {
      case 'hit': {
        const dmg = e.damage || 0, s = Math.min(1, dmg / 1500), big = dmg >= BIG_HIT;
        this._burst(pos, 4 + Math.round(18 * s), 1.4 + 3.2 * s, look);
        if (dmg >= SHOW_MIN) {
          this._star(pos, 0.2 + 0.32 * s, big ? 0.12 : 0.07);
          this._number(pos, Math.round(dmg), big, s);
        }
        if (big) {
          this._puff(pos, 5, 0.9);
          if (!this.reducedMotion) this.freeze(FREEZE);
          if (this.onImpact) this.onImpact(s);
        }
        const kick = clamp((dmg - 150) / (BIG_HIT - 150), 0, 1);
        if (cam && kick > 0) cam.hit(pos, kick);
        this.thump(s);
        break;
      }
      case 'dismember':
        this._burst(pos, 70, 4.2, look);
        this._star(pos, 0.7, 0.12);
        this._puff(pos, 6, 1.2);
        this.slow(0.35, 0.7);
        if (cam) cam.focus(pos, 0.7);
        if (this.onImpact) this.onImpact(1);
        this.thump(1, true);
        break;
      case 'fracture':
        this._burst(pos, 30, 3.0, look);
        this._star(pos, 0.45, 0.1);
        this._puff(pos, 3, 0.8);
        this.slow(0.35, 0.7);
        if (cam) cam.focus(pos, 0.7);
        this.thump(0.7, true);
        break;
      case 'ko':
      case 'ringout': {
        const out = e.fighters || [];
        if (cam) cam.finish(out.length === 1 ? 1 - out[0] : null, 0.4);
        if (this.onImpact) this.onImpact(1);
        this.thump(1, true);
        break;
      }
      case 'dq':
        this._dq.add(e.fighter);
        if (cam) cam.finish(this._dq.size > 1 ? null : 1 - e.fighter, 0.4);
        break;
      default:   // grip, release: no picture
        break;
    }
  }

  // dt: real seconds. Feathers and dust follow timeScale; stars and numbers run on real time.
  update(dt) {
    dt = clamp(dt || 0, 0, 0.1);
    const ts = this.timeScale, sdt = dt * ts;
    if (this._freeze > 0) this._freeze -= dt;
    else {
      if (this._slowEnd > 0) this._slowEnd -= dt;
      if (this._slowLimb > 0) this._slowLimb -= dt;
    }
    if (this._freezeCool > 0) this._freezeCool -= dt;
    this._stepFeathers(sdt);
    this._stepDust(sdt);
    this._stepStars(dt);
    this._stepNumbers(dt);
  }

  // Remove live effects and stop any freeze or slow motion: for "take back" and new bouts.
  // It also stops the linked camera's beats.
  clear() {
    this._nF = 0;
    this._feathers.count = 0;
    for (const o of this._stars) o.sprite.visible = false, o.life = 0;
    for (const o of this._dust) o.sprite.visible = false, o.life = 0;
    for (const o of this._numbers) o.sprite.visible = false, o.life = 0;
    this._freeze = this._freezeCool = this._slowLimb = this._slowEnd = 0;
    this._dq.clear();
    if (this.camera && this.camera.reset) this.camera.reset();
  }

  dispose() {
    this.clear();
    this.scene.remove(this.root);
    this._fGeo.dispose(); this._fMat.dispose(); this._feathers.dispose();
    this._starTex.dispose(); this._puffTex.dispose();
    for (const o of [...this._stars, ...this._dust, ...this._numbers]) { o.sprite.material.dispose(); if (o.tex) o.tex.dispose(); }
    if (this._mq && this._mq.removeEventListener) this._mq.removeEventListener('change', this._onMq);
    if (this._audio) { try { this._audio.close(); } catch (err) { /* already closed */ } this._audio = null; }
  }

  // A body thud plus a short feathery noise burst. strength 0..1; long: a torn limb or a knock-out.
  thump(strength = 0.5, long = false) {
    if (this.muted) return;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ac = this._audio = this._audio || new AC();
      if (ac.state === 'suspended') ac.resume();
      const now = ac.currentTime;
      if (now - this._lastThump < 0.04 && !long) return;
      this._lastThump = now;
      if (!this._noise) {
        this._noise = ac.createBuffer(1, ac.sampleRate, ac.sampleRate);
        const d = this._noise.getChannelData(0);
        for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
      }
      const s = clamp(strength, 0, 1), len = long ? 0.5 : 0.16;
      const out = ac.createGain();
      out.gain.value = 0.9;
      out.connect(ac.destination);
      // the body: a sine that drops in pitch
      const osc = ac.createOscillator(), og = ac.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(long ? 95 : 120 + 50 * s, now);
      osc.frequency.exponentialRampToValueAtTime(long ? 32 : 48, now + len);
      og.gain.setValueAtTime(0.0001, now);
      og.gain.exponentialRampToValueAtTime(0.25 + 0.6 * s, now + 0.006);
      og.gain.exponentialRampToValueAtTime(0.0001, now + len);
      osc.connect(og); og.connect(out);
      osc.start(now); osc.stop(now + len + 0.02);
      // the slap: low-passed noise
      const noise = (type, freq, q, peak, attack, dur) => {
        const src = ac.createBufferSource(), f = ac.createBiquadFilter(), g = ac.createGain();
        src.buffer = this._noise;
        f.type = type; f.frequency.value = freq; f.Q.value = q;
        g.gain.setValueAtTime(0.0001, now);
        g.gain.exponentialRampToValueAtTime(peak, now + attack);
        g.gain.exponentialRampToValueAtTime(0.0001, now + attack + dur);
        src.connect(f); f.connect(g); g.connect(out);
        src.start(now, Math.random() * 0.4, attack + dur + 0.05);
      };
      noise('lowpass', 280 + 900 * s, 0.7, 0.12 + 0.45 * s, 0.004, long ? 0.3 : 0.09);
      // the feathers: a soft rustle of high noise
      noise('bandpass', 4200, 0.8, 0.03 + 0.07 * s, 0.03, long ? 0.4 : 0.16);
    } catch (err) { /* no sound available */ }
  }

  // ---- feathers --------------------------------------------------------------------------------
  _burst(pos, count, speed, look) {
    for (let i = 0; i < count; i++) {
      let k;
      if (this._nF < MAX_FEATHERS) k = this._nF++;
      else {            // pool full: reuse the feather closest to its end
        k = 0;
        let best = Infinity;
        for (let j = 0; j < MAX_FEATHERS; j += 3) { const r = this._f[j].life - this._f[j].age; if (r < best) { best = r; k = j; } }
      }
      const f = this._f[k];
      // a direction over the whole sphere, biased upward
      const a = Math.random() * Math.PI * 2, u = rnd(-0.35, 1), h = Math.sqrt(1 - u * u), v = speed * rnd(0.35, 1.15);
      f.x = pos.x + rnd(-0.04, 0.04); f.y = pos.y + rnd(-0.04, 0.04); f.z = Math.max(0.03, pos.z + rnd(-0.04, 0.04));
      f.vx = Math.cos(a) * h * v; f.vy = Math.sin(a) * h * v; f.vz = u * v + 0.5;
      f.yaw = rnd(0, 6.283); f.yawV = rnd(-2.5, 2.5);
      f.tum = rnd(0, 6.283); f.spin = rnd(-16, 16);
      f.ph = rnd(0, 6.283); f.phV = rnd(4, 7.5);
      const sa = rnd(0, 6.283);
      f.sx = Math.cos(sa); f.sy = Math.sin(sa);
      f.size = rnd(0.7, 1.45); f.age = 0; f.life = rnd(6, 9); f.landed = false; f.lp = f.lr = 0;
      const pick = Math.random(), c = pick < 0.55 ? look.feather : pick < 0.85 ? look.accent : look.bone, j = rnd(0.82, 1.08);
      f.r = c.r * j; f.g = c.g * j; f.b = c.b * j;
    }
  }

  _stepFeathers(dt) {
    const F = this._f, mesh = this._feathers, m = this._m, q = this._q, e = this._e, p = this._p, s = this._s, c = this._c;
    const drag = Math.exp(-2.4 * dt);
    let n = this._nF;
    for (let i = 0; i < n; i++) {
      const f = F[i];
      f.age += dt;
      if (f.age >= f.life) {              // dead: move the last live feather into this slot
        n--;
        F[i] = F[n]; F[n] = f;
        i--;
        continue;
      }
      let pitch, roll;
      if (!f.landed) {
        f.vz -= 1.3 * dt;
        f.vx *= drag; f.vy *= drag; f.vz *= drag;
        f.ph += f.phV * dt;
        const sway = 0.3 * Math.min(1, f.age * 1.5) * Math.cos(f.ph);      // the side-to-side slide of a falling feather
        f.x += (f.vx + f.sx * sway) * dt;
        f.y += (f.vy + f.sy * sway) * dt;
        f.z += (f.vz + 0.14 * Math.abs(Math.sin(f.ph)) * Math.min(1, f.age)) * dt;
        f.tum += f.spin * Math.exp(-1.8 * f.age) * dt;
        f.yaw += f.yawV * dt;
        pitch = f.tum + 0.45 * Math.sin(f.ph);
        roll = f.tum * 0.7 + 0.8 * Math.cos(f.ph);
        const floor = 0.006 + (i % 9) * 0.0008;
        if (f.z <= floor) {
          f.z = floor; f.landed = true;
          f.lp = Math.atan2(Math.sin(pitch), Math.cos(pitch)); f.lr = Math.atan2(Math.sin(roll), Math.cos(roll));
          if (Math.abs(f.lr) > Math.PI / 2) f.lr -= Math.sign(f.lr) * Math.PI;     // settle on the nearer face
          if (Math.abs(f.lp) > Math.PI / 2) f.lp -= Math.sign(f.lp) * Math.PI;
          f.life = Math.min(f.life, f.age + rnd(4.5, 7.5));
        }
      } else {
        const k = Math.exp(-14 * dt);
        f.lp *= k; f.lr *= k;
      }
      if (f.landed) { pitch = f.lp; roll = f.lr; }
      const scale = FEATHER_LEN * f.size * Math.min(1, f.age / 0.04 + 0.3) * Math.min(1, (f.life - f.age) / 0.6);
      e.set(roll, pitch, f.yaw);
      q.setFromEuler(e);
      m.compose(p.set(f.x, f.y, f.z), q, s.set(scale, scale, scale));
      mesh.setMatrixAt(i, m);
      mesh.setColorAt(i, c.setRGB(f.r, f.g, f.b));
    }
    this._nF = n;
    mesh.count = n;
    if (n) { mesh.instanceMatrix.needsUpdate = true; mesh.instanceColor.needsUpdate = true; }
  }

  // ---- sprites ---------------------------------------------------------------------------------
  _take(pool) {
    let best = pool[0];
    for (const o of pool) { if (o.life <= 0) return o; if (o.life - o.t < best.life - best.t) best = o; }
    return best;
  }

  _star(pos, size, life) {
    const o = this._take(this._stars);
    o.t = 0; o.life = life; o.size = size;
    o.sprite.position.copy(pos);
    o.sprite.material.rotation = Math.random() * Math.PI * 2;
    o.sprite.scale.set(size * 0.8, size * 0.8, 1);
    o.sprite.visible = true;
  }

  _stepStars(dt) {
    for (const o of this._stars) {
      if (o.life <= 0) continue;
      o.t += dt;
      if (o.t >= o.life) { o.life = 0; o.sprite.visible = false; continue; }
      const k = o.size * (0.8 + 0.35 * Math.min(1, o.t / (o.life * 0.5)));     // it snaps open over its first half
      o.sprite.scale.set(k, k, 1);
    }
  }

  _puff(pos, count, spread) {
    for (let i = 0; i < count; i++) {
      const o = this._take(this._dust);
      const a = Math.random() * Math.PI * 2, v = rnd(0.3, 1.0) * spread;
      o.t = 0; o.life = rnd(0.45, 0.75); o.size = rnd(0.16, 0.3) * spread;
      o.vx = Math.cos(a) * v; o.vy = Math.sin(a) * v; o.vz = rnd(0.05, 0.5);
      o.sprite.position.set(pos.x, pos.y, Math.max(0.05, pos.z));
      o.sprite.material.rotation = Math.random() * 6.283;
      o.sprite.material.opacity = 0;
      o.sprite.visible = true;
    }
  }

  _stepDust(dt) {
    const drag = Math.exp(-3.5 * dt);
    for (const o of this._dust) {
      if (o.life <= 0) continue;
      o.t += dt;
      if (o.t >= o.life) { o.life = 0; o.sprite.visible = false; continue; }
      o.vx *= drag; o.vy *= drag; o.vz *= drag;
      const p = o.sprite.position;
      p.x += o.vx * dt; p.y += o.vy * dt; p.z += o.vz * dt;
      const u = o.t / o.life, k = o.size * (0.5 + 1.3 * Math.sqrt(u));
      o.sprite.scale.set(k, k, 1);
      o.sprite.material.opacity = 0.5 * Math.min(1, u * 8) * (1 - u) * (1 - u);
    }
  }

  _number(pos, value, big, s) {
    const o = this._take(this._numbers);
    const cv = o.tex.image, g = cv.getContext('2d');
    g.clearRect(0, 0, cv.width, cv.height);
    g.font = `italic 600 92px ${FONT}`;
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.lineJoin = 'round'; g.lineWidth = 14; g.strokeStyle = INK;
    g.strokeText(String(value), cv.width / 2, cv.height / 2 + 4);
    g.fillStyle = big ? GOLD : BONE;
    g.fillText(String(value), cv.width / 2, cv.height / 2 + 4);
    o.tex.needsUpdate = true;
    o.t = 0; o.life = big ? 1.25 : 1.0; o.size = 0.2 * (0.85 + 0.5 * s); o.vz = 0.75;
    let z = pos.z + 0.3 + 0.25 * s;
    for (const n of this._numbers) {       // two hits in one place at one time: stack the numbers
      if (n !== o && n.life > 0 && n.t < 0.2 && Math.hypot(n.sprite.position.x - pos.x, n.sprite.position.y - pos.y) < 0.3) z = Math.max(z, n.sprite.position.z + n.size * 1.1);
    }
    o.sprite.position.set(pos.x, pos.y, z);
    o.sprite.material.opacity = 1;
    o.sprite.scale.set(0.001, 0.001, 1);
    o.sprite.visible = true;
  }

  _stepNumbers(dt) {
    const cam = this.viewCamera;
    for (const o of this._numbers) {
      if (o.life <= 0) continue;
      o.t += dt;
      if (o.t >= o.life) { o.life = 0; o.sprite.visible = false; continue; }
      o.vz *= Math.exp(-3 * dt);
      o.sprite.position.z += o.vz * dt;
      // pop: overshoot, then settle
      const t = o.t, pop = t < 0.07 ? 0.4 + 0.95 * (t / 0.07) : t < 0.17 ? 1.35 - 0.35 * ((t - 0.07) / 0.1) : 1;
      // keep the size on screen steady as the fight camera pulls back
      const far = cam ? clamp(cam.position.distanceTo(o.sprite.position) / 3.6, 0.6, 2.6) : 1;
      const h = o.size * pop * far;
      o.sprite.scale.set(h * 2, h, 1);
      o.sprite.material.opacity = Math.min(1, (o.life - t) / 0.3);
    }
  }
}
