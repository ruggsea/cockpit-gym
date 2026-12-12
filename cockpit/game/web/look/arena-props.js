// Cockpit arena: the props of the wantilan (sky, palms, crowd, fence, pillars, roof, lanterns,
// motes) and the shader patch that every arena material shares.
import * as THREE from 'three';
import * as paint from './arena-paint.js';
import {PAL, rng} from './arena-paint.js';

const TAU = Math.PI * 2;

// Layout, in metres from the centre. Nothing but the floor is closer than 6 m.
export const LAYOUT = {
  pit: 4.5,
  fence: 6.25, fenceH: 0.78,
  pillar: 6.5, pillarH: 6.5, pillarPhase: Math.PI / 8,
  string: 3.95, sag: 0.7,                        // lantern strings: height at the pillar, sag
  crowd: [[8.0, 0.30], [9.1, 0.75], [10.2, 1.20]],   // radius, bench height
  roofHi: [6.6, 6.6, 9.2, 4.9],                  // inner radius, inner z, outer radius, outer z
  roofLo: [8.4, 5.0, 12.2, 3.5],
  palms: [15, 27],
};

// ---- shared shader patch ---------------------------------------------------------------------
// Adds to a built-in material:
//   haze   mixes the colour toward the Haze colour by distance from the centre of the arena
//          (half at uHazeR), so the fighters stay clear wherever the camera is
//   near   dithers away whatever stands between the camera and the fighters
//   pool   darkens the albedo away from the centre, as under a hanging lamp (floor, chalk)
//   crowd  picks an atlas cell per instance, sways, and jumps on react()
//   floor  samples the earth textures by world position
//   round  shades an unlit post by how far each face turns away from the pit, so it reads round
export function patch(mat, U, o = {}) {
  o = {haze: 1, near: true, pool: false, crowd: false, floor: null, round: false, ...o};
  mat.fog = false;
  if (o.floor) mat.userData.arenaTextures = Object.values(o.floor).map(u => u.value).filter(v => v && v.isTexture);
  mat.onBeforeCompile = sh => {
    sh.uniforms.uHaze = U.uHaze;
    sh.uniforms.uHazeR = U.uHazeR;
    sh.uniforms.uFocus = U.uFocus;
    sh.uniforms.uTime = U.uTime;
    sh.uniforms.uJump = U.uJump;
    sh.uniforms.uHazeAmt = {value: o.haze};
    if (o.floor) Object.assign(sh.uniforms, o.floor);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>
        varying vec3 vWPos;
        ${o.round ? 'varying float vRound;' : ''}
        ${o.crowd ? 'uniform float uTime; uniform float uJump; attribute float aSeed; attribute float aCell;' : ''}`)
      .replace('#include <uv_vertex>', `#include <uv_vertex>
        ${o.crowd ? `vMapUv = (uv + vec2(mod(aCell, ${paint.CROWD_CELLS[0]}.0), floor(aCell / ${paint.CROWD_CELLS[0]}.0)))
                              / vec2(${paint.CROWD_CELLS[0]}.0, ${paint.CROWD_CELLS[1]}.0);` : ''}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        ${o.crowd ? `
        float ph_ = aSeed * 6.2832;
        transformed.x += sin(uTime * (1.1 + aSeed) + ph_) * 0.016 * uv.y;
        transformed.z += (0.5 + 0.5 * sin(uTime * 0.7 + ph_ * 3.0)) * 0.006 * uv.y;
        transformed.z += uJump * 0.042 * (0.55 + 0.45 * fract(aSeed * 7.31));` : ''}`)
      .replace('#include <project_vertex>', `#include <project_vertex>
        vec4 wp_ = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          wp_ = instanceMatrix * wp_;
        #endif
        vWPos = (modelMatrix * wp_).xyz;
        ${o.round ? `
        vec4 wn_ = vec4(normal, 0.0);
        #ifdef USE_INSTANCING
          wn_ = instanceMatrix * wn_;
        #endif
        vRound = dot(normalize((modelMatrix * wn_).xy + 1e-5), -normalize(vWPos.xy));` : ''}`);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec3 vWPos;
        ${o.round ? 'varying float vRound;' : ''}
        uniform vec3 uHaze; uniform float uHazeR; uniform float uHazeAmt; uniform vec3 uFocus;
        ${o.floor ? 'uniform sampler2D uPit; uniform float uPitSize; uniform float uPitR;' : ''}`)
      .replace('#include <tonemapping_fragment>', `
        ${o.near ? `{
          float dc_ = distance(vWPos, cameraPosition), df_ = distance(uFocus, cameraPosition);
          float keep_ = smoothstep(df_ + 0.4, df_ + 2.4, dc_);
          float n_ = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
          if (keep_ < n_) discard;
        }` : ''}
        ${o.round ? 'gl_FragColor.rgb *= mix(0.5, 1.08, smoothstep(-0.1, 1.0, vRound));' : ''}
        {
          float hr_ = length(vWPos.xy) / uHazeR;
          float hz_ = (1.0 - exp(-0.6931 * hr_ * hr_)) * uHazeAmt;
          ${o.floor ? 'hz_ = min(hz_, mix(0.8, 1.0, smoothstep(30.0, 110.0, hr_ * uHazeR)));' : ''}
          gl_FragColor.rgb = mix(gl_FragColor.rgb, uHaze, hz_);
        }
        #include <tonemapping_fragment>`);
    if (o.floor) {
      sh.fragmentShader = sh.fragmentShader.replace('#include <map_fragment>', `
        {
          vec2 fp_ = vWPos.xy;
          float fr_ = length(fp_);
          vec3 earth_ = texture2D(map, fp_ / 3.0).rgb;
          earth_ *= mix(0.86, 1.10, texture2D(map, fp_.yx / 8.3 + 0.37).g * 1.6);
          vec4 ov_ = texture2D(uPit, fp_ / uPitSize + 0.5);
          ov_.a *= step(max(abs(fp_.x), abs(fp_.y)), uPitSize * 0.5 - 0.02);
          earth_ = mix(earth_, ov_.rgb, ov_.a);
          earth_ *= mix(1.0, 0.66, smoothstep(uPitR - 0.15, uPitR + 0.5, fr_));
          earth_ *= mix(1.10, 0.50, smoothstep(0.4, uPitR + 0.9, fr_));
          diffuseColor.rgb *= earth_;
        }`);
    } else if (o.pool) {
      sh.fragmentShader = sh.fragmentShader.replace('#include <map_fragment>', `#include <map_fragment>
        diffuseColor.rgb *= mix(1.10, 0.50, smoothstep(0.4, ${(LAYOUT.pit + 0.9).toFixed(2)}, length(vWPos.xy)));`);
    }
  };
  const key = JSON.stringify([o.haze, o.near, o.pool, o.crowd, !!o.floor, o.round]);
  mat.customProgramCacheKey = () => 'arena' + key;
  return mat;
}

function flat(U, map, color, o = {}) {
  const m = new THREE.MeshBasicMaterial({
    map, color, side: o.side ?? THREE.DoubleSide, alphaTest: o.alphaTest ?? 0,
  });
  return patch(m, U, o);
}

// A vertical card: x across, z up, base at z = 0. Faces along y.
function card(w, h) {
  const g = new THREE.PlaneGeometry(w, h);
  g.rotateX(Math.PI / 2);
  g.translate(0, 0, h / 2);
  return g;
}

function setAt(mesh, i, x, y, z, rotZ, sx = 1, sy = 1, sz = 1) {
  const m = new THREE.Matrix4();
  m.compose(new THREE.Vector3(x, y, z),
    new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), rotZ),
    new THREE.Vector3(sx, sy, sz));
  mesh.setMatrixAt(i, m);
}

function instanced(geo, mat, n) {
  const m = new THREE.InstancedMesh(geo, mat, n);
  m.frustumCulled = false;                       // each one is a ring around the whole arena
  return m;
}

// ---- sky -------------------------------------------------------------------------------------
export function buildSky(U) {
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false,
    uniforms: {
      uNight: {value: new THREE.Color(PAL.night)}, uPlum: {value: new THREE.Color(PAL.plum)},
      uEmber: {value: new THREE.Color(PAL.ember)}, uHaze: U.uHaze, uTime: U.uTime,
    },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = position;
        vec4 p = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.0);
        gl_Position = p.xyww;                    // on the far plane, whatever the camera's range
      }`,
    fragmentShader: `
      varying vec3 vDir;
      uniform vec3 uNight, uPlum, uEmber, uHaze;
      uniform float uTime;
      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      void main() {
        vec3 d = normalize(vDir);
        float el = degrees(asin(clamp(d.z, -1.0, 1.0)));
        float az = atan(d.y, d.x);
        vec3 col = mix(uPlum, uNight, smoothstep(9.0, 46.0, el));
        // the ember band: thin, a little stronger toward the west
        float west = 0.72 + 0.28 * cos(az - 2.4);
        float band = exp(-pow(max(el, 0.0) / 4.0, 1.5)) * west;
        col = mix(col, uEmber, band * 0.46);
        
        // a few stars
        vec2 g = vec2(az * 40.0, el * 1.1);
        vec2 id = floor(g), f = fract(g) - 0.5;
        float h = hash(id);
        if (h > 0.93 && el > 13.0) {
          vec2 o = vec2(hash(id + 3.1), hash(id + 7.7)) - 0.5;
          float s = smoothstep(0.09, 0.0, length(f - o * 0.6));
          float tw = 0.7 + 0.3 * sin(uTime * (1.0 + h * 3.0) + h * 40.0);
          col += vec3(0.96, 0.93, 0.87) * s * tw * (0.25 + 0.5 * hash(id + 1.3)) * smoothstep(13.0, 30.0, el + 8.0);
        }
        // a far line of trees, then the ground haze below the horizon
        float tl = 1.6 + 0.9 * sin(az * 7.0) + 0.6 * sin(az * 23.0 + 1.0) + 0.35 * sin(az * 61.0 + 2.0);
        col = mix(col, mix(uHaze, uNight, 0.45), smoothstep(tl + 0.25, tl - 0.25, el));
        col = mix(col, uHaze, smoothstep(0.3, -1.2, el));
        gl_FragColor = vec4(col, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = -10;
  return mesh;
}

// ---- palms -----------------------------------------------------------------------------------
export function buildPalms(U) {
  const r = rng(101), n = 34;
  const geo = card(1, 1);
  const cell = new Float32Array(n);
  // The same patch as the crowd would pick 4x2 cells; palms have their own two-cell atlas.
  const mat = new THREE.MeshBasicMaterial({map: paint.palms(), alphaTest: 0.5, side: THREE.DoubleSide});
  patch(mat, U, {haze: 0});
  const base = mat.onBeforeCompile;
  mat.onBeforeCompile = sh => {
    base(sh);
    sh.vertexShader = sh.vertexShader
      .replace('varying vec3 vWPos;', 'varying vec3 vWPos; attribute float aCell;')
      .replace('#include <uv_vertex>', `#include <uv_vertex>
        vMapUv = vec2((uv.x + aCell) / ${paint.PALM_CELLS}.0, uv.y);`);
  };
  mat.customProgramCacheKey = () => 'arena-palms';
  const mesh = instanced(geo, mat, n);
  const col = new THREE.Color();
  for (let i = 0; i < n; i++) {
    const a = (i + r.range(-0.35, 0.35)) / n * TAU, d = r.range(...LAYOUT.palms);
    const h = r.range(4.2, 7.5) + (d - 15) * 0.22, w = h * 0.75 * (r() < 0.5 ? -1 : 1);
    setAt(mesh, i, Math.cos(a) * d, Math.sin(a) * d, -0.2, a + Math.PI / 2, w, 1, h);
    cell[i] = i % paint.PALM_CELLS;
    col.set(PAL.haze).lerp(new THREE.Color(PAL.night), r.range(0.35, 0.8)).multiplyScalar(r.range(0.8, 1.0));
    mesh.setColorAt(i, col);
  }
  geo.setAttribute('aCell', new THREE.InstancedBufferAttribute(cell, 1));
  return mesh;
}

// ---- crowd -----------------------------------------------------------------------------------
export function buildCrowd(U) {
  const group = new THREE.Group(), r = rng(202);
  // benches: three steps, one lathe
  const prof = [];
  const rows = LAYOUT.crowd;
  let rIn = rows[0][0] - 0.45;
  prof.push(new THREE.Vector2(rIn, 0));
  rows.forEach(([rad, z], i) => {
    const rOut = i + 1 < rows.length ? (rad + rows[i + 1][0]) / 2 + 0.1 : rad + 0.75;
    prof.push(new THREE.Vector2(rIn, z), new THREE.Vector2(rOut, z));
    rIn = rOut;
  });
  prof.push(new THREE.Vector2(rIn, 0));
  const bench = new THREE.LatheGeometry(prof, 64);
  bench.rotateX(Math.PI / 2);
  group.add(new THREE.Mesh(bench, flat(U, null, new THREE.Color('#2A1F1C'), {haze: 0.8})));

  const [mw, mh] = paint.CROWD_SIZE;
  const spots = [];
  rows.forEach(([rad, z], row) => {
    const n = Math.round(TAU * rad / 0.5);
    for (let i = 0; i < n; i++) {
      if (r() < 0.06) continue;                    // a few empty seats
      spots.push([(i + r.range(-0.3, 0.3) + row * 0.5) / n * TAU, rad + r.range(-0.16, 0.16), z, row]);
    }
  });
  const n = spots.length, geo = card(mw, mh);
  const seed = new Float32Array(n), cell = new Float32Array(n);
  const mat = flat(U, paint.crowdAtlas(), 0xffffff, {alphaTest: 0.5, crowd: true, haze: 0.85});
  const mesh = instanced(geo, mat, n);
  const tones = ['#282B40', '#30344C', '#393B52', '#3A3549', '#2D2F44', '#403A48', '#343850'];
  const col = new THREE.Color();
  spots.forEach(([a, d, z, row], i) => {
    const s = r.range(0.9, 1.08);
    setAt(mesh, i, Math.cos(a) * d, Math.sin(a) * d, z - 0.12, a + Math.PI / 2 + r.range(-0.2, 0.2),
      s * (r() < 0.5 ? -1 : 1), 1, s);
    seed[i] = r();
    cell[i] = Math.floor(r() * 8) % 8;
    // the front row catches a little lamp light
    col.set(r.pick(tones)).multiplyScalar(r.range(0.85, 1.1) * (row === 0 ? 1.18 : row === 1 ? 1.0 : 0.88));
    if (row === 0) col.lerp(new THREE.Color('#6A4A3C'), 0.22);
    mesh.setColorAt(i, col);
  });
  geo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seed, 1));
  geo.setAttribute('aCell', new THREE.InstancedBufferAttribute(cell, 1));
  group.add(mesh);
  return group;
}

// ---- fence -----------------------------------------------------------------------------------
export function buildFence(U) {
  const group = new THREE.Group();
  const n = 72, rad = LAYOUT.fence, h = LAYOUT.fenceH, w = TAU * rad / n * 1.02;
  const panels = instanced(card(w, h), flat(U, paint.weave(), new THREE.Color(0.31, 0.29, 0.32), {haze: 1.25}), n);
  const postGeo = new THREE.CylinderGeometry(0.035, 0.04, h + 0.14, 6);
  postGeo.rotateX(Math.PI / 2);
  postGeo.translate(0, 0, (h + 0.14) / 2);
  const posts = instanced(postGeo, flat(U, null, new THREE.Color('#38261A'), {haze: 1.25, side: THREE.FrontSide, round: true}), n);
  for (let i = 0; i < n; i++) {
    const a = i / n * TAU, b = (i + 0.5) / n * TAU;
    setAt(panels, i, Math.cos(a) * rad, Math.sin(a) * rad, 0, a + Math.PI / 2);
    setAt(posts, i, Math.cos(b) * (rad - 0.02), Math.sin(b) * (rad - 0.02), 0, 0);
  }
  group.add(panels, posts);
  return group;
}

// ---- pillars, beams, roof --------------------------------------------------------------------
// uLen: metres of eave that one repeat of the texture covers. The mapping is the same affine one
// across a whole face, so rafters run straight down the slope and are cut at the hips.
function octRing([ri, zi, ro, zo], uLen) {
  const pos = [], uv = [], idx = [];
  for (let i = 0; i < 8; i++) {
    const a0 = LAYOUT.pillarPhase + i * TAU / 8, a1 = a0 + TAU / 8, k = i * 4;
    pos.push(Math.cos(a0) * ri, Math.sin(a0) * ri, zi, Math.cos(a1) * ri, Math.sin(a1) * ri, zi,
      Math.cos(a0) * ro, Math.sin(a0) * ro, zo, Math.cos(a1) * ro, Math.sin(a1) * ro, zo);
    const hi = ri * Math.sin(Math.PI / 8) / uLen, ho = ro * Math.sin(Math.PI / 8) / uLen;
    uv.push(-hi, 0, hi, 0, -ho, 1, ho, 1);
    idx.push(k, k + 2, k + 3, k, k + 3, k + 1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}

export function buildStructure(U, accents) {
  const group = new THREE.Group();
  const PH = LAYOUT.pillarPhase, R = LAYOUT.pillar, H = LAYOUT.pillarH;

  const timberTex = paint.timber();
  const pg = new THREE.CylinderGeometry(0.19, 0.22, H, 10, 1, true);
  pg.rotateX(Math.PI / 2);
  pg.translate(0, 0, H / 2);
  const pillars = instanced(pg, flat(U, timberTex, new THREE.Color(0.66, 0.64, 0.67), {haze: 0.85, side: THREE.FrontSide, round: true}), 8);
  const bg = new THREE.CylinderGeometry(0.26, 0.3, 0.3, 8);
  bg.rotateX(Math.PI / 2);
  bg.translate(0, 0, 0.15);
  const bases = instanced(bg, flat(U, null, new THREE.Color('#3A2C26'), {haze: 0.85, side: THREE.FrontSide, round: true}), 8);
  const chord = 2 * R * Math.sin(Math.PI / 8), mid = R * Math.cos(Math.PI / 8);
  const beamGeo = new THREE.BoxGeometry(chord, 0.16, 0.24);
  const beams = instanced(beamGeo, flat(U, null, new THREE.Color('#3A2618'), {haze: 0.85, side: THREE.FrontSide}), 8);
  for (let i = 0; i < 8; i++) {
    const a = PH + i * TAU / 8, b = a + TAU / 16;
    setAt(pillars, i, Math.cos(a) * R, Math.sin(a) * R, 0, a);
    setAt(bases, i, Math.cos(a) * R, Math.sin(a) * R, 0, a);
    setAt(beams, i, Math.cos(b) * mid, Math.sin(b) * mid, LAYOUT.string + 0.3, b + Math.PI / 2);
  }
  group.add(pillars, bases, beams);

  // two tiers of roof; the upper one overlaps the lower, so no sky shows between them
  const under = flat(U, paint.roofUnder(), new THREE.Color(1, 1, 1), {haze: 0.42, side: THREE.BackSide});
  const top = flat(U, paint.thatch(), new THREE.Color(0.55, 0.55, 0.6), {haze: 0.7, side: THREE.FrontSide});
  const fr = flat(U, paint.fringe(), new THREE.Color(0.36, 0.36, 0.4), {haze: 0.5, alphaTest: 0.5});
  for (const tier of [LAYOUT.roofHi, LAYOUT.roofLo]) {
    const g = octRing(tier, 2.4);
    group.add(new THREE.Mesh(g, under), new THREE.Mesh(g, top));
    const [, , ro, zo] = tier;
    group.add(new THREE.Mesh(octRing([ro, zo + 0.04, ro, zo - 0.34], 1.3), fr));
  }

  // banners on the pit side of each pillar, in the muted colour of the nearer corner
  const haze = new THREE.Color(PAL.haze);
  const bannerTex = paint.banner();
  const bm = instanced(card(0.4, 1.05), flat(U, bannerTex, 0xffffff, {haze: 0.9, alphaTest: 0.5}), 8);
  const col = new THREE.Color();
  for (let i = 0; i < 8; i++) {
    const a = PH + i * TAU / 8, x = Math.cos(a), rr = R - 0.26;
    setAt(bm, i, x * rr, Math.sin(a) * rr, 2.75, a + Math.PI / 2);
    const acc = accents[x < 0 ? 0 : 1];
    col.setRGB(acc[0], acc[1], acc[2], THREE.SRGBColorSpace).lerp(haze, 0.6).multiplyScalar(0.5);
    bm.setColorAt(i, col);
  }
  group.add(bm);
  return group;
}

// ---- lanterns --------------------------------------------------------------------------------
export function buildLanterns(U) {
  const group = new THREE.Group(), r = rng(303);
  const PH = LAYOUT.pillarPhase, R = LAYOUT.pillar, per = 7;   // the strings sag over the 6 m line
  const n = 8 * per;
  const lg = new THREE.SphereGeometry(1, 12, 8);
  lg.rotateX(Math.PI / 2);
  const mesh = instanced(lg, flat(U, paint.lantern(), 0xffffff, {haze: 0.12, side: THREE.FrontSide}), n);
  const pts = new Float32Array(n * 3), seeds = new Float32Array(n), line = [];
  let k = 0;
  for (let i = 0; i < 8; i++) {
    const a0 = PH + i * TAU / 8, a1 = a0 + TAU / 8;
    const A = [Math.cos(a0) * R, Math.sin(a0) * R], B = [Math.cos(a1) * R, Math.sin(a1) * R];
    const at = t => [A[0] + (B[0] - A[0]) * t, A[1] + (B[1] - A[1]) * t, LAYOUT.string - LAYOUT.sag * 4 * t * (1 - t)];
    for (let s = 0; s < 20; s++) line.push(...at(s / 20), ...at((s + 1) / 20));
    for (let j = 0; j < per; j++) {
      const p = at((j + 1) / (per + 1)), big = r.range(0.9, 1.15);
      const rw = 0.088 * big, rh = 0.115 * big;
      setAt(mesh, k, p[0], p[1], p[2] - rh - 0.03, r() * TAU, rw, rw, rh);
      pts.set([p[0], p[1], p[2] - rh - 0.03], k * 3);
      seeds[k] = r();
      k++;
    }
  }
  group.add(mesh);
  const lgeo = new THREE.BufferGeometry();
  lgeo.setAttribute('position', new THREE.Float32BufferAttribute(line, 3));
  const lines = new THREE.LineSegments(lgeo, patch(new THREE.LineBasicMaterial({color: 0x1a1410}), U, {haze: 0.5}));
  lines.frustumCulled = false;
  group.add(lines);

  // the glow: one soft point per lantern. It lights nothing.
  const ggeo = new THREE.BufferGeometry();
  ggeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  ggeo.setAttribute('aSeed', new THREE.Float32BufferAttribute(seeds, 1));
  const gmat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
    uniforms: {
      uMap: {value: paint.glow()}, uColor: {value: new THREE.Color(PAL.lanternGlow)},
      uTime: U.uTime, uPx: U.uPx, uFocus: U.uFocus,
    },
    vertexShader: `
      attribute float aSeed;
      uniform float uTime, uPx;
      uniform vec3 uFocus;
      varying float vA;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = 0.8 * uPx * projectionMatrix[1][1] / -mv.z;
        float flick = 0.86 + 0.09 * sin(uTime * (2.3 + aSeed * 3.0) + aSeed * 50.0) + 0.05 * sin(uTime * 7.1 + aSeed * 90.0);
        float dc = distance(position, cameraPosition), df = distance(uFocus, cameraPosition);
        vA = flick * smoothstep(df + 0.4, df + 2.4, dc);
      }`,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform vec3 uColor;
      varying float vA;
      void main() {
        float a = texture2D(uMap, gl_PointCoord).a;
        a = a * a * vA;
        gl_FragColor = vec4(uColor * a * 0.5, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const glow = new THREE.Points(ggeo, gmat);
  glow.frustumCulled = false;
  glow.renderOrder = 5;
  group.add(glow);
  return group;
}

// ---- motes -----------------------------------------------------------------------------------
// Dust in the lamp light and a few fireflies. One draw call; the drift runs in the vertex shader.
export function buildMotes(U, count = 150) {
  const r = rng(404);
  const pos = new Float32Array(count * 3), seed = new Float32Array(count), kind = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const fly = i < count * 0.2;
    const d = fly ? r.range(4.8, 9.5) : Math.sqrt(r()) * 6.5, a = r() * TAU;
    pos.set([Math.cos(a) * d, Math.sin(a) * d, fly ? r.range(0.3, 2.2) : r.range(0.15, 3.6)], i * 3);
    seed[i] = r();
    kind[i] = fly ? 1 : 0;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('aSeed', new THREE.Float32BufferAttribute(seed, 1));
  g.setAttribute('aKind', new THREE.Float32BufferAttribute(kind, 1));
  const m = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
    uniforms: {uMap: {value: paint.glow()}, uTime: U.uTime, uPx: U.uPx},
    vertexShader: `
      attribute float aSeed, aKind;
      uniform float uTime, uPx;
      varying vec4 vCol;
      void main() {
        float s = aSeed * 6.2832, t = uTime;
        float amp = mix(0.35, 0.9, aKind), sp = mix(0.22, 0.5, aKind);
        vec3 p = position + amp * vec3(sin(t * sp + s * 3.0) + 0.4 * sin(t * sp * 2.7 + s),
                                       cos(t * sp * 0.8 + s * 5.0) + 0.4 * cos(t * sp * 2.1 + s * 2.0),
                                       0.4 * sin(t * sp * 1.3 + s * 7.0));
        p.z = max(p.z, 0.06);
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        float size = mix(0.035, 0.05, aKind);
        gl_PointSize = max(1.5, size * uPx * projectionMatrix[1][1] / -mv.z);
        float lamp = smoothstep(7.0, 1.0, length(p.xy)) * smoothstep(4.2, 1.0, p.z);
        float blink = smoothstep(0.2, 0.9, sin(t * (0.9 + aSeed) + s * 9.0));
        float nearCam = smoothstep(1.0, 3.5, -mv.z);
        vCol = mix(vec4(1.0, 0.72, 0.42, 0.13 * lamp), vec4(0.92, 1.0, 0.45, 0.5 * blink), aKind);
        vCol.a *= nearCam;
      }`,
    fragmentShader: `
      uniform sampler2D uMap;
      varying vec4 vCol;
      void main() {
        float a = texture2D(uMap, gl_PointCoord).a * vCol.a;
        gl_FragColor = vec4(vCol.rgb * a, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const pts = new THREE.Points(g, m);
  pts.frustumCulled = false;
  pts.renderOrder = 6;
  return pts;
}
