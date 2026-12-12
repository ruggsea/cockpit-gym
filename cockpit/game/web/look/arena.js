// Cockpit arena.
//
//   const arena = buildArena(scene, renderer, {arena: 'wantilan', rules, accents});
//   arena.update(dt, time, focus);   // every frame; focus is the midpoint of the fighters
//   arena.react(strength);           // 0..1, the crowd jumps
//   arena.dispose();
//
// World units are metres and Z is up. The module owns the background, the fog, every light, the
// floor, the chalk marks and the props, and it sets the renderer state that the look needs.
import * as THREE from 'three';
import * as paint from './arena-paint.js';
import {PAL} from './arena-paint.js';
import {LAYOUT, patch, buildSky, buildPalms, buildCrowd, buildFence, buildStructure, buildLanterns,
  buildMotes} from './arena-props.js';

export const ARENAS = {
  wantilan: {name: 'Wantilan at dusk'},
  studio: {name: 'Studio'},
};

const DEFAULT_ACCENTS = [[0.886, 0.239, 0.180], [0.184, 0.420, 0.918]];
const KEY_DIR = new THREE.Vector3(-0.36, -0.50, 1).normalize();     // from the fighters to the lamp
const MOON_DIR = new THREE.Vector3(0.55, 0.70, 0.42).normalize();
const SHADOW_HALF = 4.5, SHADOW_DIST = 14, JUMP_TIME = 0.3;
const UP = new THREE.Vector3(0, 0, 1);

function chalkRing(radius, width) {
  const n = 160, pos = [], uv = [], idx = [];
  const reps = Math.max(2, Math.round(Math.PI * 2 * radius / 1.6));
  for (let i = 0; i <= n; i++) {
    const a = i / n * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
    pos.push(c * (radius - width / 2), s * (radius - width / 2), 0, c * (radius + width / 2), s * (radius + width / 2), 0);
    uv.push(i / n * reps, 0, i / n * reps, 1);
    if (i < n) idx.push(i * 2, i * 2 + 1, i * 2 + 3, i * 2, i * 2 + 3, i * 2 + 2);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

export function buildArena(scene, renderer, opts = {}) {
  const id = ARENAS[opts.arena] ? opts.arena : 'wantilan';
  const studio = id === 'studio';
  const rules = opts.rules || {};
  const accents = opts.accents || DEFAULT_ACCENTS;

  // ---- renderer and scene state; dispose() puts it back -------------------------------------
  const saved = {
    background: scene.background, fog: scene.fog,
    toneMapping: renderer.toneMapping, exposure: renderer.toneMappingExposure,
    colorSpace: renderer.outputColorSpace,
    shadowEnabled: renderer.shadowMap.enabled, shadowType: renderer.shadowMap.type,
  };
  renderer.toneMapping = THREE.NoToneMapping;           // painted colours reach the screen as drawn
  renderer.toneMappingExposure = 1.0;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.needsUpdate = true;

  const hazeHex = studio ? '#595550' : PAL.haze;
  const U = {
    uHaze: {value: new THREE.Color(hazeHex)},
    uHazeR: {value: studio ? 14 : 9},                   // half the contrast is gone at this radius
    uFocus: {value: new THREE.Vector3(0, 0, 1)},
    uTime: {value: 0},
    uJump: {value: 0},
    uPx: {value: 450},
  };
  scene.background = new THREE.Color(studio ? hazeHex : PAL.night);
  // The arena's own materials haze by distance from the centre. This fog is for everything else
  // (fighters, effects): clear inside the camera's working range, then into the haze.
  scene.fog = new THREE.Fog(new THREE.Color(hazeHex), studio ? 30 : 13, studio ? 160 : 70);

  const root = new THREE.Group();
  root.name = 'arena:' + id;
  scene.add(root);

  // ---- lights -------------------------------------------------------------------------------
  const key = new THREE.DirectionalLight(PAL.key, 2.45);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = 0.025;
  key.shadow.radius = 2.5;
  Object.assign(key.shadow.camera, {left: -SHADOW_HALF, right: SHADOW_HALF, top: SHADOW_HALF, bottom: -SHADOW_HALF,
    near: 1, far: SHADOW_DIST * 2});
  const moon = new THREE.DirectionalLight(PAL.moon, studio ? 1.1 : 1.5);
  const hemi = studio
    ? new THREE.HemisphereLight(0xB8B4C4, 0x6E6258, 1.25)
    : new THREE.HemisphereLight(0x8C88BE, 0x7A5236, 1.05);
  hemi.position.set(0, 0, 1);
  root.add(key, key.target, moon, moon.target, hemi);

  const lightRight = new THREE.Vector3().crossVectors(UP, KEY_DIR).normalize();
  const lightUp = new THREE.Vector3().crossVectors(KEY_DIR, lightRight).normalize();
  const snapped = new THREE.Vector3();
  let shadowHalf = SHADOW_HALF;
  function aimLights(focus, half) {
    if (half !== shadowHalf) {
      shadowHalf = half;
      Object.assign(key.shadow.camera, {left: -half, right: half, top: half, bottom: -half});
      key.shadow.camera.updateProjectionMatrix();
    }
    // move in whole shadow texels, so the shadow edges do not crawl as the fighters move
    const texel = 2 * half / key.shadow.mapSize.x;
    const a = Math.round((focus.x * lightRight.x + focus.y * lightRight.y) / texel) * texel;
    const b = Math.round((focus.x * lightUp.x + focus.y * lightUp.y) / texel) * texel;
    const c = focus.x * KEY_DIR.x + focus.y * KEY_DIR.y;
    snapped.set(0, 0, 0).addScaledVector(lightRight, a).addScaledVector(lightUp, b).addScaledVector(KEY_DIR, c);
    snapped.addScaledVector(KEY_DIR, -snapped.z / KEY_DIR.z);       // back onto the floor
    key.target.position.copy(snapped);
    key.position.copy(snapped).addScaledVector(KEY_DIR, SHADOW_DIST);
    moon.target.position.copy(snapped);
    moon.position.copy(snapped).addScaledVector(MOON_DIR, 10);
  }
  aimLights(new THREE.Vector3(), SHADOW_HALF);

  // ---- floor --------------------------------------------------------------------------------
  // Big enough that a chicken thrown 15 m, with the camera 9 m behind it, still sees ground.
  const floorGeo = new THREE.CircleGeometry(studio ? 400 : 160, 72);
  let floorMat;
  if (studio) {
    floorMat = patch(new THREE.MeshLambertMaterial({color: 0x8A837B}), U, {near: false, pool: false});
  } else {
    const PIT_TEX = 14;
    floorMat = patch(new THREE.MeshLambertMaterial({map: paint.earthTile(), color: 0xffffff}), U, {
      near: false,
      floor: {uPit: {value: paint.pitOverlay(PIT_TEX, LAYOUT.pit)}, uPitSize: {value: PIT_TEX}, uPitR: {value: LAYOUT.pit}},
    });
  }
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.receiveShadow = true;
  root.add(floor);

  // ---- chalk --------------------------------------------------------------------------------
  const chalkMat = patch(new THREE.MeshLambertMaterial({
    map: paint.chalkStrip(), color: PAL.chalk, transparent: true, opacity: studio ? 0.85 : 0.92, depthWrite: false,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
  }), U, {near: false, pool: !studio});
  const half = (rules.engage_distance > 0 ? rules.engage_distance : 0.95) / 2;
  for (const sx of [-1, 1]) {
    const g = new THREE.PlaneGeometry(0.7, 0.075);
    g.rotateZ(Math.PI / 2);                              // the line lies across the x axis
    const m = new THREE.Mesh(g, chalkMat);
    m.position.set(sx * half, 0, 0.003);
    m.receiveShadow = true;
    m.renderOrder = 1;
    root.add(m);
  }
  if (rules.ring_radius > 0) {
    const ring = new THREE.Mesh(chalkRing(rules.ring_radius, 0.075), chalkMat);
    ring.position.z = 0.003;
    ring.receiveShadow = true;
    ring.renderOrder = 1;
    root.add(ring);
  }

  // ---- props --------------------------------------------------------------------------------
  if (!studio) {
    root.add(buildSky(U), buildPalms(U), buildCrowd(U), buildFence(U), buildStructure(U, accents),
      buildLanterns(U), buildMotes(U));
  }

  // ---- per frame ----------------------------------------------------------------------------
  const size = new THREE.Vector2();
  const origin = new THREE.Vector3();
  let jumpT = JUMP_TIME, jumpS = 0, disposed = false;

  return {
    id,
    root,
    // focus: the midpoint of the fighters. spread (optional, metres): how far the fighters are
    // from that midpoint; the shadow box grows to hold them when one has been thrown far.
    update(dt, time, focus, spread) {
      if (disposed) return;
      U.uTime.value = time;
      const f = focus || origin;
      U.uFocus.value.set(f.x, f.y, 1);
      aimLights(f, Math.max(SHADOW_HALF, Math.min(40, (spread || 0) + 2.5)));
      if (jumpT < JUMP_TIME) {
        jumpT += dt;
        U.uJump.value = jumpT < JUMP_TIME ? jumpS * Math.sin(Math.PI * jumpT / JUMP_TIME) : 0;
      }
      renderer.getDrawingBufferSize(size);
      U.uPx.value = size.y * 0.5;
    },
    react(strength = 1) {
      jumpS = Math.max(0, Math.min(1, strength)) * 1.2;   // 1.2 x 0.042 m: 5 cm at full strength
      jumpT = 0;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      const seen = new Set();
      const free = x => { if (x && !seen.has(x)) { seen.add(x); x.dispose(); } };
      root.traverse(o => {
        if (o.geometry) free(o.geometry);
        for (const m of [].concat(o.material || [])) {
          for (const v of Object.values(m)) if (v && v.isTexture) free(v);
          for (const u of Object.values(m.uniforms || {})) if (u.value && u.value.isTexture) free(u.value);
          if (m.userData.arenaTextures) m.userData.arenaTextures.forEach(free);
          free(m);
        }
        if (o.isInstancedMesh) o.dispose();
        if (o.shadow && o.shadow.map) o.shadow.dispose();
      });
      scene.remove(root);
      scene.background = saved.background;
      scene.fog = saved.fog;
      renderer.toneMapping = saved.toneMapping;
      renderer.toneMappingExposure = saved.exposure;
      renderer.outputColorSpace = saved.colorSpace;
      renderer.shadowMap.enabled = saved.shadowEnabled;
      renderer.shadowMap.type = saved.shadowType;
      renderer.shadowMap.needsUpdate = true;
    },
  };
}
