// Joint lab: pose one chicken by hand, joint by joint. Posing only: no gravity, no collisions.
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const $ = id => document.getElementById(id);
const DEG = 180 / Math.PI;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

const GROUPS = [
  ['Spine and head', ['abs', 'lumbar', 'chest', 'neck']],
  ['Right wing', ['r_pec', 'r_shoulder', 'r_shoulder_twist', 'r_elbow', 'r_wrist']],
  ['Left wing', ['l_pec', 'l_shoulder', 'l_shoulder_twist', 'l_elbow', 'l_wrist']],
  ['Right leg', ['r_glute', 'r_hip', 'r_hip_twist', 'r_knee', 'r_ankle']],
  ['Left leg', ['l_glute', 'l_hip', 'l_hip_twist', 'l_knee', 'l_ankle']],
];

// ---- scene -----------------------------------------------------------------------------------
const stage = $('stage');
const renderer = new THREE.WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
stage.prepend(renderer.domElement);
const scene = new THREE.Scene();
const dark = matchMedia('(prefers-color-scheme: dark)').matches;
scene.background = new THREE.Color(dark ? 0x0e0e0d : 0xffffff);
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 100);
camera.position.set(1.9, -2.6, 1.6);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.target.set(0, 0, 0.95);
orbit.update();
scene.add(new THREE.HemisphereLight(0xffffff, dark ? 0x222220 : 0xd8d8d0, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(-2, -3, 6);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
scene.add(sun);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(20, 20),
  new THREE.MeshStandardMaterial({color: dark ? 0x191918 : 0xf4f4f2, roughness: 1}));
floor.receiveShadow = true;
scene.add(floor);
const grid = new THREE.GridHelper(20, 80, dark ? 0x3a3a37 : 0xd8d8d8, dark ? 0x3a3a37 : 0xd8d8d8);
grid.rotation.x = Math.PI / 2;
grid.position.z = 0.001;
scene.add(grid);

function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);

// ---- the chicken -----------------------------------------------------------------------------
let sk = null;
const body = {};          // body name -> {group, joint, parent, meshes: []}
const joints = {};        // joint name -> {body, axis (Vector3), lo, hi, q, row, slider, value}
const markers = [];       // pickable joint markers
let selected = null, sweepOn = false, sweepT = 0, axesOn = false;
const blue = new THREE.Color(css('--blue') || '#1D53E8');
const ink = new THREE.Color(css('--ink') || '#000000');

function geomMesh(g, material) {
  let geo;
  if (g.type === 'sphere') geo = new THREE.SphereGeometry(g.size[0], 24, 16);
  else if (g.type === 'capsule') { geo = new THREE.CapsuleGeometry(g.size[0], 2 * g.size[1], 8, 16); geo.rotateX(Math.PI / 2); }
  else if (g.type === 'ellipsoid') { geo = new THREE.SphereGeometry(1, 24, 16); geo.scale(g.size[0], g.size[1], g.size[2]); }
  else geo = new THREE.BoxGeometry(2 * g.size[0], 2 * g.size[1], 2 * g.size[2]);
  const mesh = new THREE.Mesh(geo, material);
  mesh.position.set(...g.pos);
  mesh.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
  return mesh;
}

function axisLine(len) {
  const geo = new THREE.CylinderGeometry(0.007, 0.007, len, 8);   // along y; rotated onto the axis
  const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({color: blue, depthTest: false, transparent: true}));
  m.renderOrder = 11;
  return m;
}

function build() {
  const root = new THREE.Group();
  scene.add(root);
  for (const b of sk.bodies) {
    const group = new THREE.Group();
    group.position.set(...b.pos);
    (b.parent ? body[b.parent].group : root).add(group);
    body[b.name] = {group, parent: b.parent, joint: b.joint && b.joint.name, meshes: []};
  }
  for (const g of sk.geoms) {
    const col = new THREE.Color(g.rgba[0], g.rgba[1], g.rgba[2]);
    const mat = new THREE.MeshStandardMaterial({color: col, roughness: 0.82, metalness: 0, transparent: true});
    const m = geomMesh(g, mat);
    m.castShadow = true;
    m.userData.part = g.part;
    body[g.part].group.add(m);
    body[g.part].meshes.push(m);
  }
  for (const b of sk.bodies) {
    if (!b.joint) continue;
    const J = b.joint, axis = new THREE.Vector3(...J.axis).normalize();
    const twist = J.name.endsWith('_twist');
    const j = joints[J.name] = {body: b.name, axis, lo: J.range[0], hi: J.range[1], q: 0, twist, info: J};
    // marker: a dot for a hinge; a ring around the limb for a twist, placed on the limb's first shape
    let mk;
    if (twist) {
      mk = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.011, 8, 32),
        new THREE.MeshBasicMaterial({color: ink, depthTest: false, transparent: true}));
      mk.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), axis);
      const first = sk.geoms.find(g => g.part === b.name && g.collides);
      if (first) mk.position.set(...first.pos);
    } else {
      mk = new THREE.Mesh(new THREE.SphereGeometry(0.026, 16, 12),
        new THREE.MeshBasicMaterial({color: ink, depthTest: false, transparent: true}));
    }
    mk.renderOrder = 10;
    mk.userData.joint = J.name;
    body[b.name].group.add(mk);
    markers.push(mk);
    j.marker = mk;
    // axis line, shown for the selected joint (or all, with All axes)
    const line = axisLine(twist ? 0.5 : 0.42);
    line.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis);
    line.position.copy(mk.position);
    line.visible = false;
    body[b.name].group.add(line);
    j.line = line;
  }
  $('s-joints').textContent = Object.keys(joints).length;
  $('s-twist').textContent = Object.values(joints).filter(j => j.twist).length;
  $('s-bodies').textContent = sk.bodies.length;
}

// ---- panel -----------------------------------------------------------------------------------
const nice = s => s.replaceAll('_', ' ');

function buildPanel() {
  const box = $('groups');
  for (const [title, names] of GROUPS) {
    const sec = document.createElement('section');
    sec.innerHTML = `<h2>${title}</h2>`;
    for (const n of names) {
      const j = joints[n];
      if (!j) continue;
      const row = document.createElement('div');
      row.className = 'j';
      row.tabIndex = 0;
      const short = nice(n.replace(/^[rl]_/, ''));
      row.innerHTML = `<span class="n">${short}</span>
        <input type="range" min="${(j.lo * DEG).toFixed(0)}" max="${(j.hi * DEG).toFixed(0)}" step="1" value="0" aria-label="${nice(n)} angle">
        <span class="v">0°</span>
        <span></span><span class="ends"><span>${j.info.labels[1]}</span><span>${j.info.labels[0]}</span></span>`;
      j.row = row;
      j.slider = row.querySelector('input');
      j.value = row.querySelector('.v');
      j.slider.oninput = () => { setQ(n, j.slider.value / DEG); select(n); };
      row.onclick = e => { if (e.target !== j.slider) select(n); };
      row.onkeydown = e => { if (e.key === 'Enter') select(n); };
      sec.appendChild(row);
    }
    box.appendChild(sec);
  }
}

function setQ(n, q) {
  const j = joints[n];
  j.q = Math.min(j.hi, Math.max(j.lo, q));
  body[j.body].group.quaternion.setFromAxisAngle(j.axis, j.q);
  j.slider.value = (j.q * DEG).toFixed(0);
  j.value.textContent = `${(j.q * DEG).toFixed(0)}°`;
  if (n === selected) showCard();
}

// ---- selection -------------------------------------------------------------------------------
function subtree(name) {
  const out = [name];
  for (const b of sk.bodies) if (b.parent && out.includes(b.parent)) out.push(b.name);
  return out;
}

function axisWords(j) {
  if (j.twist) return 'along the limb';
  const a = j.axis, k = [Math.abs(a.x), Math.abs(a.y), Math.abs(a.z)];
  const i = k.indexOf(Math.max(...k));
  return ['front to back', 'side to side', 'up and down'][i];
}

function showCard() {
  const card = $('card');
  if (!selected) { card.innerHTML = '<div class="t">None selected</div>'; return; }
  const j = joints[selected], I = j.info;
  const moves = subtree(j.body).filter(n => body[n].meshes.length).map(nice).join(', ');
  card.innerHTML = `<div class="t">${nice(selected)}</div><dl>
    <dt>Kind</dt><dd>${j.twist ? 'twist' : 'hinge'}</dd>
    <dt>Axis</dt><dd>${axisWords(j)}</dd>
    <dt>Range</dt><dd>${(j.lo * DEG).toFixed(0)}° to ${(j.hi * DEG).toFixed(0)}°</dd>
    <dt>Angle</dt><dd>${(j.q * DEG).toFixed(0)}°</dd>
    <dt>State 1</dt><dd>${I.labels[0]}</dd>
    <dt>State 2</dt><dd>${I.labels[1]}</dd>
    <dt>Strength</dt><dd>${I.strength} N m</dd>
    <dt>Top speed</dt><dd>${I.speed} rad/s</dd>
    <dt>Moves</dt><dd>${moves}</dd></dl>`;
}

function select(n) {
  selected = n;
  $('s-sel').textContent = n ? nice(n) : 'none';
  const moving = n ? new Set(subtree(joints[n].body)) : null;
  for (const [name, b] of Object.entries(body))
    for (const m of b.meshes) m.material.opacity = !moving || moving.has(name) ? 1 : 0.28;
  for (const [jn, j] of Object.entries(joints)) {
    j.row.classList.toggle('sel', jn === n);
    j.marker.material.color.copy(jn === n ? blue : ink);
    j.line.visible = axesOn || jn === n;
  }
  showCard();
}

// ---- picking: hover a marker for its name; click a marker or a body part to select --------------
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
let downAt = null;
function pick(e, objs) {
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  return ray.intersectObjects(objs.filter(o => o.visible), false)[0];
}
renderer.domElement.addEventListener('pointermove', e => {
  const hit = pick(e, markers), tip = $('tip');
  if (hit) {
    tip.textContent = nice(hit.object.userData.joint);
    tip.style.display = 'block'; tip.style.left = e.clientX + 12 + 'px'; tip.style.top = e.clientY + 10 + 'px';
  } else tip.style.display = 'none';
});
renderer.domElement.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', e => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;   // a drag turns the camera
  const mk = pick(e, markers);
  if (mk) { select(mk.object.userData.joint); joints[selected].row.scrollIntoView({block: 'nearest'}); return; }
  const allMeshes = Object.values(body).flatMap(b => b.meshes);
  const hit = pick(e, allMeshes);
  if (!hit) { select(null); return; }
  // a part's own joint first; a second click moves to the hinge above it when that sits on a carrier body
  let part = hit.object.userData.part;
  let jn = body[part].joint;
  const up = body[part].parent && body[body[part].parent];
  if (jn && jn === selected && up && up.joint && !up.meshes.length) jn = up.joint;
  if (jn) { select(jn); joints[jn].row.scrollIntoView({block: 'nearest'}); }
});

// ---- buttons ---------------------------------------------------------------------------------
$('b-rest').onclick = () => { for (const n in joints) setQ(n, 0); };
$('b-random').onclick = () => { for (const [n, j] of Object.entries(joints)) setQ(n, j.lo + Math.random() * (j.hi - j.lo)); };
$('b-mirror').onclick = () => { for (const n in joints) if (n.startsWith('r_')) setQ('l_' + n.slice(2), joints[n].q); };
$('b-sweep').onclick = () => {
  sweepOn = !sweepOn; sweepT = 0;
  $('b-sweep').setAttribute('aria-pressed', String(sweepOn));
};
$('b-axes').onclick = () => {
  axesOn = !axesOn;
  $('b-axes').setAttribute('aria-pressed', String(axesOn));
  select(selected);
};

// ---- loop ------------------------------------------------------------------------------------
let last = performance.now();
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (sweepOn && selected) {
    sweepT += dt;
    const j = joints[selected];
    const s = 0.5 - 0.5 * Math.cos(sweepT * 2 * Math.PI / 3);     // 3 s from one end to the other and back
    setQ(selected, j.lo + s * (j.hi - j.lo));
  }
  orbit.update();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

(async () => {
  sk = await (await fetch('/api/skeleton')).json();
  build();
  buildPanel();
  resize();
  select('r_hip_twist');
  requestAnimationFrame(frame);
})();
