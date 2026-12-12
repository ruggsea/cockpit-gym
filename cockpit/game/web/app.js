// Cockpit browser client: draws the bout, edits joint states, plays turns back.
// The drawing comes from look/: the chickens, the arena, the fight camera, the hit effects.
import * as THREE from 'three';
import * as hud from './hud.js';
import * as chickenLook from './look/chicken.js';
import {buildArena} from './look/arena.js';
import {FightCamera} from './look/camera.js';
import {Fx} from './look/fx.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const $ = id => document.getElementById(id);
const STATE_NAME = {1: '1', 2: '2', 3: 'H', 4: 'R'};
const HOLD = 3, RELAX = 4;

async function api(path, body) {
  const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'},
                               body: JSON.stringify(body || {})});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// ---- bout state ------------------------------------------------------------------------------
let info = null, state = null, frames = [], cur = 0, playing = false, acc = 0;
let me = 0;                  // the corner whose controls are being edited
let edit = [null, null];     // controls being edited, per corner
let seat = null, token = null, preset = 'classic';
let ghostOn = true, ghostPoses = null, ghostTimer = null, pollTimer = null;
let effectsFrom = 0;         // frames before this index have had their effects shown
let arrived = false;         // true while the loop shows the frame on which playback reached the end
// How the bout on screen is drawn. A server that knows the looks returns them in `info`; for an
// older one these keep what the dialog last asked for.
let looks = null;            // [{breed, costume}, {breed, costume}]
let arenaId = 'wantilan', styleId = 'toon';

// ---- scene -----------------------------------------------------------------------------------
const stage = $('stage');
const renderer = new THREE.WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
stage.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 100);
camera.position.set(0, -4.6, 1.05);
const cam = new FightCamera(camera, renderer.domElement);     // the fight camera, and the free orbit
const fx = new Fx(scene, camera);                             // feathers, stars, dust, numbers, hit-stop, sound
fx.camera = cam;                                              // fx.event() calls cam.hit / cam.focus / cam.finish
fx.onImpact = s => { if (arena) arena.react(s); };

// The arena owns the background, the fog, every light, the floor and the chalk. It is built again
// only when a bout asks for another arena, other marks, or other corner colours.
let arena = null, arenaKey = null;
function setArena() {
  const r = info.rules, accents = info.accent.map(a => a.slice(0, 3));
  const key = JSON.stringify([info.arena || arenaId, r.ring_radius, r.engage_distance, accents]);
  if (key === arenaKey) return;
  if (arena) arena.dispose();
  arena = buildArena(scene, renderer, {arena: info.arena || arenaId, rules: r, accents});
  arenaKey = key;
}

// The interface covers the edges of the picture: the health bars at the top, the transport bar at the
// bottom, the drawer on the right when it is open. The camera frames the fight in the part that is
// left. Its lens and its aspect are those of the free part, and the view is widened to fill the window.
let inset = 0, insetGoal = 0;      // pixels that the drawer covers now, and when it has finished moving
function resize() {
  const w = stage.clientWidth, h = stage.clientHeight, box = stage.getBoundingClientRect();
  renderer.setSize(w, h, false);
  let top = Math.max(0, $('clock').getBoundingClientRect().bottom + 12 - box.top);       // the clock plate is the lowest fixed piece of the top
  let bottom = Math.max(0, box.bottom - $('transport').getBoundingClientRect().top);
  const fw = Math.max(0.45 * w, w - inset), fh = Math.max(0.6 * h, h - top - bottom);
  if (top + bottom > h - fh) { const k = (h - fh) / (top + bottom); top *= k; bottom *= k; }
  camera.aspect = fw / fh;
  camera.setViewOffset(fw, fh, 0, -top, w, h);
}
addEventListener('resize', resize);
document.addEventListener('cockpit:drawer', ev => { insetGoal = ev.detail.open ? ev.detail.width : 0; });

// ---- fighters --------------------------------------------------------------------------------
// parts[f][name]: a group that follows the physics; the chicken's drawing of that part is its child.
// ghost[f][name]: the same for the preview of the turn, drawn as translucent collision shapes.
let parts = [{}, {}], ghost = [{}, {}], fighterRoot = null, ghostRoot = null;
let chickens = [], ghostOwned = [];
let headK = 0;                               // index of the `head` part in a frame's poses
const skullLocal = new THREE.Vector3(0.04, 0, 0.18), partCentre = {};   // in a part's own frame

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

function boutLooks() { return info.looks || looks || hud.DEFAULT_LOOKS; }

function buildFighters() {
  for (const c of chickens) c.dispose();
  for (const x of ghostOwned) x.dispose();
  if (fighterRoot) scene.remove(fighterRoot, ghostRoot);
  fighterRoot = new THREE.Group();
  ghostRoot = new THREE.Group();
  scene.add(fighterRoot, ghostRoot);
  parts = [{}, {}]; ghost = [{}, {}]; chickens = []; ghostOwned = [];
  headK = Math.max(0, info.parts.indexOf('head'));
  const L = boutLooks(), style = info.style || styleId, feathers = chickenLook.FEATHERS || {};
  for (const f of [0, 1]) {
    const accent = info.accent[f].slice(0, 3);
    const ch = buildChicken(f, {breed: L[f] && L[f].breed, costume: L[f] && L[f].costume, accent}, style);
    chickens.push(ch);
    for (const name of info.parts) {
      const grp = parts[f][name] = new THREE.Group();
      if (ch.parts[name]) grp.add(ch.parts[name]);
      fighterRoot.add(grp);
      const gg = ghost[f][name] = new THREE.Group();
      gg.visible = false;
      ghostRoot.add(gg);
    }
  }
  // The ghost: the collision shapes in the corner's colour, lightened so that it reads over the bird.
  const ghostMat = [0, 1].map(f => {
    const a = info.accent[f];
    const col = new THREE.Color().setRGB(a[0], a[1], a[2], THREE.SRGBColorSpace).lerp(new THREE.Color(0xffffff), 0.12);
    const fill = new THREE.MeshBasicMaterial({color: col, transparent: true, opacity: 0.26, depthWrite: false, fog: false});
    const edge = new THREE.MeshBasicMaterial({color: col, transparent: true, opacity: 0.6, depthWrite: false, fog: false, side: THREE.BackSide});
    ghostOwned.push(fill, edge);
    return {fill, edge};
  });
  for (const k in partCentre) delete partCentre[k];
  for (const g of info.geoms) {
    if (!g.collides) continue;
    if (g.fighter === 0 && !partCentre[g.part]) partCentre[g.part] = new THREE.Vector3(...g.pos);
    if (g.fighter === 0 && g.part === 'head' && g.type === 'sphere') skullLocal.set(...g.pos);
    const gm = geomMesh(g, ghostMat[g.fighter].fill);
    gm.renderOrder = 6;
    // a slightly larger shell, seen from inside: a brighter rim around each shape
    const rim = new THREE.Mesh(gm.geometry, ghostMat[g.fighter].edge);
    rim.scale.setScalar(1 + 0.012 / Math.max(0.03, Math.min(...g.size.filter(x => x > 0))));
    rim.renderOrder = 5;
    gm.add(rim);
    ghostOwned.push(gm.geometry);
    ghost[g.fighter][g.part].add(gm);
  }
  const fc = f => feathers[L[f] && L[f].breed] || feathers.shamo || undefined;
  fx.setFighters([0, 1].map(f => ({accent: info.accent[f].slice(0, 3), feather: fc(f)})));
  buildMarkers();
}
function buildChicken(f, look, style) {
  try { return chickenLook.buildChicken(info, f, look, style); }
  catch (e) {       // a body from a mod that the drawing cannot dress: show its collision shapes
    console.warn('chicken drawing failed, showing the physics shapes:', e);
    return chickenLook.buildChicken(info, f, look, 'physics');
  }
}

function setPose(store, f, poses) {
  info.parts.forEach((name, k) => {
    const p = poses[k], g = store[f][name];
    g.position.set(p[0], p[1], p[2]);
    g.quaternion.set(p[4], p[5], p[6], p[3]);
  });
}

// What the frames say about a moment of the bout: which joints are torn, who is knocked out.
// Read from the events, so scrubbing back puts a limb back on and opens the eyes again.
let storyOf = null, storyLen = -1, torn = [], koFrom = [Infinity, Infinity];
function readStory() {
  if (storyOf === frames && storyLen === frames.length) return;
  storyOf = frames; storyLen = frames.length;
  torn = []; koFrom = [Infinity, Infinity];
  frames.forEach((fr, i) => {
    for (const e of fr.events || []) {
      if (e.type === 'dismember' && e.joint) torn.push({i, f: e.victim | 0, joint: e.joint});
      else if (e.type === 'ko') for (const f of e.fighters || []) koFrom[f] = Math.min(koFrom[f], i);
    }
  });
}
function brokenAt(i) {
  readStory();
  const out = [[], []];
  for (const t of torn) if (t.i <= i && !out[t.f].includes(t.joint)) out[t.f].push(t.joint);
  return out;
}

let markersOn = false, brokenNow = [[], []];
function showFrame(i) {
  const fr = frames[i];
  if (!fr) return;
  setPose(parts, 0, fr.poses[0]);
  setPose(parts, 1, fr.poses[1]);
  brokenNow = brokenAt(i);
  hud.frame(fr);
  $('timeline').value = i;
  hud.timeline(fr.frame, frames[frames.length - 1].frame);
  $('s-left').textContent = info.rules.matchframes - fr.frame;
  const atEnd = i === frames.length - 1;
  showResult();
  markersOn = atEnd && !state.result.over && info.mode !== 'watch';
  for (const f of [0, 1]) for (const n of info.parts) ghost[f][n].visible = false;
  if (atEnd && ghostOn && ghostPoses && ghostPoses.length && !state.result.over) {
    setPose(ghost, me, ghostPoses[ghostPoses.length - 1]);
    for (const n of info.parts) ghost[me][n].visible = true;
  }
  positionMarkers();
}

// ---- joint markers ---------------------------------------------------------------------------
// Flat discs that face the camera, drawn over everything, in the colours of the joint table:
// gold drive 1, moon-blue drive 2, bone hold, a dashed ring for relax. Each has an Ink edge.
const markerRoot = new THREE.Group();
markerRoot.visible = false;
scene.add(markerRoot);
let markers = [];   // {control, sprite, hit, isGrip, offset}
const INK = '#15110E', FRACT = '#FF8A7A';        // FRACT: the colour of a fractured row in the table
function markerTexture(draw) {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  g.translate(64, 64);
  g.lineCap = 'butt';
  draw(g);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
const disc = fill => g => {
  g.beginPath(); g.arc(0, 0, 42, 0, 7); g.fillStyle = fill; g.fill();
  g.lineWidth = 18; g.strokeStyle = INK; g.stroke();
  g.beginPath(); g.arc(-12, -14, 12, 0, 7); g.fillStyle = 'rgba(255,255,255,.35)'; g.fill();     // a small highlight
};
const ringOf = (r, w, colour, dash) => g => {
  g.beginPath(); g.arc(0, 0, r, 0, 7); g.lineWidth = w + 14; g.strokeStyle = INK; g.setLineDash([]); g.stroke();
  if (dash) { g.fillStyle = 'rgba(21,17,14,.45)'; g.fill(); }
  g.beginPath(); g.arc(0, 0, r, 0, 7); g.lineWidth = w; g.strokeStyle = colour; g.setLineDash(dash || []); g.stroke();
};
const MARKER_LOOK = {
  1: disc(hud.STATE_COLORS[1]), 2: disc(hud.STATE_COLORS[2]), 3: disc(hud.STATE_COLORS[3]),
  4: ringOf(40, 12, hud.STATE_COLORS[4], [21, 10.4]),
  fract: g => {
    disc(FRACT)(g);
    g.lineWidth = 13; g.strokeStyle = INK; g.lineCap = 'round';
    g.beginPath(); g.moveTo(-18, -18); g.lineTo(18, 18); g.moveTo(18, -18); g.lineTo(-18, 18); g.stroke();
  },
  gripOpen: ringOf(50, 9, hud.STATE_COLORS[4], [19, 12.4]),
  gripClosed: ringOf(50, 13, hud.STATE_COLORS[1]),
};
const markerMat = {};
for (const k in MARKER_LOOK) {
  markerMat[k] = new THREE.SpriteMaterial({map: markerTexture(MARKER_LOOK[k]), transparent: true, depthTest: false,
                                           depthWrite: false, fog: false});
}
const hitGeo = new THREE.SphereGeometry(0.5, 8, 6), hitMat = new THREE.MeshBasicMaterial({visible: false});

function buildMarkers() {
  markerRoot.clear();
  markers = [];
  for (const c of info.controls) {
    const isGrip = c.endsWith('_grip');
    const sprite = new THREE.Sprite(markerMat[isGrip ? 'gripOpen' : 3]);
    sprite.renderOrder = isGrip ? 30 : 31;
    const hit = new THREE.Mesh(hitGeo, hitMat);
    hit.userData.control = c;
    markerRoot.add(sprite, hit);
    // Where the marker sits in its part's frame. A grip sits on the wing tip. A twist joint shares
    // its anchor with the swing joint above it, so its marker sits a little way down the limb.
    const part = isGrip ? info.grips[c] : info.joints[c].part, centre = partCentre[part];
    const offset = new THREE.Vector3();
    if (centre && isGrip) offset.copy(centre);
    else if (centre && c.endsWith('_twist')) offset.copy(centre).setLength(0.11);
    markers.push({control: c, sprite, hit, isGrip, part, offset});
  }
}

const tmp = new THREE.Vector3();
function positionMarkers() {
  if (!info || !edit[me]) return;
  const broken = new Set(state.broken[me]), fract = new Set(state.fractured[me]);
  for (const mk of markers) {
    const s = edit[me][info.controls.indexOf(mk.control)];
    const grp = parts[me][mk.part];
    if (!grp) continue;
    tmp.copy(mk.offset).applyQuaternion(grp.quaternion).add(grp.position);
    mk.sprite.position.copy(tmp); mk.hit.position.copy(tmp);
    const gone = !mk.isGrip && broken.has(mk.control);
    const handGone = mk.isGrip && [...broken].some(j => info.joints[j].part === mk.part || isAncestorLost(j, mk.part));
    mk.sprite.visible = mk.hit.visible = !gone && !handGone;
    mk.sprite.material = markerMat[mk.isGrip ? (s >= 3 ? 'gripClosed' : 'gripOpen') : fract.has(mk.control) ? 'fract' : s];
    // about 26 pixels across at any camera distance, within limits; a grip ring is wider, around the wing tip
    const d = Math.min(0.14, Math.max(0.055, 0.0165 * camera.position.distanceTo(tmp))) * (mk.isGrip ? 1.9 : 1) * (hovered === mk.control ? 1.3 : 1);
    mk.sprite.scale.set(d * 1.28, d * 1.28, 1);       // the disc is 100 of the texture's 128 pixels
    mk.hit.scale.setScalar(d * 1.15);
  }
}
function isAncestorLost(joint, part) {
  // the hand is gone if its wrist, elbow, shoulder or pec has been torn off
  const side = part[0];
  return [`${side}_wrist`, `${side}_elbow`, `${side}_shoulder`, `${side}_pec`].includes(joint);
}

// ---- editing ---------------------------------------------------------------------------------
let autoOn = false, busy = false;
function canEdit() {
  if (!state || state.result.over || cur !== frames.length - 1) return false;
  if (info.mode === 'watch') return false;
  if (info.mode === 'online') return seat !== null && seat === me && !state.pending[me];
  return true;
}

function setControl(c, value) {
  if (!canEdit()) return;
  const i = info.controls.indexOf(c);
  if (!c.endsWith('_grip') && state.fractured[me].includes(c)) return toast(`${c} is fractured`);
  edit[me][i] = value;
  changed();
}
function cycleDrive(c) {
  const s = edit[me][info.controls.indexOf(c)];
  if (c.endsWith('_grip')) return setControl(c, s >= 3 ? 1 : 3);
  setControl(c, s === 1 ? 2 : 1);
}
function cycleHold(c) {
  const s = edit[me][info.controls.indexOf(c)];
  if (c.endsWith('_grip')) return setControl(c, s >= 3 ? 1 : 3);
  setControl(c, s === HOLD ? RELAX : HOLD);
}
function changed() {
  renderJointTable();
  positionMarkers();
  clearTimeout(ghostTimer);
  if (ghostOn) ghostTimer = setTimeout(fetchGhost, 120);
}
async function fetchGhost() {
  if (!canEdit()) { ghostPoses = null; return; }
  try {
    const r = await api('/api/ghost', {game: info.id, player: me, states: edit[me], token});
    ghostPoses = r.ghost;
    showFrame(cur);
  } catch (e) { toast(e.message); }
}

function renderJointTable() {
  if (!info) return;
  hud.buildJoints(info, {set: setControl, group: setGroup});
  const editing = info.mode !== 'watch' && edit[me];
  hud.updateJoints(editing ? edit[me] : null, new Set(state.broken[me]), new Set(state.fractured[me]), canEdit());
}
function setGroup(list, value) {
  // one state for a whole body region; fractured joints keep their state
  if (!canEdit()) return;
  for (const c of list) if (!state.fractured[me].includes(c)) edit[me][info.controls.indexOf(c)] = value;
  changed();
}

// ---- picking ---------------------------------------------------------------------------------
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
let hovered = null, downAt = null;
function pick(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const hits = ray.intersectObjects(markers.filter(m => m.hit.visible && markerRoot.visible).map(m => m.hit));
  return hits.length ? hits[0].object.userData.control : null;
}
renderer.domElement.addEventListener('pointermove', ev => {
  hovered = pick(ev);
  renderer.domElement.style.cursor = hovered ? 'pointer' : '';
  if (hovered && edit[me]) {
    const s = edit[me][info.controls.indexOf(hovered)];
    const txt = hovered.endsWith('_grip') ? `${hovered}\n${s >= 3 ? 'grip closed' : 'grip open'}`
      : `${hovered}\n1 ${info.joints[hovered].labels[0]}   2 ${info.joints[hovered].labels[1]}\nnow ${STATE_NAME[s]}`;
    showTip(ev, txt);
  } else hideTip();
});
renderer.domElement.addEventListener('pointerdown', ev => { downAt = [ev.clientX, ev.clientY]; });
renderer.domElement.addEventListener('pointerup', ev => {
  if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 4) return;
  const c = pick(ev);
  if (!c) return;
  if (ev.button === 2) cycleHold(c); else cycleDrive(c);
});
renderer.domElement.addEventListener('contextmenu', ev => ev.preventDefault());

addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT' || $('setup').open) return;
  const k = ev.key.toLowerCase();
  if (k === 'tab') {
    // Tab opens and closes the drawer. Shift+Tab, or Tab once the keyboard focus is showing, moves the focus as usual.
    const a = document.activeElement;
    if (ev.shiftKey || ev.ctrlKey || ev.altKey || ev.metaKey || (a && a !== document.body && a.matches(':focus-visible'))) return;
    ev.preventDefault();
    if (a && a !== document.body) a.blur();
    hud.setDrawer();
  }
  else if (k === ' ') { ev.preventDefault(); commit(); }
  else if (k === 'z' && hovered) cycleDrive(hovered);
  else if (k === 'x' && hovered) cycleHold(hovered);
  else if (k === 'c' && hovered && hovered.endsWith('_grip')) cycleDrive(hovered);
  else if (k === 'g') toggleGhost();
  else if (k === 'a') toggleAuto();
  else if (k === 'u') undo();
  else if (k === 'v') toggleCamera();
});

// ---- tips and toasts -------------------------------------------------------------------------
function showTip(ev, text) { hud.showTip(ev, text); }
function hideTip() { hud.hideTip(); }
function toast(text) { hud.toast(text, info ? info.names : null); }

// ---- events: the ticker lines. The pictures and the sound of an event come from look/fx.js. ----
function playEvents(fr) {
  for (const e of fr.events) {
    fx.event(e, info);
    if (e.type === 'dismember') toast(`${info.names[e.victim]} lost the ${e.part.replaceAll('_', ' ')}`);
    else if (e.type === 'fracture') toast(`${info.names[e.victim]} fractured ${e.joint.replaceAll('_', ' ')}`);
    else if (e.type === 'grip') toast(`${info.names[e.fighter]} grabbed ${e.target === 'world' ? 'the floor' : e.target.replaceAll('_', ' ')}`);
    else if (e.type === 'release') toast(`${info.names[e.fighter]} let go`);
    else if (e.type === 'dq') toast(`${info.names[e.fighter]} disqualified: ${e.parts.join(', ')} touched the floor`);
    else if (e.type === 'ko') toast(`KO: ${e.fighters.map(f => info.names[f]).join(' and ')} out of health`);
    else if (e.type === 'ringout') toast(`ring-out: ${e.fighters.map(f => info.names[f]).join(' and ')}`);
  }
}

// ---- camera ----------------------------------------------------------------------------------
// The "Fight cam" button shows the camera that is on. A drag switches to the free camera for a look
// around; that is not a choice against the fight camera, so playback brings the fight camera back.
// The button and the V key are a choice: after either, the camera stays as chosen.
let fightPref = true;
cam.onModeChange = m => $('b-follow').setAttribute('aria-pressed', String(m === 'fight'));
function toggleCamera() {
  fightPref = cam.mode !== 'fight';
  cam.setMode(fightPref ? 'fight' : 'free');
}
let fightIn = null;          // seconds until the "FIGHT!" banner; null when none is due
let playAfterBeat = false;   // a loaded replay starts to play when the bout-start beat is over
const FIGHT_AT = 1.8;        // the bout-start beat takes 2.2 s; the banner slams as the camera pulls back

// ---- turns -----------------------------------------------------------------------------------
async function nextTurn() {
  if (busy || !state || state.result.over || playing) return;
  busy = true;
  try {
    const r = await api('/api/commit', {game: info.id, player: 0});
    state = r.state;
    addFrames(r.frames);
    afterTurn();
  } catch (e) { toast(e.message); autoOn = false; }
  busy = false;
  refresh();
}
async function commit() {
  if (info && info.mode === 'watch') return nextTurn();
  if (!canEdit()) return;
  try {
    const r = await api('/api/commit', {game: info.id, player: me, states: edit[me], token});
    state = r.state;
    ghostPoses = null;
    if (r.frames.length) { addFrames(r.frames); afterTurn(); }
    else if (info.mode === 'hotseat') { me = 1 - me; edit[me] = [...state.states[me]]; refresh(); changed(); }
    else refresh();
  } catch (e) { toast(e.message); }
}
function addFrames(fs) {
  const start = frames.length;
  frames.push(...fs);
  $('timeline').max = frames.length - 1;
  cur = Math.max(0, start - 1);
  effectsFrom = start;
  playing = true;
}
function afterTurn() {
  if (info.mode === 'hotseat') me = 0;
  edit = [[...state.states[0]], [...state.states[1]]];
  refresh();
  if (state.result.over) showResult();
  else changed();
}
async function undo() {
  if (!state || !state.can_undo) return;
  try {
    const r = await api('/api/undo', {game: info.id});
    state = r.state;
    frames = r.frames;
    $('timeline').max = frames.length - 1;
    cur = frames.length - 1;
    effectsFrom = frames.length;
    playing = false;
    fx.clear();
    me = info.mode === 'online' ? seat : 0;
    edit = [[...state.states[0]], [...state.states[1]]];
    showFrame(cur); refresh(); changed();
  } catch (e) { toast(e.message); }
}
function showResult() {
  // the result shows when the last frame of a finished bout is on screen; the banner slams only when playback arrives there
  const over = state.result.over && cur === frames.length - 1;
  hud.setResult(over ? hud.describeResult(state.result, info) : null, arrived);
}
function toggleAuto() {
  autoOn = !autoOn;
  $('b-auto').setAttribute('aria-pressed', String(autoOn));
}
function toggleGhost() {
  ghostOn = !ghostOn;
  $('b-ghost').setAttribute('aria-pressed', String(ghostOn));
  if (ghostOn) fetchGhost(); else showFrame(cur);
}

function refresh() {
  $('s-mode').textContent = {watch: `${info.fighters[0]} vs ${info.fighters[1]}`, cpu: 'vs computer',
                             hotseat: 'hot-seat', online: 'two browsers'}[info.mode];
  const watch = info.mode === 'watch';
  $('b-commit').textContent = watch ? 'Next turn' : 'Commit turn';
  hud.setCorner(watch ? null : me, watch);
  $('b-auto').style.display = watch ? '' : 'none';
  $('b-ghost').style.display = watch ? 'none' : '';
  $('b-holdall').style.display = $('b-relaxall').style.display = watch ? 'none' : '';
  $('s-preset').textContent = preset;
  $('s-id').textContent = info.id;
  $('s-turn').textContent = `${state.turn + (state.result.over ? 0 : 1)} / ${Math.ceil(info.rules.matchframes / info.rules.turnframes)}`;
  $('who-lead').textContent = watch ? 'Computers fight' : 'Editing';
  $('who-name').textContent = watch ? '' : info.names[me];
  let wait = '';
  if (state.result.over) wait = 'bout over';
  else if (info.mode === 'online' && seat === null) wait = 'watching';
  else if (info.mode === 'online') wait = state.pending[seat] ? 'waiting for the other corner' : (state.pending[1 - seat] ? 'other corner is ready' : '');
  else if (info.mode === 'hotseat' && me === 1) wait = `${info.names[0]} has committed`;
  if (state.clock !== null && state.clock !== undefined && !state.result.over) wait += `${wait ? ', ' : ''}${state.clock} s left`;
  $('who-wait').textContent = wait;
  $('b-commit').disabled = info.mode === 'watch' ? (busy || state.result.over) : !canEdit();
  $('b-undo').disabled = !state.can_undo;
  renderJointTable();
}

async function poll() {
  if (!info || info.mode !== 'online') return;
  try {
    const r = await api('/api/state', {game: info.id, since: frames.length});
    const turnBefore = state.turn;
    state = r.state;
    if (r.frames.length) { addFrames(r.frames); }
    if (state.turn !== turnBefore) afterTurn(); else refresh();
  } catch (e) { /* the server may be busy; try again */ }
}

// ---- start a bout ----------------------------------------------------------------------------
// opts.fromStart: show the first frame, play the bout-start beat, then play the frames (a loaded replay).
function load(r, opts = {}) {
  info = r.info; state = r.state; frames = r.frames;
  seat = r.seat ?? null; token = r.token ?? null;
  me = info.mode === 'online' ? (seat ?? 0) : 0;
  edit = [[...state.states[0]], [...state.states[1]]];
  ghostPoses = null;
  if (info.looks) looks = info.looks;
  setArena();
  buildFighters();
  hud.setBout(info, looks);
  hud.setDrawer(info.mode !== 'watch');      // closed when computers fight, open when a human sets joints
  $('timeline').max = frames.length - 1;
  cur = opts.fromStart ? 0 : frames.length - 1;
  effectsFrom = opts.fromStart ? 1 : frames.length;
  playing = false; acc = 0;
  showFrame(cur);
  refresh();
  // the camera: a cut to this bout, with the start beat when the bout is at its first frame
  const p = frames[cur].poses;
  fx.clear();
  if (fightPref) cam.setMode('fight');
  cam.start(tmp.fromArray(p[0][0]), new THREE.Vector3().fromArray(p[1][0]));
  const opening = !!opts.fromStart || (!state.result.over && state.frame === 0);
  if (!opening) cam.reset();
  // with no beat (reduced motion) the banner still waits a few frames: the first frame of a new bout is slow to draw
  fightIn = opening ? (cam.beat ? FIGHT_AT : 0.15) : null;
  playAfterBeat = !!opts.fromStart && frames.length > 1;
  if (!state.result.over && !opts.fromStart) changed();
  clearInterval(pollTimer);
  if (info.mode === 'online') pollTimer = setInterval(poll, 500);
}

let presets = {}, defaults = {};
hud.fillSelect($('d-b0'), hud.BREEDS, hud.DEFAULT_LOOKS[0].breed);
hud.fillSelect($('d-b1'), hud.BREEDS, hud.DEFAULT_LOOKS[1].breed);
hud.fillSelect($('d-k0'), hud.COSTUMES, 'none');
hud.fillSelect($('d-k1'), hud.COSTUMES, 'none');
hud.fillSelect($('d-arena'), hud.ARENAS, 'wantilan');
hud.fillSelect($('d-style'), hud.STYLES, 'toon');
function paintCorner(f) {
  $('d-corner' + f).style.setProperty('--accent', $('d-c' + f).value);
  $('d-badge' + f).innerHTML = hud.portrait($('d-b' + f).value);
}
for (const f of [0, 1]) { $('d-c' + f).oninput = $('d-b' + f).onchange = () => paintCorner(f); paintCorner(f); }

// what the dialog asks the server for; `looks`, `arena` and `style` are for the look modules
function boutRequest() {
  const rules = {};
  for (const i of $('d-rules').querySelectorAll('input')) rules[i.dataset.k] = i.type === 'checkbox' ? i.checked : Number(i.value);
  return {mode: $('d-mode').value, ai: $('d-ai').value, preset: $('d-preset').value || 'classic', rules,
          fighters: [$('d-f0').value.trim() || 'cpu', $('d-f1').value.trim() || 'cpu'],
          accent: [$('d-c0').value, $('d-c1').value],
          looks: [0, 1].map(f => ({breed: $('d-b' + f).value, costume: $('d-k' + f).value})),
          arena: $('d-arena').value, style: $('d-style').value};
}
async function openSetup() {
  if (!Object.keys(defaults).length) {
    const r = await api('/api/presets');
    presets = r.presets; defaults = r.rules;
    $('d-preset').innerHTML = Object.keys(presets).map(p => `<option>${p}</option>`).join('');
    if (presets[preset]) $('d-preset').value = preset;
  }
  fillRules();
  $('d-share').textContent = $('d-error').textContent = '';
  $('setup').showModal();
}
function fillRules() {
  const rules = {...defaults, ...presets[$('d-preset').value]};
  const box = $('d-rules');
  box.innerHTML = '';
  for (const [k, v] of Object.entries(rules)) {
    if (Array.isArray(v) || k === 'winner') continue;
    const lab = document.createElement('label');
    const bool = typeof v === 'boolean';
    const input = bool ? `<input type="checkbox" data-k="${k}" ${v ? 'checked' : ''}>`
      : `<input type="number" step="any" data-k="${k}" value="${v}">`;
    const name = `<span>${k.charAt(0).toUpperCase()}${k.slice(1).replaceAll('_', ' ')}</span>`;
    if (bool) lab.className = 'check';
    lab.innerHTML = bool ? input + name : name + input;
    box.appendChild(lab);
  }
}
$('d-preset').onchange = fillRules;
$('d-cancel').onclick = () => $('setup').close();
$('d-start').onclick = async () => {
  const req = boutRequest();
  $('d-error').textContent = '';
  try {
    const r = await api('/api/new', req);
    preset = req.preset;
    looks = req.looks; arenaId = req.arena; styleId = req.style;
    load(r);
    if (r.info.mode === 'online') {
      const link = `${location.origin}${location.pathname}?join=${r.info.id}`;
      $('d-share').textContent = `Send this link to the other player: ${link}`;
      toast('waiting for the other corner to join');
    } else $('setup').close();
  } catch (e) { $('d-error').textContent = `The bout did not start: ${e.message}`; }
};

$('b-new').onclick = openSetup;
$('b-branch').onclick = async () => {
  // the last turn boundary at or before the frame on screen
  const turn = Math.floor(frames[cur].frame / info.rules.turnframes);
  try {
    const r = await api('/api/branch', {game: info.id, turn, mode: info.mode === 'online' ? 'hotseat' : info.mode});
    load(r);
    toast(`playing on from turn ${turn + 1}`);
  } catch (e) { toast(e.message); }
};
$('b-commit').onclick = commit;
$('b-undo').onclick = undo;
$('b-ghost').onclick = toggleGhost;
$('b-auto').onclick = toggleAuto;
$('b-follow').onclick = toggleCamera;
$('b-holdall').onclick = () => { if (canEdit()) { info.controls.forEach((c, i) => { if (!c.endsWith('_grip') && !state.fractured[me].includes(c)) edit[me][i] = HOLD; }); changed(); } };
$('b-relaxall').onclick = () => { if (canEdit()) { info.controls.forEach((c, i) => { if (!c.endsWith('_grip')) edit[me][i] = RELAX; }); changed(); } };
$('b-replay').onclick = () => {
  const n = info.rules.turnframes;
  cur = Math.max(0, frames.length - 1 - n);
  effectsFrom = cur + 1;
  playAfterBeat = false;
  fx.clear();
  playing = true;
};
$('b-play').onclick = () => {
  playAfterBeat = false;
  if (cur >= frames.length - 1) { cur = 0; effectsFrom = 1; fx.clear(); }
  playing = !playing;
};
$('timeline').oninput = e => {
  playing = false; playAfterBeat = false;
  cur = Number(e.target.value); effectsFrom = cur + 1;       // Play from here shows the hits again
  fx.clear();
  showFrame(cur);
};
$('b-save').onclick = async () => {
  const r = await api('/api/replay', {game: info.id});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(r)], {type: 'application/json'}));
  a.download = `cockpit-${info.id}.json`;
  a.click();
};
$('b-load').onclick = () => $('f-load').click();
$('f-load').onchange = async e => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const rep = JSON.parse(await file.text());
    const r = await api('/api/load_replay', {replay: rep});
    preset = 'replay';
    if (!r.info.looks) { looks = null; arenaId = 'wantilan'; styleId = 'toon'; }     // a server without looks: the defaults
    load(r, {fromStart: true});
  } catch (err) { toast(err.message); }
  e.target.value = '';       // so that the same file can be loaded again
};

// ---- main loop -------------------------------------------------------------------------------
const P = {p0: new THREE.Vector3(), p1: new THREE.Vector3(), head0: new THREE.Vector3(), head1: new THREE.Vector3(),
           playing: false, over: false, winner: null};
const eyeAt = [new THREE.Vector3(), new THREE.Vector3()], focus = new THREE.Vector3();
let last = performance.now(), clock = 0, wasPlaying = false, endSlow = false;
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  clock += dt;
  if (Math.abs(insetGoal - inset) > 0.5) { inset += (insetGoal - inset) * (1 - Math.exp(-dt / 0.07)); resize(); }
  else if (inset !== insetGoal) { inset = insetGoal; resize(); }
  if (info && frames[cur]) {
    if (playAfterBeat && !cam.beat) { playAfterBeat = false; playing = true; }
    if (playing && !wasPlaying) {
      endSlow = false; acc = 0;
      if (fightPref) cam.setMode('fight');        // playback returns to the fight camera
    }
    wasPlaying = playing;
    if (playing) {
      const fps = 1 / info.rules.frame_dt;     // simulated frames per real second at 1x
      acc += dt * fps * Number($('speed').value) * fx.timeScale;      // hit-stop and slow motion scale the clock
      while (acc >= 1 && cur < frames.length - 1) {
        acc -= 1;
        cur++;
        if (cur >= effectsFrom) playEvents(frames[cur]);
        if (fx.timeScale === 0) { acc = 0; break; }                   // a big hit: hold on the frame of the impact
      }
      // the last 30 frames of a finished bout play at a quarter of the speed
      if (state.result.over && !endSlow && cur >= effectsFrom && frames.length - 1 - cur <= 30 && cur < frames.length - 1) {
        fx.slow(0.25, 1.2, 'end');
        endSlow = true;
      }
      if (cur >= frames.length - 1) { playing = false; wasPlaying = false; acc = 0; effectsFrom = frames.length; arrived = true; }
      showFrame(cur);
      arrived = false;
      if (!playing) refresh();
    }
    // the camera, then everything that is drawn from where the fighters are now
    const fr = frames[cur];
    P.p0.fromArray(fr.poses[0][0]); P.p1.fromArray(fr.poses[1][0]);
    P.head0.fromArray(fr.poses[0][headK]); P.head1.fromArray(fr.poses[1][headK]);
    P.playing = playing;
    P.over = state.result.over && cur >= frames.length - 1;
    P.winner = state.result.winner;
    cam.update(dt, P);
    if (fightIn !== null) {
      fightIn -= dt;
      if (fightIn <= 0 || playing) { fightIn = null; hud.fight(); }
    }
    for (const f of [0, 1]) eyeAt[f].copy(skullLocal).applyQuaternion(parts[f].head.quaternion).add(parts[f].head.position);
    for (const f of [0, 1]) {
      chickens[f].update(dt, {time: clock, lookAt: eyeAt[1 - f], ko: cur >= koFrom[f], broken: brokenNow[f]});
    }
    focus.addVectors(P.p0, P.p1).multiplyScalar(0.5);
    arena.update(dt, clock, focus, P.p0.distanceTo(P.p1) / 2);
    // the joint markers and the ghost wait for the bout-start beat, which is a close-up of the heads
    const beat = cam.beat === 'start';
    markerRoot.visible = markersOn && !beat;
    ghostRoot.visible = !beat;
    if (markerRoot.visible) positionMarkers();
  }
  hud.setPlaying(playing);
  if (autoOn && info && info.mode === 'watch' && !playing && !busy && !state.result.over && cur === frames.length - 1) nextTurn();
  fx.update(dt);
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}

// for tests and for counting what a frame costs: the live objects, read-only by convention
window.cockpit = {renderer, scene, camera, cam, fx, get arena() { return arena; }, get chickens() { return chickens; },
                  get info() { return info; }, get state() { return state; }, get frames() { return frames; }, get cur() { return cur; }};

resize();
requestAnimationFrame(loop);
(async () => {
  const join = new URLSearchParams(location.search).get('join');
  try {
    if (join) { load(await api('/api/join', {game: join})); preset = 'host rules'; refresh(); }
    else { const req = boutRequest(); looks = req.looks; arenaId = req.arena; styleId = req.style; load(await api('/api/new', req)); }
  } catch (e) { toast(e.message); }
})();
