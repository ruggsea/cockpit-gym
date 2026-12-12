// Cockpit interface pieces that only touch the DOM: fighter plates, health bars, clock and pips,
// banners, the result plate, the ticker, tips, the corner drawer, the joint table, the timeline.
// It draws nothing in 3D. app.js owns the bout state and calls these.
import {BREEDS, COSTUMES, STYLES} from './look/chicken.js';
import {ARENAS} from './look/arena.js';

const $ = id => document.getElementById(id);
const reduced = matchMedia('(prefers-reduced-motion: reduce)');

// The option lists come from the look modules, so the dialog offers exactly what can be drawn.
export {BREEDS, COSTUMES, STYLES, ARENAS};
// How the portrait badge tints each breed. A breed without an entry gets the first one.
const PORTRAITS = {
  shamo: {plumage: '#8E3B21', comb: 'pea'},
  leghorn: {plumage: '#F4ECDD', comb: 'flop'},
  barred: {plumage: '#E9E4DA', comb: 'single', bars: true},
  australorp: {plumage: '#22302B', comb: 'single'},
  buff: {plumage: '#DDA548', comb: 'single'},
  silkie: {plumage: '#F7F3EA', comb: 'crest', skin: '#5F7190'},
};
export const DEFAULT_LOOKS = [{breed: 'shamo', costume: 'none'}, {breed: 'leghorn', costume: 'none'}];

export function fillSelect(el, table, value) {
  el.innerHTML = Object.entries(table).map(([id, t]) => `<option value="${id}">${t.name}</option>`).join('');
  if (value) el.value = value;
}
export const css = a => typeof a === 'string' ? a
  : `rgb(${a.slice(0, 3).map(x => Math.round(255 * x)).join(',')})`;

// ---- portrait badge: a gamecock head in profile, facing right -----------------------------------
const COMBS = {
  pea: 'M27 15 C26 10 30 9 32 12 C33 8 38 8 39 12 C41 10 45 12 44 16 Z',
  single: 'M25 17 C22 9 28 6 31 12 C31 3 40 3 40 11 C43 5 50 8 46 17 Z',
  flop: 'M24 18 C19 9 26 4 30 11 C30 1 40 0 41 10 C45 3 53 7 49 15 C52 18 50 23 46 21 Z',
};
export function portrait(breedId) {
  const b = PORTRAITS[breedId] || PORTRAITS.shamo;
  const top = b.comb === 'crest'
    ? `<g fill="${b.plumage}"><circle cx="29" cy="14" r="6.5"/><circle cx="38" cy="10" r="7"/><circle cx="45" cy="16" r="5.5"/><circle cx="35" cy="16" r="6"/></g>`
    : `<path d="${COMBS[b.comb]}" fill="#D8262B"/>`;
  const bars = b.bars
    ? '<path d="M26 20 q4 -3.5 8 -4 M24.7 25 q3 -1.6 7 -1.6 M26 30.5 q4 -1.8 9 -1 M31 35.5 q3 -1 6 .3" fill="none" stroke-width="2.2"/>' : '';
  return `<svg viewBox="7 1 56 56" aria-hidden="true" focusable="false">
<g stroke="#15110E" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round">
<path d="M4 68 C6 47 14 33 27 27 L44 31 C43 41 46 50 54 58 L56 68 Z" fill="var(--accent)"/>
<path d="M16 50 l2.5 9 M26 46 l3 10 M36 45 l4 9 M45 53 l3 6" fill="none" stroke-width="1.7" opacity=".5"/>
${top}
<path d="M44 21.5 L60 27 L45 31.5 Z" fill="#F5B83A"/>
<circle cx="36" cy="24.5" r="11.5" fill="${b.plumage}"/>
${bars}
<path d="M46.5 25 L60 27 L46 31 Z" fill="#F5B83A" stroke-width="1.6"/>
<path d="M41 33.5 C46.5 33 48 40 44.5 44.5 C40 43 38 37 41 33.5 Z" fill="${b.skin || '#D8262B'}"/>
<circle cx="40.5" cy="23.5" r="3.6" fill="#F4ECDD" stroke-width="1.6"/>
<circle cx="41.6" cy="24" r="1.6" fill="#15110E" stroke="none"/>
<path d="M34 18.5 L45.5 21.5" fill="none" stroke-width="2.8"/>
</g></svg>`;
}

// ---- the bout plate: names, accents, badges, pips, timeline ticks -------------------------------
let rules = null, lastPct = [null, null], pipCount = 0;

/** Call when a bout loads. info: the server's bout info. looks: [{breed, costume}, {breed, costume}] or null. */
export function setBout(info, looks) {
  rules = info.rules;
  looks = info.looks || looks || DEFAULT_LOOKS;
  const root = document.documentElement.style;
  for (const f of [0, 1]) {
    root.setProperty('--a' + f, css(info.accent[f]));
    $('badge' + f).innerHTML = portrait(looks[f] && looks[f].breed);
    $('n' + f).textContent = info.names[f];
    $('u' + f).textContent = rules.health ? 'health' : 'points';
  }
  $('hud').classList.toggle('points', !rules.health);
  lastPct = [null, null];
  pipCount = Math.max(1, Math.ceil(rules.matchframes / rules.turnframes));
  const pips = $('pips');
  pips.innerHTML = '<i></i>'.repeat(pipCount);
  pips.classList.toggle('many', pipCount > 12);
  const ticks = [];
  for (let k = 0; k <= pipCount; k++) {
    const x = Math.min(1, k * rules.turnframes / rules.matchframes);
    ticks.push(`<i ${k === 0 || k === pipCount ? 'class="end" ' : ''}style="left:${(100 * x).toFixed(3)}%"></i>`);
  }
  $('tl-ticks').innerHTML = ticks.join('');
  clearBanner();
  setResult(null);
}

/** Show one frame's numbers: health or points, the clock, the pips. fr: {frame, points}. */
export function frame(fr) {
  const H = rules.health || 0;
  for (const p of [0, 1]) {
    if (H) {
      const hp = Math.max(0, H - fr.points[1 - p]);
      const pct = 100 * hp / H, w = pct.toFixed(2) + '%';
      const bar = $('bar' + p), trail = bar.querySelector('.trail');
      if (lastPct[p] === null || pct > lastPct[p]) {       // first frame, or health went up (scrub, take back): no trail
        trail.classList.add('snap');
        trail.style.width = w;
        void trail.offsetWidth;
        trail.classList.remove('snap');
      } else trail.style.width = w;
      bar.querySelector('.fill').style.width = w;
      lastPct[p] = pct;
      $('h' + p).textContent = Math.round(hp).toLocaleString('en-US');
    } else $('h' + p).textContent = Math.round(fr.points[p]).toLocaleString('en-US');
  }
  $('clock').textContent = (Math.max(0, rules.matchframes - fr.frame) * rules.frame_dt).toFixed(2);
  const done = Math.floor(fr.frame / rules.turnframes);
  const pips = $('pips').children;
  for (let k = 0; k < pips.length; k++) pips[k].className = k < done ? 'done' : k === done ? 'now' : '';
}

/** Timeline: the track is the whole match; the slider covers the frames that exist. */
export function timeline(curFrame, lastFrame) {
  const m = rules.matchframes;
  const have = 100 * Math.min(1, lastFrame / m);
  $('timeline').style.width = `calc(${have.toFixed(3)}% + 8px)`;
  $('tl-have').style.width = have.toFixed(3) + '%';
  $('tl-played').style.width = (100 * Math.min(1, curFrame / m)).toFixed(3) + '%';
  $('fr').textContent = `${curFrame} / ${m}`;
}

let wasPlaying = null;
export function setPlaying(on) {
  if (on === wasPlaying) return;
  wasPlaying = on;
  $('b-play').classList.toggle('playing', on);
  $('b-play-t').textContent = on ? 'Pause' : 'Play';
}

// ---- banners and the result plate ---------------------------------------------------------------
let bannerTimers = [];
export function clearBanner() {
  bannerTimers.forEach(clearTimeout);
  bannerTimers = [];
  $('banner').className = '';
}
/** Slam a banner in, hold it 1.2 s, take it away. opts: {sub, tone (a CSS colour), exit: 'fade' | 'shrink', hold (ms)}.
 *  Returns a promise that resolves when the banner is gone. */
export function banner(text, opts = {}) {
  clearBanner();
  const b = $('banner'), txt = b.querySelector('.txt');
  txt.textContent = text;
  txt.style.setProperty('--n', text.length);
  b.querySelector('.sub').textContent = opts.sub || '';
  b.style.setProperty('--tone', opts.tone || 'var(--gold)');
  void b.offsetWidth;
  b.className = 'on slam';
  const slam = reduced.matches ? 0 : 260, out = reduced.matches ? 0 : (opts.exit === 'shrink' ? 380 : 300);
  return new Promise(done => {
    bannerTimers.push(setTimeout(() => { b.className = 'on ' + (opts.exit || 'fade'); }, slam + (opts.hold ?? 1200)));
    bannerTimers.push(setTimeout(() => { b.className = ''; done(); }, slam + (opts.hold ?? 1200) + out));
  });
}

/** Words for a finished bout. result: state.result from the server. */
export function describeResult(result, info) {
  const w = result.winner, draw = w === null || w === undefined;
  const name = draw ? null : info.names[w], loser = draw ? null : info.names[1 - w];
  const pts = (result.points || [0, 0]).map(x => Math.round(x).toLocaleString('en-US'));
  const verdict = draw ? 'DRAW' : `${name} WINS`;
  const tone = draw ? 'var(--gold)' : `var(--a${w})`;
  switch (result.reason) {
    case 'KO': return {banner: 'K.O.', verdict, tone,
      sub: draw ? 'Both out of health' : `${name} wins by knockout`, reason: draw ? 'double knockout' : 'by knockout'};
    case 'ring-out': return {banner: 'RING OUT', verdict, tone,
      sub: draw ? 'Both left the ring' : `${loser} left the ring`, reason: draw ? 'both left the ring' : `${loser} left the ring`};
    case 'disqualification': return {banner: verdict, verdict, tone,
      sub: draw ? 'Both disqualified' : `${loser} disqualified`, reason: draw ? 'both disqualified' : `${loser} disqualified`};
    case 'time': return {banner: verdict, verdict, tone,
      sub: draw ? `Time. Level on points at ${pts[0]}` : `Time. On points, ${pts[w]} to ${pts[1 - w]}`,
      reason: draw ? `level on points at ${pts[0]}` : `on points, ${pts[w]} to ${pts[1 - w]}`};
    default: return {banner: verdict, verdict, tone, sub: result.reason || '', reason: result.reason || ''};
  }
}

let resultKey = null;
/** The end of a bout. d: from describeResult, or null to clear. slam: play the big banner first, then leave the plate.
 *  Calling it again with the same words does nothing, so it is safe to call on every frame. */
export function setResult(d, slam = false) {
  const plate = $('result');
  const key = d ? d.verdict + '|' + d.reason : null;
  if (key === resultKey) return;
  resultKey = key;
  plate.classList.remove('pop');
  if (!d) { plate.hidden = true; if ($('banner').dataset.kind === 'result') clearBanner(); return; }
  plate.querySelector('b').textContent = d.verdict;
  plate.querySelector('span').textContent = d.reason;
  plate.style.setProperty('--tone', d.tone);
  const show = () => { if (resultKey !== key) return; plate.hidden = false; void plate.offsetWidth; plate.classList.add('pop'); };
  if (!slam) { plate.hidden = false; return; }
  plate.hidden = true;
  $('banner').dataset.kind = 'result';
  banner(d.banner, {sub: d.sub, tone: d.tone, exit: 'shrink'}).then(() => { $('banner').dataset.kind = ''; });
  bannerTimers.push(setTimeout(show, (reduced.matches ? 0 : 260) + 1200 + (reduced.matches ? 0 : 200)));
}
export function fight() { $('banner').dataset.kind = ''; return banner('FIGHT!', {tone: 'var(--gold)'}); }

// ---- ticker and tips ----------------------------------------------------------------------------
/** One short event line, lower left. names: info.names; a line that starts with a fighter's name takes that corner's colour. */
export function toast(text, names) {
  text = text.replace(/\b([lr]) (?=[a-z])/g, (m, s) => s === 'l' ? 'left ' : 'right ');
  const d = document.createElement('div');
  const f = names ? names.findIndex(n => n && (text === n || text.startsWith(n + ' '))) : -1;
  if (f >= 0) {
    d.className = 'f' + f;
    const b = document.createElement('b');
    b.textContent = names[f];
    d.append(b, text.slice(names[f].length));
  } else d.textContent = text.charAt(0).toUpperCase() + text.slice(1);
  const box = $('toasts');
  box.appendChild(d);
  setTimeout(() => d.classList.add('bye'), 2800);
  setTimeout(() => d.remove(), 3200);
  while (box.children.length > 6) box.firstChild.remove();
}

/** A tip at the pointer. The first line of the text is the title. */
export function showTip(ev, text) {
  const t = $('tip');
  const [head, ...rest] = String(text).split('\n');
  t.textContent = '';
  const b = document.createElement('b');
  b.textContent = head.replace(/^l_/, 'left ').replace(/^r_/, 'right ').replaceAll('_', ' ');
  t.append(b, rest.join('\n'));
  t.style.display = 'block';
  const w = t.offsetWidth, h = t.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 12;
  if (y + h > innerHeight - 8) y = ev.clientY - h - 10;
  t.style.left = Math.max(4, x) + 'px';
  t.style.top = Math.max(4, y) + 'px';
}
export function hideTip() { $('tip').style.display = 'none'; }

// ---- corner drawer ------------------------------------------------------------------------------
export function drawerOpen() { return $('drawer').classList.contains('open'); }
/** Open, close, or (with no argument) toggle the drawer. Fires `cockpit:drawer` on document, detail {open, width}. */
export function setDrawer(open = !drawerOpen()) {
  const d = $('drawer');
  d.classList.toggle('open', open);
  $('drawer-body').inert = !open;
  $('b-drawer').setAttribute('aria-expanded', String(open));
  document.dispatchEvent(new CustomEvent('cockpit:drawer', {detail: {open, width: open ? d.offsetWidth : 0}}));
}
$('b-drawer').addEventListener('click', () => setDrawer());

/** Whose corner the drawer edits (0, 1, or null for nobody), and where the turn buttons sit:
 *  when computers fight, "Next turn" and "Auto" move to the transport bar so they show with the drawer closed. */
export function setCorner(f, watch) {
  const d = $('drawer');
  d.classList.toggle('c0', f === 0);
  d.classList.toggle('c1', f === 1);
  const commit = $('b-commit'), auto = $('b-auto');
  const home = watch ? $('dock') : $('turn-main');
  if (commit.parentNode !== home) {
    if (watch) home.append(commit, auto); else home.prepend(commit, auto);
  }
}

// A joint button's tip sits just left of the drawer, level with the row, so it never covers the table.
function tipBeside(el) {
  const t = $('tip'), r = el.getBoundingClientRect(), d = $('drawer').getBoundingClientRect();
  showTip({clientX: 0, clientY: 0}, el.dataset.tip);
  t.style.left = Math.max(4, d.left - t.offsetWidth - 8) + 'px';
  t.style.top = Math.max(4, Math.min(innerHeight - t.offsetHeight - 4, r.top + r.height / 2 - t.offsetHeight / 2)) + 'px';
}

// ---- joint table --------------------------------------------------------------------------------
const WING = ['pec', 'shoulder', 'shoulder_twist', 'elbow', 'wrist'];
const LEG = ['glute', 'hip', 'hip_twist', 'knee', 'ankle'];
const GROUPS = [['torso', 'Head and torso'], ['r_wing', 'Right wing'], ['l_wing', 'Left wing'],
                ['r_leg', 'Right leg'], ['l_leg', 'Left leg'], ['grips', 'Grips']];
function regionOf(c) {
  if (c.endsWith('_grip')) return ['grips', c[0] === 'r' ? 0 : 1, c[0] === 'r' ? 'right tip' : 'left tip'];
  const m = /^([rl])_(.+)$/.exec(c);
  if (!m) return ['torso', 0, c.replaceAll('_', ' ')];
  const base = m[2], label = base.replaceAll('_', ' ');
  if (WING.includes(base) || /wing|shoulder|elbow|wrist|pec|hand/.test(base)) return [m[1] + '_wing', WING.indexOf(base) + 1 || 99, label];
  return [m[1] + '_leg', LEG.indexOf(base) + 1 || 99, label];
}

let jointKey = null, jointCb = null, jointBtns = [];   // jointBtns: {c, i, v, isGrip, el, row}
/** Build the table once per bout. cb: {set(control, value), group(controls, value)}. */
export function buildJoints(info, cb) {
  jointCb = cb;
  const key = info.id + '|' + info.controls.join(',');
  if (key === jointKey) return;
  jointKey = key;
  const box = $('joints');
  box.textContent = '';
  jointBtns = [];
  const by = {};
  info.controls.forEach((c, i) => {
    const [g, order, label] = regionOf(c);
    (by[g] = by[g] || []).push({c, i, order, label});
  });
  for (const [g, title] of GROUPS) {
    const list = by[g];
    if (!list) continue;
    if (g !== 'torso') list.sort((a, b) => a.order - b.order);
    const sec = document.createElement('section');
    sec.className = 'jg' + (g === 'torso' || g === 'grips' ? ' wide' : '');
    const head = document.createElement('header');
    const h = document.createElement('h3');
    h.textContent = title;
    head.appendChild(h);
    if (g !== 'grips') for (const [v, lab] of [[3, 'Hold'], [4, 'Relax']]) {
      const b = document.createElement('button');
      b.textContent = lab;
      b.dataset.group = g; b.dataset.v = v;
      b.setAttribute('aria-label', `${lab} every joint: ${title.toLowerCase()}`);
      head.appendChild(b);
    }
    sec.appendChild(head);
    const rows = document.createElement('div');
    rows.className = 'rows';
    for (const {c, i, label} of list) {
      const isGrip = g === 'grips';
      const row = document.createElement('div');
      row.className = 'jr';
      const name = document.createElement('span');
      name.className = 'jn';
      name.textContent = label;
      const seg = document.createElement('span');
      seg.className = 'seg' + (isGrip ? ' grip' : '');
      seg.setAttribute('role', 'group');
      seg.setAttribute('aria-label', c.replaceAll('_', ' '));
      for (const [v, lab] of (isGrip ? [[1, 'Open'], [3, 'Grip']] : [[1, '1'], [2, '2'], [3, 'H'], [4, 'R']])) {
        const b = document.createElement('button');
        b.textContent = lab;
        b.className = isGrip ? (v >= 3 ? 'g1' : 'g0') : 's' + v;
        b.setAttribute('aria-label', `${c} ${lab}`);
        b.dataset.tip = c + '\n' + (isGrip ? (v >= 3 ? 'Close the wing tip: it grabs what it touches.' : 'Open the wing tip: let go.')
          : v === 1 ? `Drive 1: ${info.joints[c].labels[0]}.` : v === 2 ? `Drive 2: ${info.joints[c].labels[1]}.`
          : v === 3 ? 'Hold: keep the joint stiff where it is.' : 'Relax: let the joint go limp.');
        seg.appendChild(b);
        jointBtns.push({c, i, v, isGrip, el: b, row, g});
      }
      row.append(name, seg);
      rows.appendChild(row);
    }
    sec.appendChild(rows);
    box.appendChild(sec);
  }
}
/** Show the states. states: the 26 values being edited, or null to hide the table (nobody edits). */
export function updateJoints(states, broken, fract, canEdit) {
  const box = $('joints');
  box.hidden = !states;
  if (!states) return;
  for (const b of jointBtns) {
    const s = states[b.i];
    const torn = broken.has(b.c), fx = !b.isGrip && fract.has(b.c);
    const on = String(b.isGrip ? (b.v >= 3) === (s >= 3) : s === b.v);
    if (b.el.getAttribute('aria-pressed') !== on) b.el.setAttribute('aria-pressed', on);
    b.el.disabled = torn || fx || !canEdit;
    b.row.classList.toggle('torn', torn);
    b.row.classList.toggle('fract', fx && !torn);
  }
  for (const b of box.querySelectorAll('header button')) b.disabled = !canEdit;
}
{
  const box = $('joints');
  box.addEventListener('click', ev => {
    const el = ev.target.closest('button');
    if (!el || !jointCb) return;
    if (el.dataset.group) {
      const g = el.dataset.group;
      jointCb.group([...new Set(jointBtns.filter(b => b.g === g).map(b => b.c))], Number(el.dataset.v));
      return;
    }
    const b = jointBtns.find(x => x.el === el);
    if (b) jointCb.set(b.c, b.v);
  });
  box.addEventListener('mouseover', ev => {
    const el = ev.target.closest('button[data-tip]');
    if (el) tipBeside(el); else hideTip();
  });
  box.addEventListener('mouseleave', hideTip);
  box.addEventListener('focusin', ev => {
    const el = ev.target.closest('button[data-tip]');
    if (!el || !el.matches(':focus-visible')) return;
    tipBeside(el);
  });
  box.addEventListener('focusout', hideTip);
}

// The colours of the four joint states in the table (ui.css `.seg button.sN`); the 3D joint markers use the same.
export const STATE_COLORS = {1: '#F2B632', 2: '#7FA0FF', 3: '#F4ECDD', 4: '#F4ECDD' /* hollow, dashed */};
