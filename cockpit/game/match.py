"""One bout: the rules engine around the physics.

Each turn both fighters set 26 controls (24 joints, two grips), then the match simulates
`turnframes` frames. Per frame it scores hits, tears off or fractures body parts, makes and
releases grips, and checks for disqualification and ring-outs.

Joint states: 1 and 2 drive the joint one way or the other, 3 holds it, 4 relaxes it.
Grip states: 1 or 2 open, 3 or 4 closed.
"""
import copy
import math

import mujoco
import numpy as np

from . import model as mdl
from .mods import CONTROLS, GRIP_HAND, GRIPS, JOINTS, joint_table, load_mod

HOLD, RELAX = 3, 4
_COMPILED = {}      # model XML -> compiled model, never changed; every match works on its own copy


# Sums of products are written out, one multiplication and one addition at a time, instead of numpy's `@` and
# `linalg.norm`: those go to a BLAS library that picks different code for different CPUs, and the last bit of a
# sum then depends on the machine. With this, Linux x86-64 machines play the same fight (see checks.py).
def _dot(a, b):
    total = 0.0
    for x, y in zip(a.tolist(), b.tolist()):
        total += x * y
    return total


def _norm(v):
    return math.sqrt(_dot(v, v))


def _to_body(mat, v):
    """A world vector in the frame of a body: transpose(R) v, R given as 9 numbers row by row."""
    m, v = np.asarray(mat).reshape(9).tolist(), np.asarray(v).tolist()
    return [m[0] * v[0] + m[3] * v[1] + m[6] * v[2], m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
            m[2] * v[0] + m[5] * v[1] + m[8] * v[2]]


START_STATES = [HOLD] * len(JOINTS) + [1, 1]


class Match:
    def __init__(self, mod=None):
        self.mod = mod or load_mod()
        self.rules = self.mod["rules"]
        self.keep_poses = True                # False: frames carry no poses (nobody draws them), which is faster
        self.jt = joint_table(self.mod)
        self.body_names = [e[0] for e in self.mod["body"]]
        self.parent_joint = {v["body"]: k for k, v in self.jt.items()}
        self.reset()

    # ---- set-up -------------------------------------------------------------------------
    def reset(self):
        self.broken = [set(), set()]          # dismembered joints
        self.fractured = [set(), set()]       # joints that can no longer be driven
        self.states = [list(START_STATES), list(START_STATES)]
        self.hold_target = [{}, {}]
        self.grips = [{"l_hand": None, "r_hand": None}, {"l_hand": None, "r_hand": None}]
        self.points = [0.0, 0.0]              # damage dealt by each fighter
        self.injury = [dict.fromkeys(self.body_names, 0.0) for _ in range(2)]   # damage taken per part
        self.frame = 0
        self.dq_count = [0, 0]
        self.touching = set()                 # pairs of parts in contact, so a long contact scores once
        self.over = False
        self.winner = None
        self.end_reason = ""
        self.turn = 0
        self.history = []                     # the controls of every turn, for replays
        self._build()
        for p in range(2):
            for j in JOINTS:
                self.hold_target[p][j] = float(self.d.qpos[self.qadr[p][j]])
        self._apply_controls()

    def _build(self, carry=None):
        xml = mdl.build_xml(self.mod, (frozenset(self.broken[0]), frozenset(self.broken[1])))
        if xml not in _COMPILED:
            if len(_COMPILED) > 64:           # torn-off parts make new models; do not keep them all
                _COMPILED.clear()
            _COMPILED[xml] = mujoco.MjModel.from_xml_string(xml)
        self.m = copy.copy(_COMPILED[xml])    # compiling takes 10 times as long as copying
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.dt = m.opt.timestep
        self.body_id = [{n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "p%d_%s" % (p, n))
                         for n in self.body_names} for p in range(2)]
        self.qadr, self.dadr, self.act = [{}, {}], [{}, {}], [{}, {}]
        for p in range(2):
            for j in JOINTS:
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "p%d_%s" % (p, j))
                if jid >= 0:
                    self.qadr[p][j] = m.jnt_qposadr[jid]
                    self.dadr[p][j] = m.jnt_dofadr[jid]
        # which fighter and which body part every geom belongs to
        self.geom_owner = np.full(m.ngeom, -1)
        self.geom_part = [None] * m.ngeom
        for g in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name.startswith("p0_") or name.startswith("p1_"):
                self.geom_owner[g] = int(name[1])
                self.geom_part[g] = name[3:name.rindex("_g")]
        self.floor_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.eq_id = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, i): i for i in range(m.neq)}
        self._build_actuators()
        if carry:
            self._carry_state(carry)
        mujoco.mj_forward(m, self.d)

    def _build_actuators(self):
        """Every joint has a general actuator whose gains are set from its state each turn:
        drive = velocity servo, hold = position servo, relax = no force. MuJoCo integrates the
        velocity terms implicitly, which keeps stiff holds stable on light parts like the hands."""
        m = self.m
        self.act = [{}, {}]
        for p in range(2):
            for j in self.qadr[p]:
                self.act[p][j] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "p%d_%s" % (p, j))

    # ---- state carried across rebuilds -----------------------------------------------------
    def _capture(self):
        m, d = self.m, self.d
        bodies = {}
        for b in range(1, m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
            bodies[name] = (d.xpos[b].copy(), d.xquat[b].copy(), vel)
        joints = {}
        for p in range(2):
            for j in self.qadr[p]:
                joints["p%d_%s" % (p, j)] = (float(d.qpos[self.qadr[p][j]]), float(d.qvel[self.dadr[p][j]]))
        eqs = {n: (bool(d.eq_active[i]), m.eq_data[i].copy()) for n, i in self.eq_id.items() if d.eq_active[i]}
        return {"bodies": bodies, "joints": joints, "eqs": eqs, "time": d.time}

    def _carry_state(self, c):
        m, d = self.m, self.d
        d.time = c["time"]
        for j in range(m.njnt):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.jnt_bodyid[j])
                pos, quat, vel = c["bodies"][bname]
                d.qpos[qa:qa + 3] = pos
                d.qpos[qa + 3:qa + 7] = quat
                rot = np.zeros(9)
                mujoco.mju_quat2Mat(rot, quat)
                d.qvel[da:da + 3] = vel[3:6]                      # linear, world frame
                d.qvel[da + 3:da + 6] = _to_body(rot, vel[0:3])          # angular, body frame
            elif name in c["joints"]:
                d.qpos[qa], d.qvel[da] = c["joints"][name]
        for n, (active, data) in c["eqs"].items():
            i = self.eq_id[n]
            m.eq_data[i] = data
            d.eq_active[i] = active

    # ---- controls -----------------------------------------------------------------------------
    def set_controls(self, p, states):
        """states: 26 ints in CONTROLS order, each 1-4."""
        states = [int(s) for s in states]
        if len(states) != len(CONTROLS) or any(s not in (1, 2, 3, 4) for s in states):
            raise ValueError("need %d states, each 1-4" % len(CONTROLS))
        for i, j in enumerate(JOINTS):
            if states[i] == HOLD and (self.states[p][i] != HOLD) and j in self.qadr[p]:
                self.hold_target[p][j] = float(self.d.qpos[self.qadr[p][j]])
        self.states[p] = states
        self._apply_controls()

    # Gains per unit of joint strength. A held joint is a stiff spring with damping. A driven joint
    # is a motor: full strength at rest, and less force the faster it turns, down to zero at
    # DRIVE_TOP x its rated speed. So a limb speeds up and slows down instead of moving at one speed.
    HOLD_KP, HOLD_KD, DRIVE_TOP = 25.0, 1.2, 1.4

    def _apply_controls(self):
        m, d = self.m, self.d
        for p in range(2):
            for j, a in self.act[p].items():
                info = self.jt[j]
                st = info["strength"]
                s = RELAX if j in self.fractured[p] else self.states[p][JOINTS.index(j)]
                if s == HOLD:
                    kp, kd = self.HOLD_KP * st, self.HOLD_KD * st
                    m.actuator_gainprm[a, 0] = kp
                    m.actuator_biasprm[a, :3] = [0, -kp, -kd]
                    d.ctrl[a] = self.hold_target[p][j]
                elif s in (1, 2):
                    # force = strength * (direction - velocity / top speed), clamped to +-strength
                    m.actuator_gainprm[a, 0] = st
                    m.actuator_biasprm[a, :3] = [0, 0, -st / (self.DRIVE_TOP * info["speed"])]
                    d.ctrl[a] = 1 if s == 1 else -1
                else:
                    m.actuator_gainprm[a, 0] = 0
                    m.actuator_biasprm[a, :3] = [0, 0, 0]
                    d.ctrl[a] = 0

    # ---- simulation -----------------------------------------------------------------------------
    def play_turn(self, controls=None, keep=True, on_frame=None):
        """controls: [states_p0, states_p1] or None to keep both. Simulates one turn.
        Returns the list of frames (poses and events) for display. `on_frame()` is called after every frame."""
        if self.over:
            return []
        if controls is not None:
            for p in range(2):
                if controls[p] is not None:
                    self.set_controls(p, controls[p])
        self.history.append([list(self.states[0]), list(self.states[1])])
        frames = []
        n = min(self.rules["turnframes"], self.rules["matchframes"] - self.frame)
        for _ in range(n):
            frames.append(self.step_frame())
            if on_frame:
                on_frame()
            if self.over:
                break
        self.turn += 1
        if not self.over and self.frame >= self.rules["matchframes"]:
            self._finish(None, "time")
        if frames:
            frames[-1]["end"] = self.result() if self.over else None
        return frames

    def step_frame(self):
        r = self.rules
        m, d = self.m, self.d
        hits = {}        # (victim p, victim part) -> [attacker speed, attacker part, contact pos]
        floor_touch = [set(), set()]
        grab = {}        # (p, hand) -> (target, contact pos)
        for _ in range(r["substeps"]):
            mujoco.mj_step(m, d)
            now = set()      # (fighter 0 part, fighter 1 part) pairs in contact after this step
            for i in range(d.ncon):
                c = d.contact[i]
                g1, g2 = c.geom1, c.geom2
                o1, o2 = self.geom_owner[g1], self.geom_owner[g2]
                if o1 < 0 and o2 < 0:
                    continue
                if (g1 == self.floor_geom or g2 == self.floor_geom):
                    g, o = (g2, o2) if g1 == self.floor_geom else (g1, o1)
                    if o >= 0:
                        part = self.geom_part[g]
                        floor_touch[o].add(part)
                        if part in ("l_hand", "r_hand"):
                            grab.setdefault((o, part), ("world", c.pos.copy()))
                    continue
                if o1 < 0 or o2 < 0 or o1 == o2:
                    continue
                pa, pb = self.geom_part[g1], self.geom_part[g2]
                for (oo, pp, other) in ((o1, pa, pb), (o2, pb, pa)):
                    if pp in ("l_hand", "r_hand"):
                        grab.setdefault((oo, pp), (other, c.pos.copy()))
                key = (pa, pb) if o1 == 0 else (pb, pa)
                if key in now:
                    continue
                now.add(key)
                if key in self.touching:
                    continue          # a contact that goes on scores nothing; only the impact does
                # the impact: how fast each side's surface moves into the other, along the contact normal
                n = c.frame[0:3]
                v1 = self._point_vel(o1, pa, c.pos)
                v2 = self._point_vel(o2, pb, c.pos)
                into = {o1: max(0.0, _dot(v1, n)), o2: max(0.0, -_dot(v2, n))}
                for victim, vpart, apart in ((o1, pa, pb), (o2, pb, pa)):
                    speed = into[1 - victim]
                    h = hits.get((victim, vpart))
                    if h is None or speed > h[0]:
                        hits[(victim, vpart)] = [speed, apart, c.pos.copy()]
            self.touching = now
        self.frame += 1
        events = []
        # hits: damage grows with the square of the striking surface's speed above hit_speed
        torn = [set(), set()]
        for (victim, vpart), (speed, apart, pos) in hits.items():
            dmg = r["damage_scale"] * max(0.0, speed - r["hit_speed"]) ** 2
            if dmg > 0:
                self.points[1 - victim] += dmg
                self.injury[victim][vpart] += dmg
                events.append({"type": "hit", "victim": victim, "part": vpart, "by": apart,
                               "damage": round(dmg, 1), "speed": round(speed, 2),
                               "pos": [round(float(x), 3) for x in pos]})
            joint = self.parent_joint.get(vpart)
            if joint and joint not in self.broken[victim]:
                if r["dismemberment"] and speed > r["dm_speed"]:
                    torn[victim].add(joint)
                    events.append({"type": "dismember", "victim": victim, "joint": joint, "part": vpart,
                                   "pos": [round(float(x), 3) for x in pos]})
                elif r["fracture"] and speed > r["fracture_speed"] and joint not in self.fractured[victim]:
                    self.fractured[victim].add(joint)
                    events.append({"type": "fracture", "victim": victim, "joint": joint,
                                   "pos": [round(float(x), 3) for x in pos]})
        # grips
        if r["grip"]:
            for p in range(2):
                for g in GRIPS:
                    hand = GRIP_HAND[g]
                    closed = self.states[p][CONTROLS.index(g)] >= 3
                    cur = self.grips[p][hand]
                    if not closed and cur:
                        self._release(p, hand)
                        events.append({"type": "release", "fighter": p, "hand": hand})
                    elif closed and not cur and (p, hand) in grab:
                        target, pos = grab[(p, hand)]
                        self._grab(p, hand, target, pos)
                        events.append({"type": "grip", "fighter": p, "hand": hand, "target": target})
        # disqualification: a part that is not allowed to touch the floor
        if r["disqualification"]:
            for p in range(2):
                bad = floor_touch[p] - set(r["dq_safe"])
                self.dq_count[p] = self.dq_count[p] + 1 if bad else 0
                if bad and self.dq_count[p] > r["dq_timeout"]:
                    events.append({"type": "dq", "fighter": p, "parts": sorted(bad)})
            dq = [self.dq_count[p] > r["dq_timeout"] for p in range(2)]
            if any(dq) and not self.over:
                self._finish(None if all(dq) else (1 if dq[0] else 0), "disqualification")
        if r.get("health", 0) > 0 and not self.over:
            hp = self.health()
            down = [hp[p] <= 0 for p in range(2)]
            if any(down):
                events.append({"type": "ko", "fighters": [p for p in range(2) if down[p]]})
                self._finish(None if all(down) else (1 if down[0] else 0), "KO")
        if r["ring_radius"] > 0 and not self.over:
            out = [_norm(self.d.xpos[self.body_id[p]["groin"]][:2]) > r["ring_radius"] for p in range(2)]
            if any(out):
                events.append({"type": "ringout", "fighters": [p for p in range(2) if out[p]]})
                self._finish(None if all(out) else (1 if out[0] else 0), "ring-out")
        if torn[0] or torn[1]:
            for p in range(2):
                for j in torn[p]:
                    self.broken[p].add(j)
                    self.fractured[p].discard(j)
            self._build(carry=self._capture())
            self._apply_controls()
        if self.frame >= r["matchframes"] and not self.over:
            self._finish(None, "time")
        return {"frame": self.frame, "poses": self.poses() if self.keep_poses else None, "events": events,
                "points": [round(x, 1) for x in self.points]}

    def _point_vel(self, p, part, pos):
        """World velocity of the point `pos` moving with fighter p's body part."""
        b = self.body_id[p][part]
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
        return vel[3:6] + np.cross(vel[0:3], pos - self.d.xpos[b])

    def _speed(self, p, part):
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.body_id[p][part], vel, 0)
        return _norm(vel[3:6])

    def _grab(self, p, hand, target, pos):
        m, d = self.m, self.d
        i = self.eq_id["grip_p%d_%s_%s" % (p, hand, target)]
        hb = self.body_id[p][hand]
        a1 = _to_body(d.xmat[hb], pos - d.xpos[hb])
        if target == "world":
            a2 = pos
        else:
            tb = self.body_id[1 - p][target]
            a2 = _to_body(d.xmat[tb], pos - d.xpos[tb])
        m.eq_data[i][0:3] = a1
        m.eq_data[i][3:6] = a2
        d.eq_active[i] = 1
        self.grips[p][hand] = target

    def _release(self, p, hand):
        target = self.grips[p][hand]
        self.d.eq_active[self.eq_id["grip_p%d_%s_%s" % (p, hand, target)]] = 0
        self.grips[p][hand] = None

    def _finish(self, winner, reason):
        self.over = True
        self.end_reason = reason
        if reason == "time":
            winner = None if abs(self.points[0] - self.points[1]) < 1e-6 else int(self.points[1] > self.points[0])
        self.winner = winner

    # ---- reading the state ----------------------------------------------------------------------
    def poses(self):
        """(2, n_parts, 7): position and quaternion of every body part, in mod order."""
        out = np.zeros((2, len(self.body_names), 7))
        for p in range(2):
            for k, n in enumerate(self.body_names):
                b = self.body_id[p][n]
                out[p, k, :3] = self.d.xpos[b]
                out[p, k, 3:] = self.d.xquat[b]
        return np.round(out, 4).tolist()

    def health(self):
        """Health left for each chicken: the starting health minus the damage it has taken.
        With health off (0), this is None."""
        h = self.rules.get("health", 0)
        if not h:
            return None
        return [max(0.0, h - self.points[1 - p]) for p in range(2)]

    def result(self):
        return {"over": self.over, "winner": self.winner, "reason": self.end_reason,
                "points": [round(x, 1) for x in self.points], "health": self.health(), "frame": self.frame,
                "dismembered": [sorted(b) for b in self.broken], "fractured": [sorted(f) for f in self.fractured]}

    def part_pos(self, p, part):
        return self.d.xpos[self.body_id[p][part]].copy()

    def facing(self, p):
        """Unit vector of fighter p's forward direction in the floor plane."""
        R = self.d.xmat[self.body_id[p]["groin"]].reshape(3, 3)
        f = R[:, 0].copy()
        f[2] = 0
        return f / (_norm(f) + 1e-9)

    def geoms(self):
        """Every visible geom, for drawing: part, fighter, type, size, local pose, colour."""
        m = self.m
        out = []
        types = {int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere", int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
                 int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid"}
        for g in range(m.ngeom):
            if self.geom_owner[g] < 0 or int(m.geom_type[g]) not in types:
                continue
            out.append({"fighter": int(self.geom_owner[g]), "part": self.geom_part[g],
                        "type": types[int(m.geom_type[g])], "size": m.geom_size[g].round(4).tolist(),
                        "pos": m.geom_pos[g].round(4).tolist(), "quat": m.geom_quat[g].round(5).tolist(),
                        "rgba": m.geom_rgba[g].round(3).tolist(), "collides": bool(m.geom_contype[g])})
        return out

    # ---- snapshots: undo, ghost previews, replays -------------------------------------------------
    def snapshot(self):
        size = mujoco.mj_stateSize(self.m, mujoco.mjtState.mjSTATE_INTEGRATION)
        phys = np.zeros(size)
        mujoco.mj_getState(self.m, self.d, phys, mujoco.mjtState.mjSTATE_INTEGRATION)
        keep = {k: copy.deepcopy(getattr(self, k)) for k in (
            "broken", "fractured", "states", "hold_target", "grips", "points", "injury", "frame", "dq_count", "touching",
            "over", "winner", "end_reason", "turn", "history")}
        keep["eq_data"] = self.m.eq_data.copy()
        keep["phys"] = phys
        return keep

    def restore(self, snap):
        need_rebuild = [set(b) for b in snap["broken"]] != self.broken
        for k, v in snap.items():
            if k not in ("phys", "eq_data"):
                setattr(self, k, copy.deepcopy(v))
        if need_rebuild:
            self._build()
        self.m.eq_data[:] = snap["eq_data"]
        mujoco.mj_setState(self.m, self.d, snap["phys"], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.m, self.d)
        self._apply_controls()

    def ghost(self, p, states):
        """Where fighter p would be after this turn with these controls, if the opponent kept
        its current controls. Returns one pose list per frame; the match is left unchanged."""
        snap = self.snapshot()
        try:
            self.set_controls(p, states)
            out = []
            for _ in range(min(self.rules["turnframes"], self.rules["matchframes"] - self.frame)):
                out.append(self.step_frame()["poses"][p])
                if self.over:
                    break
            return out
        finally:
            self.restore(snap)


def replay(mod, history):
    """Re-simulate a bout from its stored controls. Yields every frame."""
    match = Match(copy.deepcopy(mod))
    for controls in history:
        for f in match.play_turn(controls):
            yield match, f
