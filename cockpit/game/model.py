"""Builds the MuJoCo model of a bout from a mod: floor, two chickens, and the grip constraints.

The model is rebuilt whenever a limb is torn off: the torn-off part becomes a free body of its own.
Body, joint and geom names are stable across rebuilds, so the match can carry its state over.
"""
import math

import numpy as np

COLLIDE_BITS = [1, 2]   # contype of fighter 0 and fighter 1
FLOOR_BIT = 4


def _fmt(v):
    return " ".join("%.6g" % x for x in v)


def body_origins(mod):
    return {name: np.array(origin, float) for name, parent, joint, origin, geoms in mod["body"]}


def fighter_transform(mod, p):
    """World position of fighter p's frame origin, and its yaw in radians."""
    r = mod["rules"]
    d = r["engage_distance"] / 2
    yaw = math.radians(r["engage_rotation"]) + (0 if p == 0 else math.pi)
    return np.array([-d if p == 0 else d, 0.0, r["engage_height"]]), yaw


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])


def rot_z(v, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def _geom_xml(kind, params, origin, rgba, name, contype, conaff):
    o = origin
    common = 'name="%s" rgba="%s" contype="%d" conaffinity="%d"' % (name, _fmt(rgba), contype, conaff)
    if not contype:
        common += ' mass="0" density="0" group="1"'
    if kind == "sphere":
        x, y, z, r = params
        return '<geom type="sphere" pos="%s" size="%g" %s/>' % (_fmt(np.array([x, y, z]) - o), r, common)
    if kind == "capsule":
        a = np.array(params[0:3]) - o
        b = np.array(params[3:6]) - o
        return '<geom type="capsule" fromto="%s %s" size="%g" %s/>' % (_fmt(a), _fmt(b), params[6], common)
    if kind == "box":
        x, y, z, hx, hy, hz = params
        return '<geom type="box" pos="%s" size="%g %g %g" %s/>' % (_fmt(np.array([x, y, z]) - o), hx, hy, hz, common)
    if kind == "ellipsoid":
        x, y, z, rx, ry, rz = params
        return '<geom type="ellipsoid" pos="%s" size="%g %g %g" %s/>' % (
            _fmt(np.array([x, y, z]) - o), rx, ry, rz, common)
    raise ValueError(kind)


def build_xml(mod, broken=(frozenset(), frozenset())):
    """broken[p]: names of fighter p's joints that have been torn apart (dismembered)."""
    r = mod["rules"]
    pal = mod["palette"]
    children = {}
    for entry in mod["body"]:
        children.setdefault(entry[1], []).append(entry)
    origins = body_origins(mod)
    dt = r["frame_dt"] / r["substeps"]
    parts = ['<mujoco model="cockpit">',
             '<compiler angle="radian" autolimits="true"/><statistic extent="4" center="0 0 0.9"/>',
             '<option timestep="%g" gravity="0 0 %g" integrator="implicitfast"/>' % (dt, r["gravity"]),
             '<default><geom density="700" friction="%g 0.02 0.002" solref="0.004 1" material="matte"/>'
             '<joint damping="2" armature="0.02" limited="true" solreflimit="0.02 1"/></default>' % r["friction"],
             '<visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/>'
             '<map znear="0.01" zfar="5000" haze="0.6"/><rgba haze="0.96 0.96 0.95 1" fog="0.96 0.96 0.95 1"/>'
             '<headlight ambient="0.35 0.35 0.35" diffuse="0.25 0.25 0.25" '
             'specular="0 0 0"/></visual>',
             '<asset><texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.91 0.85" '
             'rgb2="0.86 0.84 0.78" width="512" height="512"/>'
             '<material name="grid" texture="grid" texrepeat="200 200" reflectance="0"/>'
             '<material name="matte" specular="0.05" shininess="0.1" reflectance="0"/>'
             '<texture type="skybox" builtin="flat" rgb1="0.97 0.97 0.96" rgb2="0.97 0.97 0.96" '
             'width="512" height="3072"/></asset>',
             '<worldbody>',
             '<light pos="0 -2 5" dir="0 0.3 -1" diffuse="0.5 0.5 0.5" directional="true" castshadow="true"/>',
             '<light pos="0 3 4" dir="0 -0.5 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>',
             '<geom name="floor" type="plane" size="100 100 0.1" material="grid" contype="%d" conaffinity="%d"/>'
             % (FLOOR_BIT, COLLIDE_BITS[0] | COLLIDE_BITS[1])]
    if r["ring_radius"] > 0:
        parts.append('<geom name="ring" type="cylinder" size="%g 0.002" pos="0 0 0.001" rgba="0.8 0.3 0.2 0.25" '
                     'contype="0" conaffinity="0" group="1"/>' % r["ring_radius"])
    parts.append('<camera name="ringside" pos="0 -4.2 1.9" xyaxes="1 0 0 0 0.35 0.94"/>')
    for p in range(2):
        base, yaw = fighter_transform(mod, p)
        contype = COLLIDE_BITS[p]
        conaff = COLLIDE_BITS[1 - p] | FLOOR_BIT | (contype if r["self_collision"] else 0)
        colours = dict(pal)
        colours["accent"] = mod["accent"][p]

        def emit(entry, top):
            name, parent, joint, origin, geoms = entry
            o = origins[name]
            if top:
                wpos = base + rot_z(o, yaw)
                head = '<body name="p%d_%s" pos="%s" quat="%s">' % (p, name, _fmt(wpos), _fmt(yaw_quat(yaw)))
                head += '<freejoint name="p%d_%s_free"/>' % (p, name)
            else:
                rel = o - origins[parent]
                head = '<body name="p%d_%s" pos="%s">' % (p, name, _fmt(rel))
                jn, axis, lo, hi = joint[0], joint[1], joint[2], joint[3]
                head += '<joint name="p%d_%s" type="hinge" axis="%s" range="%g %g"/>' % (p, jn, _fmt(axis), lo, hi)
            out = [head]
            if not geoms:
                # a carrier body: it holds one hinge of a two-axis joint (hip, shoulder) and has no shape
                out.append('<inertial pos="0 0 0" mass="0.05" diaginertia="2e-4 2e-4 2e-4"/>')
            for i, (kind, params, role, collides) in enumerate(geoms):
                out.append(_geom_xml(kind, params, o, colours[role], "p%d_%s_g%d" % (p, name, i),
                                     contype if collides else 0, conaff if collides else 0))
            for child in children.get(name, []):
                if child[2][0] not in broken[p]:
                    out.extend(emit(child, False))
            out.append("</body>")
            return out

        roots = [e for e in mod["body"] if e[1] is None or (e[2] and e[2][0] in broken[p])]
        for e in roots:
            parts.extend(emit(e, True))
    parts.append("</worldbody>")
    # one motor per joint; its gains are switched every turn by the joint state (see match.py)
    parts.append("<actuator>")
    for p in range(2):
        for name, parent, joint, origin, geoms in mod["body"]:
            if joint and joint[0] not in broken[p]:
                parts.append('<general name="p%d_%s" joint="p%d_%s" forcerange="%g %g" gaintype="fixed" '
                             'biastype="affine" gainprm="0" biasprm="0 0 0"/>'
                             % (p, joint[0], p, joint[0], -joint[4], joint[4]))
    parts.append("</actuator>")
    # grips: one inactive ball constraint per hand and possible target, switched on when it grabs
    parts.append("<equality>")
    names = [e[0] for e in mod["body"]]
    for p in range(2):
        for hand in ("l_hand", "r_hand"):
            for target in names + ["world"]:
                b2 = "" if target == "world" else ' body2="p%d_%s"' % (1 - p, target)
                parts.append('<connect name="grip_p%d_%s_%s" body1="p%d_%s"%s anchor="0 0 0" active="false" '
                             'solref="0.01 1"/>' % (p, hand, target, p, hand, b2))
    parts.append("</equality>")
    parts.append("</mujoco>")
    return "\n".join(parts)
