"""The default mod: the chicken body, its joints, and the match rules.

A mod is a plain dict (or a JSON file with the same keys) so that the design can be changed without
touching code. Coordinates are absolute, for one fighter standing at the origin, in metres:
x is forward, y is the fighter's left, z is up. Every body frame is axis-aligned at its joint anchor.
"""
import copy
import json

# ---- match rules (the "game settings") --------------------------------------
RULES = {
    "matchframes": 500,          # length of the bout in frames
    "turnframes": 50,            # frames simulated after each turn
    "frame_dt": 0.01,            # simulated seconds per frame
    "substeps": 5,               # physics steps per frame
    "engage_distance": 0.95,     # groin-to-groin distance at the start (m)
    "engage_height": 0.0,        # start this far above the floor (m)
    "engage_rotation": 0.0,      # extra yaw for each fighter at the start (degrees)
    "gravity": -9.81,
    "friction": 1.0,
    "self_collision": False,     # can a fighter hit its own body parts
    "damage_scale": 40.0,        # points per (m/s)^2 of impact speed above hit_speed
    "hit_speed": 2.0,            # a part must strike at least this fast (m/s, into the target) to score
    "dismemberment": True,
    "dm_speed": 9.0,             # an impact this fast (m/s) tears the hit part off
    "fracture": True,
    "fracture_speed": 7.0,       # an impact this fast (m/s) breaks the joint above the hit part
    "disqualification": False,   # touching the floor with a part not in dq_safe loses
    "dq_timeout": 0,             # frames of continuous floor contact allowed before a DQ
    "dq_safe": ["r_foot", "l_foot", "r_hand", "l_hand", "r_leg", "l_leg"],
    "ring_radius": 0.0,          # sumo ring: 0 means no ring; otherwise groin outside loses
    "grip": True,
    "turn_time": 60,             # online: seconds a corner has to commit before its controls stay as they are
    "health": 4000.0,            # each chicken's health; a hit takes its damage off; 0 = no health, points only
}

# ---- the chicken ---------------------------------------------------------------------------
# colour roles: feather, accent (player colour), skin (legs, beak), comb, eye, pupil
PALETTE = {
    "feather": [0.96, 0.93, 0.86, 1], "skin": [0.98, 0.70, 0.15, 1], "comb": [0.86, 0.12, 0.12, 1],
    "eye": [1, 1, 1, 1], "pupil": [0.05, 0.05, 0.05, 1],
}
PLAYER_ACCENT = [[0.85, 0.20, 0.15, 1], [0.15, 0.40, 0.90, 1]]
PLAYER_NAMES = ["RED", "BLUE"]

# (name, parent, joint or None, origin, geoms)
#   joint: (name, axis, range_lo, range_hi, strength N m, speed rad/s, label for 1, label for 2)
#   geom:  (kind, params, colour role, collides)
#     sphere: (x, y, z, r)   capsule: (x1, y1, z1, x2, y2, z2, r)
#     box: (x, y, z, hx, hy, hz)   ellipsoid: (x, y, z, rx, ry, rz)
R, L = -1, 1


def _side(s):
    """Right and left halves of the body, mirrored. Axes are flipped on the left so that
    state 1 means the same movement on both sides."""
    p = "r_" if s == R else "l_"
    f = -s   # +1 for the right side's axes, -1 for the left
    y = s
    return [
        (p + "pec", "breast", (p + "pec", (0, 0, f), -1.4, 1.4, 200, 7, "swing forward", "swing back"),
         (0, 0.13 * y, 1.44), [("sphere", (0, 0.20 * y, 1.44, 0.08), "feather", True)]),
        (p + "shoulderball", p + "pec", (p + "shoulder", (f, 0, 0), -1.55, 1.8, 200, 7, "lower", "raise"),
         (0, 0.26 * y, 1.44), []),
        (p + "bicep", p + "shoulderball", (p + "shoulder_twist", (0, 1, 0), -1.2, 1.2, 120, 7, "roll down", "roll up"),
         (0, 0.26 * y, 1.44), [("capsule", (0, 0.30 * y, 1.44, 0, 0.52 * y, 1.44, 0.065), "feather", True),
                               ("ellipsoid", (-0.06, 0.42 * y, 1.41, 0.07, 0.13, 0.02), "feather", False)]),
        (p + "tricep", p + "bicep", (p + "elbow", (0, 0, f), -0.2, 2.4, 150, 9, "bend", "straighten"),
         (0, 0.56 * y, 1.44), [("capsule", (0, 0.59 * y, 1.44, 0, 0.78 * y, 1.44, 0.05), "feather", True),
                               ("ellipsoid", (-0.07, 0.70 * y, 1.41, 0.06, 0.12, 0.018), "accent", False)]),
        (p + "hand", p + "tricep", (p + "wrist", (f, 0, 0), -0.9, 0.9, 50, 8, "flick down", "flick up"),
         (0, 0.81 * y, 1.44), [("sphere", (0, 0.87 * y, 1.44, 0.065), "accent", True)]),
        (p + "butt", "groin", (p + "glute", (f, 0, 0), -1.15, 0.65, 300, 6, "pull in", "spread out"),
         (0, 0.09 * y, 0.92), [("sphere", (0, 0.12 * y, 0.88, 0.09), "feather", True)]),
        (p + "hipball", p + "butt", (p + "hip", (0, -1, 0), -1.05, 2.2, 450, 8, "kick forward", "swing back"),
         (0, 0.13 * y, 0.84), []),
        (p + "thigh", p + "hipball", (p + "hip_twist", (0, 0, f), -0.8, 0.8, 250, 6, "turn in", "turn out"),
         (0, 0.13 * y, 0.84), [("capsule", (0, 0.13 * y, 0.80, 0, 0.13 * y, 0.54, 0.095), "feather", True)]),
        (p + "leg", p + "thigh", (p + "knee", (0, 1, 0), -0.05, 2.4, 350, 9, "bend", "straighten"),
         (0, 0.13 * y, 0.48), [("capsule", (0, 0.13 * y, 0.45, 0, 0.13 * y, 0.13, 0.04), "skin", True)]),
        (p + "foot", p + "leg", (p + "ankle", (0, 1, 0), -0.7, 0.9, 120, 8, "toes down", "toes up"),
         (0, 0.13 * y, 0.09), [("box", (0.05, 0.13 * y, 0.035, 0.13, 0.07, 0.035), "skin", True),
                               ("capsule", (0.17, 0.13 * y, 0.02, 0.27, 0.17 * y, 0.02, 0.018), "skin", False),
                               ("capsule", (0.17, 0.13 * y, 0.02, 0.28, 0.13 * y, 0.02, 0.018), "skin", False),
                               ("capsule", (0.17, 0.13 * y, 0.02, 0.27, 0.09 * y, 0.02, 0.018), "skin", False)]),
    ]


BODY = [
    ("groin", None, None, (0, 0, 0.95),
     [("sphere", (0, 0, 0.95, 0.14), "feather", True),
      # tail fan, decoration only
      ("ellipsoid", (-0.22, 0, 1.18, 0.05, 0.03, 0.20), "accent", False),
      ("ellipsoid", (-0.20, 0.07, 1.14, 0.05, 0.03, 0.18), "accent", False),
      ("ellipsoid", (-0.20, -0.07, 1.14, 0.05, 0.03, 0.18), "accent", False),
      ("ellipsoid", (-0.17, 0, 1.06, 0.05, 0.08, 0.12), "feather", False)]),
    ("stomach", "groin", ("abs", (0, 1, 0), -0.6, 1.0, 300, 5, "crunch forward", "arch back"),
     (0, 0, 1.04), [("sphere", (0, 0, 1.12, 0.16), "feather", True)]),
    ("chest", "stomach", ("lumbar", (1, 0, 0), -0.5, 0.5, 250, 5, "lean right", "lean left"),
     (0, 0, 1.20), [("sphere", (-0.01, 0, 1.30, 0.18), "feather", True)]),
    ("breast", "chest", ("chest", (0, 0, 1), -1.15, 1.15, 250, 5, "twist left", "twist right"),
     (0, 0, 1.38), [("sphere", (0.06, 0, 1.44, 0.15), "accent", True)]),
    ("head", "breast", ("neck", (0, 1, 0), -0.95, 0.95, 60, 6, "nod down", "look up"),
     (0.06, 0, 1.56),
     [("capsule", (0.06, 0, 1.56, 0.09, 0, 1.68, 0.055), "feather", True),
      ("sphere", (0.10, 0, 1.74, 0.11), "feather", True),
      ("sphere", (0.04, 0, 1.85, 0.04), "comb", False), ("sphere", (0.09, 0, 1.87, 0.045), "comb", False),
      ("sphere", (0.14, 0, 1.85, 0.04), "comb", False),
      ("ellipsoid", (0.23, 0, 1.73, 0.06, 0.028, 0.025), "skin", False),
      ("sphere", (0.18, 0, 1.64, 0.03), "comb", False),
      ("sphere", (0.17, 0.06, 1.78, 0.028), "eye", False), ("sphere", (0.17, -0.06, 1.78, 0.028), "eye", False),
      ("sphere", (0.19, 0.065, 1.78, 0.016), "pupil", False),
      ("sphere", (0.19, -0.065, 1.78, 0.016), "pupil", False)]),
] + _side(R) + _side(L)

# The order of controls a fighter sets each turn (24 joints, then the two grips)
JOINTS = ["neck", "chest", "lumbar", "abs", "r_pec", "r_shoulder", "r_elbow", "l_pec", "l_shoulder",
          "l_elbow", "r_wrist", "l_wrist", "r_glute", "l_glute", "r_hip", "l_hip", "r_knee", "l_knee",
          "r_ankle", "l_ankle", "r_hip_twist", "l_hip_twist", "r_shoulder_twist", "l_shoulder_twist"]
GRIPS = ["l_grip", "r_grip"]
CONTROLS = JOINTS + GRIPS
GRIP_HAND = {"l_grip": "l_hand", "r_grip": "r_hand"}

DEFAULT_MOD = {"name": "cockpit_chicken", "rules": RULES, "body": BODY, "palette": PALETTE,
               "accent": PLAYER_ACCENT, "player_names": PLAYER_NAMES}


def load_mod(path=None, overrides=None):
    """The default mod, optionally updated from a JSON file and a dict of rule overrides.
    A JSON mod may replace 'rules' keys, 'palette', 'accent', or the whole 'body' list."""
    mod = copy.deepcopy(DEFAULT_MOD)
    if path:
        with open(path) as f:
            user = json.load(f)
        mod["rules"].update(user.pop("rules", {}))
        mod.update(user)
    if overrides:
        mod["rules"].update(overrides)
    return mod


def joint_table(mod):
    """name -> (body, parent, axis, lo, hi, strength, speed, label1, label2)"""
    out = {}
    for name, parent, joint, origin, geoms in mod["body"]:
        if joint:
            jn, axis, lo, hi, strength, speed, l1, l2 = joint
            out[jn] = dict(body=name, parent=parent, axis=axis, range=(lo, hi), strength=strength,
                           speed=speed, labels=(l1, l2))
    return out


# Rule sets a player can pick before a bout. Each is a set of overrides on RULES.
PRESETS = {
    "classic": {},
    "points": {"health": 0.0},
    "sumo": {"ring_radius": 1.6, "dismemberment": False, "fracture": False, "engage_distance": 0.9},
    "judo": {"disqualification": True, "dismemberment": False, "fracture": False, "grip": True,
             "matchframes": 600, "turnframes": 40},
    "butcher": {"dm_speed": 6.0, "fracture_speed": 4.5},
    "moon": {"gravity": -2.5, "matchframes": 800},
    "blitz": {"matchframes": 300, "turnframes": 20},
}
