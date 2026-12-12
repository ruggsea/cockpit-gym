"""The text a fighter sees each turn. A pure function of the state: no memory of earlier turns.

Fighters are trained on this exact string. Any change to it is a new OBS_VERSION and a new weight class
revision; tests/test_obs.py holds golden strings that must not change.

    COCKPIT 2 | you RED | turn 3/10
    health you 3520 opp 2100
    you height 0.95 vel +0.10 -0.02 -0.30
    you head +0.24 +0.00 +0.81 chest ... l_hand ... r_hand ... l_foot ... r_foot ...
    opp groin +0.93 +0.00 +0.01 vel -0.05 +0.00 -0.10
    opp head ... chest ... l_hand ... r_hand ... l_foot ... r_foot ...
    you broken none lost none grips none
    opp broken r_knee lost l_hand
    joints 33333333333333333333333311
    move

Positions are in metres, measured from the fighter's own groin as (forward, left, up) in the groin's own
frame: at the start of a fight red and blue read the same text except for the first line. `broken` lists
joints that can no longer be driven,
`lost` parts that were torn off (their positions are still given: where the part lies), `grips` what
each closed wing tip holds. The reply is the 26 digits after "move ".
"""
from .. import N_TURNS, OBS_VERSION
from .mods import BODY

BODIES = [entry[0] for entry in BODY]                                 # order of State.pos
GROIN = BODIES.index("groin")
PARTS = ["head", "chest", "l_hand", "r_hand", "l_foot", "r_foot"]     # fixed order in the observation
CORNER_NAMES = ["RED", "BLUE"]


def _in_frame(v, rot):
    """v @ rot, written as plain multiplications and additions: numpy's `@` goes to a BLAS library whose last
    bit depends on the CPU, and the text of an observation must not."""
    return v[..., 0:1] * rot[0] + v[..., 1:2] * rot[1] + v[..., 2:3] * rot[2]


def own_frame(state, me):
    """Positions of all body parts of both fighters, (2, parts, 3), as (forward, left, up) from fighter `me`'s groin."""
    return _in_frame(state.pos - state.pos[me, GROIN], state.rot[me])


def own_velocity(state, me, who):
    """Groin velocity of fighter `who` in fighter `me`'s frame."""
    return _in_frame(state.vel[who, GROIN], state.rot[me])


def _num(x):
    s = "%+.2f" % x
    return "+0.00" if s == "-0.00" else s


def _vec(v):
    return " ".join(_num(x) for x in v)


def _names(items):
    return ",".join(items) or "none"


def observe(state, me, turn):
    """`turn` counts from 1. The string ends with 'move ' and the model continues with its 26 digits."""
    opp = 1 - me
    pos = own_frame(state, me)
    parts = lambda who: " ".join("%s %s" % (b, _vec(pos[who, BODIES.index(b)])) for b in PARTS)
    grips = ",".join("%s:%s" % (hand, target) for hand, target in sorted(state.grips[me].items()) if target) or "none"
    return "\n".join([
        "COCKPIT %d | you %s | turn %d/%d" % (OBS_VERSION, CORNER_NAMES[me], turn, N_TURNS),
        "health you %.0f opp %.0f" % (state.health[me], state.health[opp]),
        "you height %.2f vel %s" % (state.pos[me, GROIN, 2], _vec(own_velocity(state, me, me))),
        "you " + parts(me),
        "opp groin %s vel %s" % (_vec(pos[opp, GROIN]), _vec(own_velocity(state, me, opp))),
        "opp " + parts(opp),
        "you broken %s lost %s grips %s" % (_names(state.broken[me]), _names(state.lost[me]), grips),
        "opp broken %s lost %s" % (_names(state.broken[opp]), _names(state.lost[opp])),
        "joints " + state.joints[me],
        "move ",
    ])
