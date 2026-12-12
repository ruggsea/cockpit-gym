import numpy as np
import pytest

from cockpit.game.obs import BODIES
from cockpit.game.ring import Ring, State
from cockpit.moves import START_MOVE


@pytest.fixture
def ring():
    """The game itself, in this process. Nothing stands in for it: a fight takes about a tenth of a second."""
    return Ring()


def spec_state():
    """The state behind the example observation in docs/rules.md (red's view, turn 3)."""
    own = {"head": (0.24, 0.0, 0.81), "chest": (0.12, 0.0, 0.48), "l_hand": (0.14, 0.83, 0.50), "r_hand": (0.14, -0.83, 0.50),
           "l_foot": (0.18, 0.20, -0.86), "r_foot": (0.18, -0.20, -0.86)}       # (forward, left, up) from the groin
    rot = np.array([np.eye(3), np.diag([-1.0, -1.0, 1.0])])                    # red faces +x, blue faces -x
    pos = np.zeros((2, len(BODIES), 3))
    groin = [np.array([0.0, 0.0, 0.62]), np.array([1.48, 0.0, 0.62])]
    for p in range(2):
        pos[p] = groin[p]
        for name, offset in own.items():
            pos[p, BODIES.index(name)] = groin[p] + rot[p] @ np.array(offset)
    vel = np.zeros((2, len(BODIES), 3))
    vel[0, 0] = [0.10, -0.02, -0.30]
    vel[1, 0] = [-0.05, 0.0, -0.10]
    health = np.array([1480.0, 665.0])
    return State(pos=pos, vel=vel, rot=rot, health=health, damage=4000.0 - health, joints=[START_MOVE, START_MOVE],
                 broken=[[], ["r_knee"]], lost=[[], ["l_hand"]], grips=[{"l_hand": None, "r_hand": "chest"}, {"l_hand": None, "r_hand": None}],
                 frame=100)
