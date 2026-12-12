"""Golden tests for the observation, version 2. If one of these strings has to change, that is version 3."""
import copy

import numpy as np

from cockpit.game.obs import BODIES, observe, own_frame
from cockpit.game.ring import Ring
from tests.conftest import spec_state

SPEC_EXAMPLE = """COCKPIT 2 | you RED | turn 3/10
health you 1480 opp 665
you height 0.62 vel +0.10 -0.02 -0.30
you head +0.24 +0.00 +0.81 chest +0.12 +0.00 +0.48 l_hand +0.14 +0.83 +0.50 r_hand +0.14 -0.83 +0.50 l_foot +0.18 +0.20 -0.86 r_foot +0.18 -0.20 -0.86
opp groin +1.48 +0.00 +0.00 vel -0.05 +0.00 -0.10
opp head +1.24 +0.00 +0.81 chest +1.36 +0.00 +0.48 l_hand +1.34 -0.83 +0.50 r_hand +1.34 +0.83 +0.50 l_foot +1.30 -0.20 -0.86 r_foot +1.30 +0.20 -0.86
you broken none lost none grips r_hand:chest
opp broken r_knee lost l_hand
joints 33333333333333333333333311
move """

BLUE_VIEW = """COCKPIT 2 | you BLUE | turn 10/10
health you 665 opp 1480
you height 0.62 vel +0.05 +0.00 -0.10
you head +0.24 +0.00 +0.81 chest +0.12 +0.00 +0.48 l_hand +0.14 +0.83 +0.50 r_hand +0.14 -0.83 +0.50 l_foot +0.18 +0.20 -0.86 r_foot +0.18 -0.20 -0.86
opp groin +1.48 +0.00 +0.00 vel -0.10 +0.02 -0.30
opp head +1.24 +0.00 +0.81 chest +1.36 +0.00 +0.48 l_hand +1.34 -0.83 +0.50 r_hand +1.34 +0.83 +0.50 l_foot +1.30 -0.20 -0.86 r_foot +1.30 +0.20 -0.86
you broken r_knee lost l_hand grips none
opp broken none lost none
joints 12341234123412341234123412
move """


def test_spec_example_is_reproduced_exactly():
    assert observe(spec_state(), 0, 3) == SPEC_EXAMPLE


def test_blue_sees_the_mirror_image():
    s = spec_state()
    s.joints[1] = "12341234123412341234123412"
    assert observe(s, 1, 10) == BLUE_VIEW


def test_ends_with_move_and_has_ten_lines():
    o = observe(spec_state(), 0, 1)
    assert o.endswith("\nmove ") and len(o.split("\n")) == 10


def test_negative_zero_is_printed_as_positive_zero():
    s = spec_state()
    s.vel[0, 0] = [-0.001, 0.004, -0.004]
    assert "vel +0.00 +0.00 +0.00" in observe(s, 0, 1).split("\n")[2]


def test_own_frame_is_forward_left_up_of_the_groin():
    rng = np.random.default_rng(0)
    s = spec_state()
    s.pos = rng.normal(size=(2, len(BODIES), 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    s.rot[1] = q                                            # columns: forward, left, up
    rel = s.pos - s.pos[1, 0]
    want = np.stack([rel @ q[:, 0], rel @ q[:, 1], rel @ q[:, 2]], axis=-1)
    assert np.allclose(own_frame(s, 1), want)


def test_the_observation_has_no_memory():
    """The same state gives the same text, whatever was observed before, and observing changes nothing."""
    s = spec_state()
    before = copy.deepcopy(s)
    first = observe(s, 0, 3)
    observe(s, 1, 7)
    assert observe(s, 0, 3) == first
    assert all(np.array_equal(getattr(s, k), getattr(before, k)) for k in ("pos", "vel", "rot", "health", "damage"))
    assert (s.joints, s.broken, s.lost, s.grips) == (before.joints, before.broken, before.lost, before.grips)


def test_both_corners_read_the_same_text_at_the_start(ring):
    """The start is mirrored, so red and blue see the same numbers: one policy serves both corners."""
    s = ring.reset("standard")
    red, blue = observe(s, 0, 1), observe(s, 1, 1)
    assert red.replace("you RED", "you X") == blue.replace("you BLUE", "you X")
    assert "opp groin +0.95 +0.00 +0.00" in red and "health you 4000 opp 4000" in red


def test_two_rings_in_the_same_state_give_the_same_text():
    moves = ["1" * 26, "2" * 26]
    texts = []
    for _ in range(2):
        r = Ring()
        r.reset("close")
        state, _ = r.step(*moves)
        texts.append((observe(state, 0, 2), observe(state, 1, 2)))
    assert texts[0] == texts[1]
