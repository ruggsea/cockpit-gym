"""The opponents of the browser game (`cockpit play`): hold, random, and a computer that searches.

They read the match itself. The fighters of the ladder (cockpit/fighters) read the observation text instead.
"""
import random

from .mods import CONTROLS, GRIPS, JOINTS

HOLD_ALL = [3] * len(JOINTS) + [1] * len(GRIPS)


class Fighter:
    name = "fighter"
    def move(self, match, p):
        raise NotImplementedError


class Hold(Fighter):
    name = "hold"

    def move(self, match, p):
        return list(HOLD_ALL)


class Random(Fighter):
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def move(self, match, p):
        return [self.rng.randint(1, 4) for _ in CONTROLS]


class SearchCPU(Fighter):
    """The built-in computer opponent. It tries candidate moves on a copy of the match (the same
    look-ahead a human gets from the ghost) and keeps the one with the best points margin,
    with a penalty for ending the turn lying down."""
    name = "cpu"

    # attack shapes the search starts from: name -> {control: state}
    SHAPES = {
        "r_kick": {"r_hip": 1, "r_knee": 2, "abs": 2}, "l_kick": {"l_hip": 1, "l_knee": 2, "abs": 2},
        "r_swing": {"r_pec": 1, "chest": 2, "r_shoulder": 2}, "l_swing": {"l_pec": 1, "chest": 1, "l_shoulder": 2},
        "headbutt": {"abs": 1, "neck": 1, "lumbar": 3}, "lunge": {"r_hip": 1, "l_hip": 2, "abs": 1, "l_ankle": 1},
        "double_swing": {"r_pec": 1, "l_pec": 1, "r_elbow": 2, "l_elbow": 2},
        "grab": {"r_pec": 1, "l_pec": 1, "r_grip": 3, "l_grip": 3},
        "r_roundhouse": {"r_hip": 1, "r_glute": 2, "r_hip_twist": 2, "r_knee": 2},
        "l_roundhouse": {"l_hip": 1, "l_glute": 2, "l_hip_twist": 2, "l_knee": 2},
    }

    def __init__(self, seed=0, candidates=32, keep_standing=60.0):
        self.rng = random.Random(seed)
        self.n = candidates
        self.keep_standing = keep_standing

    def _candidate(self, current):
        s = list(current)
        if self.rng.random() < 0.6:
            for c, v in self.rng.choice(list(self.SHAPES.values())).items():
                s[CONTROLS.index(c)] = v
            k = self.rng.randint(0, 3)
        else:
            k = self.rng.randint(1, 8)
        for i in self.rng.sample(range(len(CONTROLS)), k):
            s[i] = self.rng.randint(1, 4)
        return s

    def move(self, match, p):
        snap = match.snapshot()
        opp = list(match.states[1 - p])
        best, best_score = list(match.states[p]), None
        cands = [list(match.states[p]), list(HOLD_ALL)] + [self._candidate(match.states[p]) for _ in range(self.n)]
        for c in cands:
            try:
                match.play_turn([c, opp] if p == 0 else [opp, c])
                margin = match.points[p] - match.points[1 - p]
                upright = float(match.part_pos(p, "head")[2])
                score = margin + self.keep_standing * upright
                if match.over and match.winner == 1 - p:
                    score -= 1e6
                if best_score is None or score > best_score:
                    best, best_score = c, score
            finally:
                match.restore(snap)
        return best


def make_fighter(spec, seed=0):
    if spec == "hold":
        return Hold()
    if spec == "random":
        return Random(seed)
    if spec == "cpu":
        return SearchCPU(seed)
    raise ValueError("fighter must be hold, random or cpu")
