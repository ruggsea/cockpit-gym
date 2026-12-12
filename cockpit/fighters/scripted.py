"""House fighters and other fighters that need no model."""
import random

from ..game.bout import bout_seed
from ..moves import START_MOVE, N, is_legal


class Standing:
    """All joints hold, grips open, every turn. The rating anchor."""
    slug, revision, timed = "standing", "house", False

    def move(self, obs):
        return START_MOVE


class Random:
    """Uniform random states. The seed comes from the bout id unless one is given."""
    slug, revision, timed = "random", "house", False

    def __init__(self, seed=None):
        self.seed, self.rng = seed, random.Random(seed)

    def start(self, bout_id, corner):
        self.rng = random.Random(bout_seed(bout_id, corner) if self.seed is None else self.seed)

    def move(self, obs):
        return "".join(str(self.rng.randint(1, 4)) for _ in range(N))


class OpenLoop:
    """Plays a fixed list of moves whatever happens (teacher sequences). Holds the last one after the end."""
    revision, timed = "house", False

    def __init__(self, moves, slug="open-loop"):
        assert moves and all(is_legal(m) for m in moves), "open-loop moves must be legal"
        self.moves, self.slug, self.i = list(moves), slug, 0

    def start(self, bout_id, corner):
        self.i = 0

    def move(self, obs):
        m = self.moves[min(self.i, len(self.moves) - 1)]
        self.i += 1
        return m


def house(slug, seed=None):
    if slug == "standing":
        return Standing()
    if slug == "random":
        return Random(seed)
    raise ValueError("no house fighter called %r" % slug)
