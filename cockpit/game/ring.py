"""The ring: one fight at a time, behind four calls.

    ring = Ring()
    state = ring.reset(opening="standard")
    state, done = ring.step(move_red, move_blue)      # each a 26-character string of digits 1-4
    result = ring.result()                            # a fight record without ids and names
    ring.close()

`Ring` plays in this process. `ProcessRing` is the same ring in a worker process of its own, which is how
fights run side by side (pool.py). The game is exact: the same moves give the same fight, bit for bit, in
either kind of ring, in any process, after any number of earlier fights (`cockpit game exact` checks it). That
holds on one platform and one MuJoCo version: a Mac and a Linux machine play fights that differ from the
first turn on, so a record carries `platform` and `engine`, and the replay on the referee machine decides.
"""
import hashlib
import json
import multiprocessing
import platform
from dataclasses import dataclass

import mujoco
import numpy as np

from .. import N_TURNS, OPENINGS
from ..moves import to_actions
from .match import Match
from .mods import load_mod
from .obs import BODIES


@dataclass
class State:
    """What a fighter may know at the start of a turn, as plain arrays and lists."""
    pos: np.ndarray        # (2, parts, 3) body-part positions, world frame, parts in obs.BODIES order
    vel: np.ndarray        # (2, parts, 3) body-part velocities, world frame
    rot: np.ndarray        # (2, 3, 3) groin rotation: the columns are the fighter's forward, left and up
    health: np.ndarray     # (2,) health left
    damage: np.ndarray     # (2,) damage taken = health lost
    joints: list           # two 26-digit strings: the move in force for each fighter
    broken: list           # per fighter: joints that can no longer be driven
    lost: list             # per fighter: body parts that were torn off
    grips: list            # per fighter: {"l_hand": what it holds or None, "r_hand": ...}
    frame: int = 0


def platform_name():
    return "%s-%s" % (platform.system(), platform.machine())


def engine_name():
    return "mujoco " + mujoco.__version__


def fingerprint(match):
    """sha256 over everything that decides how the fight goes on: the full physics state as 64-bit numbers,
    the points, the frame, the broken and the torn-off joints. Equal fingerprints after every turn mean the
    same fight, bit for bit."""
    phys = np.zeros(mujoco.mj_stateSize(match.m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(match.m, match.d, phys, mujoco.mjtState.mjSTATE_INTEGRATION)
    h = hashlib.sha256(phys.tobytes())
    h.update(np.array(match.points, dtype=np.float64).tobytes())
    h.update(json.dumps([match.frame, [sorted(b) for b in match.broken], [sorted(f) for f in match.fractured],
                         match.over, match.winner]).encode())
    return h.hexdigest()


def score_bout(damage_taken):
    """The fighter that took less damage (has more health left) wins. 0 = red, 1 = blue, None = draw.
    A knocked-out fighter has taken all of its health, so a knockout is the same rule."""
    if damage_taken[0] < damage_taken[1]:
        return 0
    if damage_taken[1] < damage_taken[0]:
        return 1
    return None


def read_state(match):
    m, d = match.m, match.d
    ids = [[match.body_id[p][n] for n in BODIES] for p in range(2)]
    vel, one = np.zeros((2, len(BODIES), 3)), np.zeros(6)
    for p in range(2):
        for k, b in enumerate(ids[p]):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, one, 0)
            vel[p, k] = one[3:6]
    health = np.array(match.health(), dtype=float)
    return State(pos=np.array([d.xpos[ids[p]] for p in range(2)]), vel=vel,
                 rot=np.array([d.xmat[ids[p][0]].reshape(3, 3) for p in range(2)]),
                 health=health, damage=match.rules["health"] - health,
                 joints=["".join(str(s) for s in match.states[p]) for p in range(2)],
                 broken=[sorted(match.fractured[p]) for p in range(2)],
                 lost=[sorted(match.jt[j]["body"] for j in match.broken[p]) for p in range(2)],
                 grips=[dict(match.grips[p]) for p in range(2)], frame=match.frame)


def _events(frames):
    """What a turn's frames say beyond the damage: broken joints, torn-off parts, knockouts."""
    out, corner = [], ("red", "blue")
    for f in frames:
        for e in f["events"]:
            if e["type"] == "fracture":
                out.append("%s %s broken" % (corner[e["victim"]], e["joint"]))
            elif e["type"] == "dismember":
                out.append("%s %s torn off" % (corner[e["victim"]], e["part"]))
            elif e["type"] == "ko":
                out += ["%s knocked out" % corner[p] for p in e["fighters"]]
    return out


class Ring:
    def __init__(self, record=False):
        self.record = record                                # keep every frame of every fight, for frames.write
        self.recorded = []
        self.matches = {}                                   # one match per opening, built at its first fight
        self.opening, self.turns, self.state, self.done = None, [], None, True

    def reset(self, opening="standard"):
        if opening not in OPENINGS:
            raise ValueError("unknown opening %r, expected one of %s" % (opening, sorted(OPENINGS)))
        if opening in self.matches:
            self.matches[opening].reset()
        else:
            self.matches[opening] = Match(load_mod(overrides={"engage_distance": OPENINGS[opening]}))
        self.matches[opening].keep_poses = self.record
        self.opening, self.turns, self.done = opening, [], False
        self.recorded = ([{"frame": 0, "poses": self.matches[opening].poses(), "events": [], "points": [0.0, 0.0]}]
                         if self.record else [])
        self.state = read_state(self.matches[opening])
        return self.state

    def step(self, move_red, move_blue):
        if self.done:
            raise RuntimeError("the fight is over or was never started: call reset() first")
        match = self.matches[self.opening]
        frames = match.play_turn([to_actions(move_red), to_actions(move_blue)])      # raises on an illegal move
        if self.record:
            self.recorded.extend(frames)
        self.state = read_state(match)
        self.turns.append({"moves": [move_red, move_blue], "damage_taken": [float(x) for x in self.state.damage],
                           "events": _events(frames), "fingerprint": fingerprint(match)})
        self.done = match.over or len(self.turns) >= N_TURNS
        return self.state, self.done

    def result(self):
        """`damage_taken` in each turn is the running total after that turn."""
        damage = [float(x) for x in self.state.damage]
        match = self.matches[self.opening]
        return {"opening": self.opening, "turns": [dict(t) for t in self.turns], "damage_taken": damage,
                "winner": score_bout(damage), "passive": sum(damage) == 0,
                "end": {"KO": "knockout"}.get(match.end_reason, match.end_reason) if match.over else None,
                "engine": engine_name(), "platform": platform_name()}

    def close(self):
        self.matches = {}


def _serve(conn):
    """The worker process of a ProcessRing: a Ring, asked over a pipe. An error travels back and is raised there."""
    ring = Ring()
    while True:
        name, args = conn.recv()
        if name == "close":
            return
        try:
            conn.send((True, getattr(ring, name)(*args)))
        except Exception as e:      # noqa: BLE001  not handled here: sent to the caller, which raises it
            conn.send((False, e))


class ProcessRing:
    """A Ring in a worker process of its own. Same calls, same fights; the process starts at the first reset."""

    def __init__(self):
        self.process, self.conn = None, None
        self.opening, self.state, self.done = None, None, True

    def _call(self, name, *args):
        if self.process is None:
            spawn = multiprocessing.get_context("spawn")        # a forked copy of a process with threads can hang
            self.conn, theirs = spawn.Pipe()
            self.process = spawn.Process(target=_serve, args=(theirs,), daemon=True)
            self.process.start()
            theirs.close()
        self.conn.send((name, args))
        ok, out = self.conn.recv()                              # EOFError here means the worker died
        if not ok:
            raise out
        return out

    def reset(self, opening="standard"):
        self.state = self._call("reset", opening)
        self.opening, self.done = opening, False
        return self.state

    def step(self, move_red, move_blue):
        if self.done:
            raise RuntimeError("the fight is over or was never started: call reset() first")
        self.state, self.done = self._call("step", move_red, move_blue)
        return self.state, self.done

    def result(self):
        return self._call("result")

    def close(self):
        if self.process is not None:
            self.conn.send(("close", ()))
            self.process.join()
            self.conn.close()
            self.process = None
