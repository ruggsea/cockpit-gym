"""Play one fight between two fighters and write its record (schema bout/2)."""
import hashlib
import json
import os
import time
import uuid

from .. import MOVE_SECONDS, OBS_VERSION
from ..moves import START_MOVE, parse_move
from .obs import observe
from .ring import engine_name


def bout_seed(bout_id, corner):
    """A stable seed for seeded fighters, derived from the bout id and the corner (0 red, 1 blue)."""
    return int(hashlib.sha256(("%s|%d" % (bout_id, corner)).encode()).hexdigest()[:8], 16)


def bout_id_for(night, red, blue, opening, seed=None):
    return "%s_%s_vs_%s_%s" % (night, red, blue, opening) + ("" if seed is None else "_s%d" % seed)


FORFEIT_FAULTS = 3       # a fighter whose move call raised or gave no reply in time this often loses the fight


def ask(fighter, obs, move_seconds=MOVE_SECONDS):
    """One move of one fighter: (move or None, seconds, fault). A fault is a call that raised or that gave no
    reply within `move_seconds`; the fight and the night go on either way. A fighter that thinks in a worker
    process (`timed_move`, fighters/processes.py) is abandoned at the limit: its worker is killed and started
    again. A call in this process cannot be interrupted: it is waited for, and counts the same when it was late."""
    timed = getattr(fighter, "timed", True)
    t0 = time.perf_counter()
    try:
        if hasattr(fighter, "timed_move"):
            reply, seconds, fault = fighter.timed_move(obs, move_seconds)
        else:
            reply, fault = fighter.move(obs), None
            seconds = time.perf_counter() - t0 if timed else 0.0
    except Exception as e:                    # noqa: BLE001  a fighter's own error must not stop the other fights
        return None, round(time.perf_counter() - t0, 3), "raised %s: %s" % (type(e).__name__, str(e)[:200])
    if fault is None and seconds > move_seconds:
        fault = "no reply within %g s" % move_seconds
    return (None if fault else parse_move(reply)), round(seconds, 3), fault


def play_bout(ring, red, blue, opening, bout_id="", night=None, move_seconds=MOVE_SECONDS, on_obs=None):
    """A fighter has `slug`, `revision`, `move(obs) -> str` and optionally `start(bout_id, corner)`.

    Fighters with `timed = False` (the house fighters) are not clocked. A turn is `slow` when the reply is not
    a legal move or when the call failed (`fault`: it raised, or gave no reply within `move_seconds`). The
    fighter's joints then stay as they were. A fighter with FORFEIT_FAULTS faults in one fight loses it there
    (`end` is "forfeit"); the record holds the moves that were played, so it replays like any other.
    """
    fighters = [red, blue]
    for corner, f in enumerate(fighters):
        if hasattr(f, "start"):
            f.start(bout_id, corner)
    state = ring.reset(opening)
    joints = [START_MOVE, START_MOVE]
    clock, done, turn, faults = [], False, 0, [0, 0]
    while not done and max(faults) < FORFEIT_FAULTS:
        turn += 1
        seconds, slow, fault = [0.0, 0.0], [False, False], [None, None]
        for p, f in enumerate(fighters):
            obs = observe(state, p, turn)
            if on_obs:
                on_obs(obs, p, turn)
            move, seconds[p], fault[p] = ask(f, obs, move_seconds)
            faults[p] += fault[p] is not None
            if move is None:
                slow[p] = True
            else:
                joints[p] = move
        state, done = ring.step(joints[0], joints[1])
        clock.append({"seconds": seconds, "slow": slow, "fault": fault})
    rec = {"schema": "bout/2", "id": bout_id, "night": night, "obs_version": OBS_VERSION}
    res = ring.result()
    rec.update({"opening": res["opening"], "red": {"slug": red.slug, "revision": red.revision},
                "blue": {"slug": blue.slug, "revision": blue.revision}})
    rec["turns"] = [dict(t, **c) for t, c in zip(res["turns"], clock)]
    rec.update({k: res[k] for k in ("damage_taken", "winner", "passive", "end", "engine", "platform")})
    if not done:                                # the physics did not end the fight: a forfeit did
        rec["end"], rec["winner"] = "forfeit", forfeit_winner(rec["turns"])
    rec.update({"replay": None, "replay_verified": None})
    return rec


NO_FAULT, NOT_SLOW = [None, None], [False, False]      # a result straight from a ring has no clock


def fault_counts(turns):
    return [sum(t.get("fault", NO_FAULT)[p] is not None for t in turns) for p in (0, 1)]


def forfeit_winner(turns):
    """Who wins a fight that ended by forfeit: the fighter that did not reach FORFEIT_FAULTS; nobody if both did."""
    out = [n >= FORFEIT_FAULTS for n in fault_counts(turns)]
    return None if all(out) else (1 if out[0] else 0)


REPLAYED = ("moves", "damage_taken", "events", "fingerprint")      # what a replay must give again, turn by turn


class OtherEngine(ValueError):
    """The record was made with another version of the physics engine: a replay here says nothing about it."""


def resimulate(ring, record):
    """Play the stored moves again. Returns what the ring says about the fight this time (`ring.result()`).
    Refuses a record made with another engine version: fights are only the same within one version."""
    if record["engine"] != engine_name():
        raise OtherEngine("%s was played with %s, this machine runs %s: the replay cannot be compared" % (
            record.get("id") or "the record", record["engine"], engine_name()))
    ring.reset(record["opening"])
    for t in record["turns"]:
        if ring.done:
            break
        ring.step(t["moves"][0], t["moves"][1])
    return ring.result()


def difference(record, replayed):
    """Why a replay did not give the record again, or None when it did.

    Compared exactly, with no tolerance: in every turn the moves, the damage, the events and the fingerprint of
    the full physics state; then how the fight ended, the final damage, the winner and `passive`. The clock
    cannot be replayed, so `slow` and `fault` are checked for what they imply: a slow turn holds the move of the
    turn before, a fault is a slow turn, and a forfeit is exactly the fight in which a fighter reached
    FORFEIT_FAULTS faults at the last stored turn.

    A replay holds on the platform the fight was played on (`record["platform"]`); Linux x86-64 machines agree
    with each other, a Mac does not agree with them (README.md)."""
    turns = lambda r: [{k: t[k] for k in REPLAYED} for t in r["turns"]]
    if turns(record) != turns(replayed):
        return "the turns differ"
    held = [START_MOVE, START_MOVE]
    for n, t in enumerate(record["turns"], 1):
        for p in (0, 1):
            slow = t.get("slow", NOT_SLOW)[p]
            if t.get("fault", NO_FAULT)[p] is not None and not slow:
                return "turn %d: a fault that is not marked slow" % n
            if slow and t["moves"][p] != held[p]:
                return "turn %d: marked slow, but the move is not the one held before" % n
        held = t["moves"]
    if any(record[k] != replayed[k] for k in ("damage_taken", "passive")):
        return "the final damage differs"
    early = max(fault_counts(record["turns"][:-1])) >= FORFEIT_FAULTS
    if replayed["end"] is None:                 # the physics did not end the fight within the stored turns
        if record["end"] != "forfeit" or early or max(fault_counts(record["turns"])) < FORFEIT_FAULTS:
            return "the fight is not over after the stored turns"
        return None if record["winner"] == forfeit_winner(record["turns"]) else "the winner of the forfeit differs"
    if early:
        return "the fight went on after a forfeit"
    if record["end"] != replayed["end"] or record["winner"] != replayed["winner"]:
        return "the ending differs"
    return None


def verify(record, replayed):
    """True when a replay gave the record again (`difference` says what is compared)."""
    return difference(record, replayed) is None


def write_json(path, obj, indent=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.%s.tmp" % (path, uuid.uuid4().hex)     # unique: two containers may write the same file at once
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)
