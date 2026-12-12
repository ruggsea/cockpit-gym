"""Is the game exact, does this machine match the ladder, and how fast is it?
(`cockpit game check`, `cockpit game exact`, `cockpit game bench`)

Exact means: the same moves give the same fight, bit for bit. A ring writes a fingerprint after every turn
(ring.fingerprint: sha256 over the full physics state, the points, the frame, the broken and torn-off
joints), so two fights are the same only if every one of those numbers is the same after every turn.

`exactness` plays a fixed list of fights (random moves on the three openings, plus stored fights that end in
knockouts and tear parts off) on a new ring each, and compares that with the same fights

    a  again in this process, each on a new ring
    b  in a newly started process
    c  on a pool of worker processes, side by side
    d  on one ring that has played `history` other fights before
    e  played again from their records after a trip through JSON (what the referee replay does)

It then checks itself: a fight with one digit of one move changed must NOT come out the same. Results saved
on one machine (`--save`) can be compared on another (`--reference`): that is the test across machines.

`machine_check` is the short form of that test for everybody: it plays 50 fixed fights and compares them with
the fingerprints stored in data/ladder_physics.json, which were made on Linux x86-64, where the ladder runs.
"""
import json
import multiprocessing
import os
import random
import subprocess
import sys
import time

from .. import OPENINGS
from ..moves import N
from .bout import resimulate, verify
from .pool import make_pool
from .ring import Ring, engine_name, platform_name

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
KO_FIGHTS = os.path.join(DATA, "ko_fights.json")
LADDER_PHYSICS = os.path.join(DATA, "ladder_physics.json")
CHECK_FIGHTS = (35, 15)             # fights of random moves, stored fights with knockouts and torn-off parts


def random_moves(seed, turns=10):
    rng = random.Random(seed)
    return [["".join(str(rng.randint(1, 4)) for _ in range(N)) for _ in range(2)] for _ in range(turns)]


def fight_list(random_fights=200, ko_fights=50):
    """(name, opening, moves) for every fight of the check."""
    openings = list(OPENINGS)
    out = [("random-%d" % s, openings[s % 3], random_moves(s)) for s in range(random_fights)]
    if ko_fights:
        with open(KO_FIGHTS) as f:
            stored = json.load(f)["fights"]
        if len(stored) < ko_fights:
            raise ValueError("%s holds %d fights, %d asked for" % (KO_FIGHTS, len(stored), ko_fights))
        out += [("ko-%d" % i, x["opening"], x["moves"]) for i, x in enumerate(stored[:ko_fights])]
    return out


def play(ring, fight):
    """The fight's record without names: opening, turns (moves, damage, events, fingerprint), result."""
    _, opening, moves = fight
    ring.reset(opening)
    for red, blue in moves:
        if ring.step(red, blue)[1]:
            break
    return ring.result()


def play_new(fight):
    return play(Ring(), fight)


def differences(want, got):
    short, long = sorted((len(want), len(got)))
    return [i for i, (a, b) in enumerate(zip(want, got)) if a != b] + list(range(short, long))


def exactness(random_fights=200, ko_fights=50, workers=4, history=300, reference=None, log=print):
    fights = fight_list(random_fights, ko_fights)
    t0 = time.perf_counter()
    first = [play_new(f) for f in fights]
    seconds = time.perf_counter() - t0
    events = [" ".join(e for t in r["turns"] for e in t["events"]) for r in first]
    out = {"platform": platform_name(), "engine": engine_name(), "fights": len(fights),
           "ended_by_knockout": sum(r["end"] == "knockout" for r in first),
           "with_torn_parts": sum("torn off" in e for e in events), "with_broken_joints": sum("broken" in e for e in events),
           "seconds_first_pass": round(seconds, 2), "cases": {}}

    def case(key, what, got, want=first):
        bad = differences(want, got)
        out["cases"][key] = {"what": what, "compared": len(want), "identical": len(want) - len(bad),
                             "different": [fights[i][0] for i in bad][:20]}
        log("%s  %-58s %d of %d identical" % (key, what, len(want) - len(bad), len(want)))

    case("a", "again in this process, each on a new ring", [play_new(f) for f in fights])
    code = "import json,sys;from cockpit.game import checks as c;" \
           "json.dump([c.play_new(f) for f in c.fight_list(%d,%d)],sys.stdout)" % (random_fights, ko_fights)
    fresh = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)
    case("b", "in a newly started process", fresh)
    pool = make_pool(rings=workers)
    try:
        case("c", "on a pool of %d worker processes" % workers, pool.map(play, fights))
    finally:
        pool.close()
    n = min(len(fights), 60)
    sample, want = fights[:n // 2] + fights[-(n - n // 2):], first[:n // 2] + first[-(n - n // 2):]
    ring = Ring()
    for i in range(history):
        play(ring, ("filler", list(OPENINGS)[i % 3], random_moves(10_000 + i)))
    case("d", "on one ring that played %d other fights before" % history, [play(ring, f) for f in sample], want)
    stored = json.loads(json.dumps(first))
    replayed = [verify(rec, resimulate(ring, rec)) for rec in stored]
    out["cases"]["e"] = {"what": "played again from the record (after a trip through JSON)", "compared": len(stored),
                         "identical": sum(replayed), "different": [f[0] for f, ok in zip(fights, replayed) if not ok][:20]}
    log("e  %-58s %d of %d identical" % (out["cases"]["e"]["what"], sum(replayed), len(stored)))
    # the check checks itself: one digit of one move changed must give another fight, and verify must say so
    caught = 0
    for fight, rec in zip(sample, want):
        moves = [list(pair) for pair in fight[2]]
        digit = moves[0][0][14]
        moves[0][0] = moves[0][0][:14] + str(int(digit) % 4 + 1) + moves[0][0][15:]
        changed = play_new((fight[0], fight[1], moves))
        caught += changed != rec and not verify(rec, changed)
    out["changed_moves"] = {"fights": len(sample), "caught": caught}
    log("self-check: %d of %d fights with one digit changed came out different" % (caught, len(sample)))
    if reference:
        case("x", "against the reference from %s (%s)" % (reference["platform"], reference["engine"]), first,
             reference["results"])
    out["ok"] = all(c["identical"] == c["compared"] for k, c in out["cases"].items() if k != "x") and caught == len(sample)
    out["results"] = first
    return out


# ---- does this machine match the ladder? ------------------------------------------------------------------
def _short(result):
    """What the reference keeps of a fight: 16 hex digits of the fingerprint after every turn, and how it ended."""
    return {"turns": [t["fingerprint"][:16] for t in result["turns"]], "winner": result["winner"], "end": result["end"]}


def ladder_reference():
    """The 50 fights as this machine plays them, in the form stored in data/ladder_physics.json."""
    fights = fight_list(*CHECK_FIGHTS)
    return {"platform": platform_name(), "engine": engine_name(),
            "fights": {f[0]: _short(play_new(f)) for f in fights}}


def machine_check(reference=None):
    """Play the 50 fights and compare them with the ladder's. Returns platform, engine, how many fights are
    the same, and for each fight that differs the first turn that differs and whether the winner is the same.
    A machine on another engine version is not compared at all (`same_engine` False)."""
    if reference is None:
        with open(LADDER_PHYSICS) as f:
            reference = json.load(f)
    out = {"platform": platform_name(), "engine": engine_name(), "ladder_platform": reference["platform"],
           "ladder_engine": reference["engine"], "same_engine": reference["engine"] == engine_name(),
           "fights": len(reference["fights"]), "identical": 0, "different": []}
    if not out["same_engine"]:
        return out
    mine = ladder_reference()["fights"]
    for name, want in reference["fights"].items():
        got = mine[name]
        if got == want:
            out["identical"] += 1
        else:
            first = next((i + 1 for i, (a, b) in enumerate(zip(want["turns"], got["turns"])) if a != b),
                         min(len(want["turns"]), len(got["turns"])) + 1)
            out["different"].append({"fight": name, "first_turn": first, "same_winner": got["winner"] == want["winner"]})
    return out


def machine_check_line(res):
    if not res["same_engine"]:
        return ("this machine runs %s, the ladder runs %s: not compared. Install the pinned engine "
                "(uv pip install -e .)" % (res["engine"], res["ladder_engine"]))
    if not res["different"]:
        return "this machine matches the ladder's physics: %d of %d" % (res["identical"], res["fights"])
    d = res["different"]
    return ("this machine (%s) does NOT match the ladder's physics (%s): %d of %d fights differ, the earliest from "
            "turn %d; %d of the %d still have the same winner" % (
                res["platform"], res["ladder_platform"], len(d), res["fights"], min(x["first_turn"] for x in d),
                sum(x["same_winner"] for x in d), len(d)))


# ---- speed ------------------------------------------------------------------------------------------------
def _bench_worker(seeds):
    ring = Ring()
    t0 = time.perf_counter()
    for s in seeds:
        play(ring, ("bench", list(OPENINGS)[s % 3], random_moves(s)))
    return time.perf_counter() - t0


def bench(processes=(1, 8), fights_each=20, log=print):
    """Fights per second with random-move fighters, for each number of worker processes."""
    rows = []
    for n in processes:
        with multiprocessing.get_context("spawn").Pool(n) as pool:
            pool.map(_bench_worker, [[0, 1, 2]] * n, chunksize=1)             # start the workers, build the models
            t0 = time.perf_counter()
            busy = pool.map(_bench_worker, [list(range(100 + i * fights_each, 100 + (i + 1) * fights_each))
                                            for i in range(n)], chunksize=1)
            wall = time.perf_counter() - t0
        rows.append({"processes": n, "fights": n * fights_each, "seconds": round(wall, 2),
                     "fights_per_second": round(n * fights_each / wall, 1),
                     "core_seconds_per_fight": round(sum(busy) / (n * fights_each), 4)})
        log("%3d processes: %5d fights in %6.2f s = %6.1f fights per second (%.3f core-seconds per fight)" % (
            n, n * fights_each, wall, rows[-1]["fights_per_second"], rows[-1]["core_seconds_per_fight"]))
    return rows


def split(fights=10):
    """Where the time of one fight goes: physics (mj_step), reading the state and writing the observation
    for both fighters, the fingerprints, and the rest (rules code, copying the model at the start)."""
    import cProfile
    import pstats

    from .obs import observe
    ring = Ring()
    play(ring, ("warm", "standard", random_moves(0)))
    pr = cProfile.Profile()
    pr.enable()
    for s in range(fights):
        state, done, moves, turn = ring.reset("standard"), False, random_moves(s), 0
        while not done:
            observe(state, 0, turn + 1), observe(state, 1, turn + 1)
            state, done = ring.step(*moves[turn])
            turn += 1
    pr.disable()
    st = pstats.Stats(pr)
    part = lambda *names: sum(v[3] if k[2] in ("read_state", "observe", "fingerprint") else v[2]
                              for k, v in st.stats.items() if any(n in k[2] for n in names))
    physics, seen, prints = part("mj_step"), part("read_state", "observe"), part("fingerprint")
    return {"fights": fights, "seconds_per_fight": round(st.total_tt / fights, 4), "physics": round(physics / fights, 4),
            "state_and_observation": round(seen / fights, 4), "fingerprints": round(prints / fights, 4),
            "rules_and_rest": round((st.total_tt - physics - seen - prints) / fights, 4)}
