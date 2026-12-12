"""The teacher: search for good move sequences with the simulator (there are no human demonstrations).

A candidate is a full sequence of 10 moves played open-loop. Its value against a fixed opponent on a fixed
opening is opp_damage_taken - own_damage_taken at the end of the bout. The search is the cross-entropy
method over per-turn, per-control categorical distributions, starting biased towards hold. Every evaluation is a whole fight.

The candidates of one generation are independent, so `search` hands them to a pool of rings
(`cockpit.game.pool`) in one call. The result does not depend on the number of rings.
"""
import hashlib
import os
import statistics

import numpy as np

from .. import N_TURNS
from ..game.bout import play_bout, read_json, write_json
from ..game.pool import as_pool
from ..moves import START_MOVE, N
from .scripted import OpenLoop, Random, Standing

POPULATION, ELITE, GENERATIONS = 64, 8, 12
HOLD_BIAS = 0.7             # starting probability of the start state (hold for joints, open for grips)
SMOOTHING = 0.7             # share of the elite frequencies in each update
FLOOR = 0.02                # no state's probability drops below this, so the search never freezes


def make_opponents(spec):
    """'standing' | 'random:3' | 'random:0,1,2' | 'teacher:<file>' -> list of zero-argument fighter factories.
    Join several with '+', e.g. 'standing+random:10,11,12,13': the search then scores the mean over all of them."""
    if "+" in spec:
        return [make for part in spec.split("+") for make in make_opponents(part)]
    kind, _, arg = spec.partition(":")
    if kind == "standing":
        return [Standing]
    if kind == "random":
        return [(lambda s=int(s): Random(seed=s)) for s in (arg or "0").split(",")]
    if kind == "teacher":
        moves = read_json(arg)["best"][0]["moves"]
        return [lambda: OpenLoop(moves, slug="teacher")]
    raise ValueError("unknown opponent %r" % spec)


def one_bout(ring, moves, make_opponent, opening, corner):
    """One bout of an open-loop sequence against one opponent. Returns (damage own, damage opp, passive)."""
    me, other = OpenLoop(moves, slug="teacher"), make_opponent()
    red, blue = (me, other) if corner == 0 else (other, me)
    rec = play_bout(ring, red, blue, opening, "teacher")
    return rec["damage_taken"][corner], rec["damage_taken"][1 - corner], rec["passive"]


def mean_value(bouts):
    """(value, [damage own, damage opp], passive) from the `one_bout` results of one sequence, in opponent order."""
    own, opp = [b[0] for b in bouts], [b[1] for b in bouts]
    return (float(np.mean([o - m for m, o in zip(own, opp)])), [float(np.mean(own)), float(np.mean(opp))],
            all(b[2] for b in bouts))


def evaluate(ring, moves, opponents, opening, corner):
    """Mean value of an open-loop sequence over the opponents. Returns (value, [damage own, damage opp], passive)."""
    return mean_value([one_bout(ring, moves, make, opening, corner) for make in opponents])


def evaluate_many(pool, candidates, opponent, opening, corner):
    """`evaluate` for every candidate (a list of move sequences), on all rings of the pool at once.

    Every bout (one candidate against one opponent) is its own job, so 64 candidates against 5 opponents
    are 320 jobs for the rings. Returns the list of (value, [damage own, damage opp], passive) in the order of
    `candidates`; the numbers are the same whatever the number of rings and whichever ring plays a bout."""
    opponents = make_opponents(opponent)             # factories: every bout gets its own opponent object
    jobs = [(moves, make) for moves in candidates for make in opponents]
    bouts = pool.map(lambda ring, job: one_bout(ring, job[0], job[1], opening, corner), jobs)
    k = len(opponents)
    return [mean_value(bouts[i * k:(i + 1) * k]) for i in range(len(candidates))]


def start_probs():
    probs = np.full((N_TURNS, N, 4), (1 - HOLD_BIAS) / 3)
    for i, c in enumerate(START_MOVE):
        probs[:, i, int(c) - 1] = HOLD_BIAS
    return probs


def sample(probs, rng):
    """One sequence: a list of N_TURNS move strings."""
    u = rng.random(probs.shape[:2])[..., None]
    digits = (u > np.cumsum(probs, axis=-1)).sum(axis=-1).clip(0, 3) + 1
    return ["".join(str(d) for d in row) for row in digits]


def update(probs, elites):
    counts = np.zeros_like(probs)
    for seq in elites:
        for t, move in enumerate(seq):
            for i, c in enumerate(move):
                counts[t, i, int(c) - 1] += 1
    new = SMOOTHING * counts / len(elites) + (1 - SMOOTHING) * probs
    new = np.maximum(new, FLOOR)
    return new / new.sum(axis=-1, keepdims=True)


def opponent_files(spec):
    """{path: sha256} of every `teacher:<file>` in an opponent spec: the file name alone does not say which
    sequence the search played against."""
    paths = [part.partition(":")[2] for part in spec.split("+") if part.partition(":")[0] == "teacher"]
    return {path: hashlib.sha256(open(path, "rb").read()).hexdigest() for path in paths}


def search(ring, opponent, opening, corner=0, seed=0, population=POPULATION, elite=ELITE, generations=GENERATIONS,
           log=print):
    """`ring` is one ring or a pool of rings (`make_pool`); the result is the same either way."""
    pool = as_pool(ring)
    rng = np.random.default_rng(seed)
    n_opponents = len(make_opponents(opponent))
    probs, seen, history = start_probs(), {}, []
    for g in range(generations):
        new = {}                                     # the game is deterministic: never evaluate a sequence twice
        for _ in range(population):
            seq = sample(probs, rng)
            if "|".join(seq) not in seen:
                new.setdefault("|".join(seq), seq)
        for (key, seq), (value, damage, passive) in zip(new.items(), evaluate_many(pool, list(new.values()), opponent,
                                                                                    opening, corner)):
            seen[key] = {"moves": seq, "value": value, "damage_taken": damage, "passive": passive}
        ranked = sorted(seen.values(), key=lambda r: -r["value"])
        probs = update(probs, [r["moves"] for r in ranked[:elite]])
        history.append({"generation": g + 1, "evaluated": len(seen), "best": ranked[0]["value"],
                        "elite_mean": float(np.mean([r["value"] for r in ranked[:elite]]))})
        log("generation %d: best %.1f, elite mean %.1f, %d bouts" % (
            g + 1, ranked[0]["value"], history[-1]["elite_mean"], len(seen) * n_opponents))
    return {"schema": "teacher/1", "opponent": opponent, "opening": opening, "corner": corner, "seed": seed,
            "population": population, "elite": elite, "generations": generations,
            **({"opponent_files": opponent_files(opponent)} if opponent_files(opponent) else {}),
            "history": history, "best": ranked[:elite]}


def out_name(opponent, opening, corner, seed):
    safe = opponent.replace(":", "-").replace(",", "-").replace("/", "-").replace("+", "-")
    return "%s_%s_%s_%d.json" % (safe, opening, ["red", "blue"][corner], seed)


def search_to_file(ring, out_dir, opponent, opening, corner, seed, **kw):
    """Idempotent: an existing result file is kept and returned, but only if it was made with the settings
    asked for now (the search size is not in the file name). Any other file there is an error."""
    path = os.path.join(out_dir, out_name(opponent, opening, corner, seed))
    if os.path.exists(path):
        have = read_json(path)
        want = {"opponent": opponent, "opening": opening, "corner": corner, "seed": seed,
                "population": kw.get("population", POPULATION), "elite": kw.get("elite", ELITE),
                "generations": kw.get("generations", GENERATIONS)}
        if opponent_files(opponent):        # files made before this field existed cannot be told apart: refuse
            want["opponent_files"] = opponent_files(opponent)
        other = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
        if other:
            raise ValueError("%s exists but was searched with other settings (found, asked): %s. "
                             "Use another --out folder or remove the file." % (path, other))
        return path, have
    res = search(ring, opponent, opening, corner, seed, **kw)
    write_json(path, res, indent=1)
    return path, res


def sanity(ring, files, random_seeds=range(1000, 1030)):
    """How good the best sequence of each teacher file is, on opponents its search never met.

    Per file: the margin against standing, and how many of the `random_seeds` opponents it beats.
    `ring` is one ring or a pool. `sanity_summary` turns the rows into the report.
    """
    pool, files, rows = as_pool(ring), list(files), []
    makers = [Standing] + [(lambda s=s: Random(seed=s)) for s in random_seeds]
    teachers = [read_json(path) for path in files]
    jobs = [(t["best"][0]["moves"], make, t["opening"], t["corner"]) for t in teachers for make in makers]
    played = pool.map(lambda ring, j: mean_value([one_bout(ring, *j)])[0], jobs)
    for n, (path, t) in enumerate(zip(files, teachers)):
        values = played[n * len(makers):(n + 1) * len(makers)]
        margin, wins = values[0], sum(v > 0 for v in values[1:])
        rows.append({"file": os.path.basename(path), "opponent": t["opponent"], "opening": t["opening"],
                     "corner": t["corner"], "search_value": t["best"][0]["value"], "margin_vs_standing": margin,
                     "random_wins": wins, "random_bouts": len(random_seeds)})
    return rows


SANITY_FLOOR = 0.5      # the median sequence must beat at least this share of the unseen random opponents (15 of 30)


def sanity_summary(rows):
    """The report over all sequences: the weakest and the median number of unseen random opponents beaten, and
    the share of sequences that beat standing. `passed` only asks for the median to reach SANITY_FLOOR: single
    weak sequences are normal (a full run of 24 searches gave between 18 and 30 of 30) and are filtered when the
    dataset is built, which keeps a replay only if the sequence still wins it."""
    wins, fights = [r["random_wins"] for r in rows], rows[0]["random_bouts"]
    median = statistics.median(wins)
    return {"sequences": len(rows), "random_bouts": fights, "random_wins_min": min(wins), "random_wins_median": median,
            "beat_standing": sum(r["margin_vs_standing"] > 0 for r in rows), "floor": SANITY_FLOOR * fights,
            "passed": median >= SANITY_FLOOR * fights}
