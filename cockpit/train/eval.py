"""Play a fighter against the house fighters over all openings and both corners."""
from .. import OPENINGS
from ..fighters.scripted import Random, Standing
from ..game.bout import play_bout
from ..game.pool import as_pool

EVAL_SEED_BASE = 100        # random opponents 100, 101, ...: never the seeds a teacher searched against (use < 100 there)


def evaluate(ring, fighter, seeds=10, log=print):
    """Against standing: 3 openings x 2 corners (the bouts are deterministic, so one each).
    Against random: 3 openings x 2 corners x `seeds` seeds, starting at EVAL_SEED_BASE so that the opponents
    are not the ones the teacher searched against.

    `ring` is one ring or a pool. On a pool the fights run side by side and the fighter is asked from several
    threads at once, so it must keep no state between its moves. A model fighter is given as its stand-in from
    `ModelProcesses.wrap` (fighters/processes.py), which computes the moves in worker processes."""
    pool, out = as_pool(ring), {}
    randoms = [(lambda s=s: Random(seed=EVAL_SEED_BASE + s)) for s in range(seeds)]

    def play(ring, job):
        name, opening, corner, i, make = job
        other = make()
        red, blue = (fighter, other) if corner == 0 else (other, fighter)
        rec = play_bout(ring, red, blue, opening, "eval_%s_%s_%d_%d" % (name, opening, corner, i))
        d = rec["damage_taken"]
        return {"opening": opening, "corner": corner, "seed": i, "damage_taken": d[corner],
                "damage_dealt": d[1 - corner], "passive": rec["passive"],
                "result": "draw" if rec["winner"] is None else ("win" if rec["winner"] == corner else "loss"),
                "slow": sum(t["slow"][corner] for t in rec["turns"])}

    kinds = (("standing", [Standing]), ("random", randoms))
    jobs = [(name, opening, corner, i, make) for name, makers in kinds for opening in OPENINGS for corner in (0, 1)
            for i, make in enumerate(makers)]
    played = pool.map(play, jobs)
    for name, _ in kinds:
        rows = [row for job, row in zip(jobs, played) if job[0] == name]
        n = len(rows)
        s = {"bouts": n, **{k: sum(r["result"] == k for r in rows) for k in ("win", "draw", "loss")},
             "mean_margin": sum(r["damage_dealt"] - r["damage_taken"] for r in rows) / n,
             "passive": sum(r["passive"] for r in rows), "slow_turns": sum(r["slow"] for r in rows)}
        log("vs %-8s %d bouts: %d wins, %d draws, %d losses, mean damage margin %+.0f, %d passive, %d slow turns" % (
            name, n, s["win"], s["draw"], s["loss"], s["mean_margin"], s["passive"], s["slow_turns"]))
        out[name] = {"summary": s, "bouts": rows}
    return out
