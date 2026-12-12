"""Weigh-in: accept or reject one fighter with a readable report. Checks run in order and stop at the first failure."""
import statistics

from .. import MOVE_SECONDS, OPENINGS, WEIGHT_CLASSES
from ..fighters.scripted import Random, Standing
from ..game.bout import FORFEIT_FAULTS, ask, play_bout, resimulate, verify
from ..moves import N, NoDigitTokens

N_OBSERVATIONS = 50


def sample_observations(ring, n=N_OBSERVATIONS):
    """Observations from real bouts: random against random, both corners' views, until there are `n`.
    `ring` is one ring or a pool; the observations are the same either way (a full fight gives 20)."""
    from ..game.pool import as_pool

    def play(a_ring, g):
        seen = []
        play_bout(a_ring, Random(seed=500 + g), Random(seed=600 + g), list(OPENINGS)[g % len(OPENINGS)], "weighin_obs_%d" % g,
                  on_obs=lambda obs, p, turn: seen.append(obs))
        return seen
    seen, g, pool = [], 0, as_pool(ring)
    while len(seen) < n:
        batch = range(g, g + max(1, -(-(n - len(seen)) // 20)))
        seen += [obs for bout in pool.map(play, batch) for obs in bout]
        g = batch[-1] + 1
    return seen[:n]


def weigh_in(entry, ring, load=None):
    """entry: a roster entry. ring: the referee's ring. Returns the weighin/1 dict."""
    return weigh_in_many([entry], ring, load)[entry["slug"]][0]


def weigh_in_many(entries, ring, load=None, pool=None, workers=None):
    """Weigh in several fighters. Returns {slug: (weighin/1 dict, the loaded fighter or None)}.

    `ring` is the referee's ring, in this process. Without `pool` everything runs on it, one bout after another.
    With `pool` the sampled observations and the sparring bouts are played on the pool, all
    fighters side by side. The legal-move and speed check is always one model call at a time, whatever the
    pool. Each sparring bout is then played again from its moves
    on the referee's ring: `verified` in the report is always the referee's replay. With `workers`
    (fighters/processes.py) the sparring moves of model fighters are computed in worker processes.
    """
    from ..fighters.hf_text import FighterRejected, HFTextFighter
    from ..game.pool import as_pool
    load = load or (lambda e: HFTextFighter(e["hf_repo"], None if e["revision"] == "local" else e["revision"],
                                            slug=e["slug"]))
    play, out, fighters, alive = pool or as_pool(ring), {}, {}, []

    def check(w, name, ok, detail):
        w["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    for entry in entries:                                   # 1. load, count parameters
        cap = WEIGHT_CLASSES[entry["class"]]["max_params"]
        w = out[entry["slug"]] = {
            "schema": "weighin/1", "slug": entry["slug"], "name": entry["name"], "owner": entry["owner"],
            "class": entry["class"], "hf_repo": entry["hf_repo"], "revision": entry["revision"],
            "passed": False, "checks": []}
        check(w, "roster entry", True, "valid YAML, class %s" % entry["class"])
        try:
            fighter = load(entry)
        except NoDigitTokens as e:
            check(w, "loads without custom code", True, "loaded")
            check(w, "digit tokens", False, str(e))
            continue
        except FighterRejected as e:
            digits = "no single token for digit" in str(e)
            check(w, "digit tokens" if digits else "loads without custom code", False, str(e))
            continue
        fighter.revision = entry["revision"]
        w["parameters"] = fighter.params
        check(w, "loads without custom code", True, "safetensors weights, trust_remote_code off")
        if check(w, "parameters within the cap", fighter.params <= cap,
                 "%s parameters, cap %s" % (format(fighter.params, ","), format(cap, ","))):
            fighters[entry["slug"]] = fighter
            alive.append(entry["slug"])
    if not alive:
        return {slug: (w, None) for slug, w in out.items()}

    # 2. legal moves and speed on sampled observations. One model call at a time, in this thread, while no
    # other model move is being computed and no game runs: whether a fighter is accepted must
    # not depend on --rings or --model-processes.
    # A call that raises or gives no reply in time is no legal move; in a worker process it is abandoned at the
    # limit (game/bout.py `ask`), so a fighter that hangs is rejected here and the others are still weighed.
    observations = sample_observations(play)
    if workers:
        fighters = {slug: workers.wrap(f) for slug, f in fighters.items()}
    for slug in alive:
        fighters[slug].seconds = []
    for slug in list(alive):
        w, fighter, legal, faults = out[slug], fighters[slug], 0, []
        for obs in observations:
            move, _, fault = ask(fighter, obs)
            legal += move is not None
            faults += [fault] if fault else []
            if len(faults) == FORFEIT_FAULTS:               # it would forfeit every fight: no need to ask on
                break
        detail = "%d of %d sampled observations gave %d digits" % (legal, len(observations), N)
        if faults:
            detail += "; %d calls failed, the first: %s" % (len(faults), faults[0])
        if not check(w, "legal moves", legal == len(observations), detail):
            alive.remove(slug)
            continue
        median = statistics.median(fighter.seconds)
        w["median_seconds"], w["max_seconds"] = round(median, 3), round(max(fighter.seconds), 3)
        detail = "median call %.2f s, limit %.2f s (slowest %.2f s), weights as %s" % (
            median, MOVE_SECONDS / 2, max(fighter.seconds), getattr(fighter, "dtype", "float32"))
        if not check(w, "speed", median <= MOVE_SECONDS / 2, detail):
            alive.remove(slug)

    def spar(a_ring, job):                                  # 3. sparring against standing
        slug, opening, corner = job
        red, blue = (fighters[slug], Standing()) if corner == 0 else (Standing(), fighters[slug])
        return play_bout(a_ring, red, blue, opening, "weighin_%s_%s_%d" % (slug, opening, corner))
    jobs = [(slug, opening, corner) for slug in alive for opening in OPENINGS for corner in (0, 1)]
    for (slug, opening, corner), rec in zip(jobs, play.map(spar, jobs)):
        verified = verify(rec, resimulate(ring, rec))       # always on the referee's ring
        out[slug].setdefault("sparring", []).append({
            "opening": opening, "corner": ["red", "blue"][corner], "damage_taken": rec["damage_taken"][corner],
            "damage_dealt": rec["damage_taken"][1 - corner], "verified": verified, "turns": len(rec["turns"]),
            "result": "draw" if rec["winner"] is None else ("win" if rec["winner"] == corner else "loss"),
            "slow_turns": sum(t["slow"][corner] for t in rec["turns"])})
    for slug in alive:
        spar_rows = out[slug]["sparring"]
        turns = [s.pop("turns") for s in spar_rows]             # popped from every row, also after a failed one
        ok = all(s["verified"] for s in spar_rows) and all(n > 0 for n in turns)
        out[slug]["passed"] = check(out[slug], "sparring", ok, "%d of %d bouts against standing completed and came out "
                                    "the same when played again" % (sum(s["verified"] for s in spar_rows), len(spar_rows)))
    return {slug: (w, fighters.get(slug) if w["passed"] else None) for slug, w in out.items()}


def report(w):
    """Markdown report of one weigh-in."""
    lines = ["## Weigh-in: %s (`%s`)" % (w["name"], w["slug"]), "",
             "**%s**" % ("ACCEPTED" if w["passed"] else "REJECTED"), "",
             "`%s` at `%s`, class `%s`" % (w["hf_repo"], w["revision"], w["class"]), "",
             "| Check | Result | Detail |", "|---|---|---|"]
    lines += ["| %s | %s | %s |" % (c["name"], "pass" if c["ok"] else "FAIL", c["detail"].replace("|", "/").replace("\n", " "))
              for c in w["checks"]]
    if w.get("sparring"):
        lines += ["", "Sparring against the standing chicken:", "",
                  "| Opening | Corner | Result | Damage taken | Damage dealt | Slow turns |", "|---|---|---|---|---|---|"]
        lines += ["| %s | %s | %s | %.0f | %.0f | %d |" % (s["opening"], s["corner"], s["result"], s["damage_taken"],
                                                         s["damage_dealt"], s["slow_turns"]) for s in w["sparring"]]
    return "\n".join(lines) + "\n"
