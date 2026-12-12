"""Turn teacher sequences into training pairs: one example per turn, {"input": observation, "output": 26 digits}."""
import glob
import json
import os

from ..fighters.scripted import OpenLoop
from ..fighters.teacher import make_opponents
from ..game.bout import play_bout, read_json
from ..game.pool import as_pool
from ..moves import START_MOVE


def examples_for(ring, moves, make_opponent, opening, corner):
    """Replay one sequence in one corner. Returns (examples, value, passive)."""
    seen = []
    me, other = OpenLoop(moves, slug="teacher"), make_opponent()
    red, blue = (me, other) if corner == 0 else (other, me)
    rec = play_bout(ring, red, blue, opening, "dataset",
                    on_obs=lambda obs, p, turn: seen.append(obs) if p == corner else None)
    d = rec["damage_taken"]
    pairs = [{"input": obs, "output": t["moves"][corner]} for obs, t in zip(seen, rec["turns"])]
    return pairs, d[1 - corner] - d[corner], rec["passive"]


def build(ring, teacher_files, top_k=4, log=print):
    """Sequences are replayed in the corner they were found in and in the other one too.
    `ring` is one ring or a pool; the rows and their order are the same either way.

    A replay is kept only if the sequence still wins there (value > 0), the bout is not passive and the
    sequence moves at all. Identical (input, output) pairs are written once.
    """
    pool = as_pool(ring)
    out, keys, stats = [], set(), {"sequences": 0, "replays": 0, "kept": 0, "dropped_not_winning": 0,
                                   "dropped_passive": 0}
    jobs = []                                    # (path, rank, moves, opponent number, its factory, opening, corner)
    for path in sorted(teacher_files):
        t = read_json(path)
        for rank, best in enumerate(t["best"][:top_k]):
            stats["sequences"] += 1
            for corner in (t["corner"], 1 - t["corner"]):
                for i, make in enumerate(make_opponents(t["opponent"])):
                    jobs.append((path, rank, best["moves"], i, make, t["opening"], corner))
    replays = pool.map(lambda ring, j: examples_for(ring, j[2], j[4], j[5], j[6]), jobs)
    for (path, rank, moves, i, _, opening, corner), (pairs, value, passive) in zip(jobs, replays):
        stats["replays"] += 1
        if passive or all(m == START_MOVE for m in moves):
            stats["dropped_passive"] += 1
            continue
        if value <= 0:
            stats["dropped_not_winning"] += 1
            continue
        stats["kept"] += 1
        for turn, ex in enumerate(pairs):
            key = (ex["input"], ex["output"])
            if key not in keys:
                keys.add(key)
                out.append(dict(ex, meta={"teacher": os.path.basename(path), "rank": rank, "opponent": i,
                                          "opening": opening, "corner": corner, "turn": turn + 1, "value": value}))
    stats["examples"] = len(out)
    log(json.dumps(stats))
    return out, stats


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def expand(patterns):
    files = [f for p in patterns for f in sorted(glob.glob(p))]
    if not files:
        raise FileNotFoundError("no teacher files match %s" % patterns)
    return files
