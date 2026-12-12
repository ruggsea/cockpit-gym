"""The pool of rings: the same fights on one ring and on many, model worker processes, errors, closing."""
import json
import os
import threading
import time

import numpy as np
import pytest

from cockpit.fighters import teacher
from cockpit.fighters.scripted import OpenLoop, Random, Standing, house
from cockpit.game.bout import play_bout
from cockpit.game.pool import RingPool, make_pool
from cockpit.game.ring import ProcessRing, Ring
from cockpit.moves import N_JOINTS, START_MOVE, N


def candidates(n=4, seed=3):
    rng = np.random.default_rng(seed)
    return [teacher.sample(teacher.start_probs(), rng) for _ in range(n)]


def without_seconds(record):
    return [{k: v for k, v in t.items() if k != "seconds"} for t in record["turns"]]


def test_map_keeps_job_order_and_uses_every_ring():
    pool = RingPool([Ring() for _ in range(4)])
    used, gate = set(), threading.Barrier(4, timeout=5)

    def fn(ring, job):
        if job < 4:
            gate.wait()                        # the first four jobs only finish if four rings run at once
        used.add(id(ring))
        return job * 10
    assert pool.map(fn, range(23)) == [j * 10 for j in range(23)]
    assert len(used) == 4 and len(pool) == 4
    assert pool.map(fn, []) == []


def test_a_pool_of_rings_plays_the_same_fights_as_one_ring(ring):
    makers = {"limp": lambda: OpenLoop(["4" * N] * 10, "limp"), "drive": lambda: OpenLoop(["2" * N_JOINTS + "33"] * 10, "drive"),
              "random": lambda: Random(seed=2), "standing": Standing}
    jobs = [(a, b, o) for a, b in (("limp", "random"), ("random", "drive"), ("drive", "standing"))
            for o in ("close", "standard", "far")]

    def play(ring, job):
        return play_bout(ring, makers[job[0]](), makers[job[1]](), job[2], "pool-test")
    pool = make_pool(rings=3)
    try:
        many = pool.map(play, jobs)
    finally:
        pool.close()
    one = [play(ring, job) for job in jobs]
    assert len(many) == 9 and sum(not r["passive"] for r in many) >= 3      # the fights have something to compare
    for a, b in zip(many, one):
        assert without_seconds(a) == without_seconds(b)
        assert {k: a[k] for k in ("damage_taken", "winner", "end", "opening")} == {k: b[k] for k in ("damage_taken", "winner", "end", "opening")}


def test_evaluate_many_does_not_depend_on_the_number_of_rings(ring):
    seqs = candidates()
    one_by_one = [teacher.evaluate(ring, s, teacher.make_opponents("random:1,2"), "close", 1) for s in seqs]
    pool = make_pool(rings=3)
    try:
        assert teacher.evaluate_many(pool, seqs, "random:1,2", "close", 1) == one_by_one
        assert teacher.evaluate_many(pool, seqs[::-1], "random:1,2", "close", 1) == one_by_one[::-1]    # nor on the order
    finally:
        pool.close()


def test_search_gives_the_same_file_for_one_ring_a_pool_of_one_and_a_pool_of_many(ring):
    kw = dict(opponent="random:4", opening="standard", corner=0, seed=5, population=8, elite=2, generations=2,
              log=lambda s: None)
    single = teacher.search(ring, **kw)
    with_pool = make_pool(rings=1)
    assert teacher.search(with_pool, **kw) == single
    pool = make_pool(rings=3)
    try:
        assert teacher.search(pool, **kw) == single
    finally:
        pool.close()
    assert single["history"][-1]["evaluated"] <= 8 * 2


def test_batch_reset_and_step_give_the_states_of_single_rings():
    openings = ["close", "standard", "far"]
    rng = [Random(seed=s) for s in range(6)]
    singles = [Ring() for _ in openings]
    pool = make_pool(rings=3)
    try:
        states = pool.reset(openings)
        want = [r.reset(o) for r, o in zip(singles, openings)]
        done = [False] * 3
        for turn in range(10):
            moves = [None if d else (rng[2 * i].move(None), rng[2 * i + 1].move(None)) for i, d in enumerate(done)]
            states, done = pool.step(moves)
            for i, r in enumerate(singles):
                if moves[i] is not None:
                    want[i], was_done = r.step(*moves[i])
                    assert was_done == done[i]
                for field in ("pos", "vel", "rot", "health", "damage"):
                    assert np.array_equal(getattr(states[i], field), getattr(want[i], field)), (turn, i, field)
                assert states[i].joints == want[i].joints
            if all(done):
                break
        assert [r.result()["turns"] for r in pool.rings] == [r.result()["turns"] for r in singles]
        with pytest.raises(ValueError, match="moves for"):
            pool.step([None])
        with pytest.raises(ValueError, match="rings"):
            pool.reset(openings * 2)
    finally:
        pool.close()


def test_an_error_in_one_fight_is_raised_and_stops_the_pool():
    pool = RingPool([Ring() for _ in range(3)])
    done = []

    def fn(ring, job):
        if job == 5:
            raise RuntimeError("game died")
        done.append(job)
    with pytest.raises(RuntimeError, match="game died"):
        pool.map(fn, range(200))
    assert len(done) < 199                     # the other rings stopped taking fights


def test_an_error_in_a_worker_process_reaches_the_caller():
    ring = ProcessRing()
    try:
        with pytest.raises(Exception) as caught:
            ring.reset("nowhere")                                  # the worker raises: the opening does not exist
        assert caught.type is not EOFError
        assert ring.reset("close").frame == 0                      # and the worker is still alive for the next call
        with pytest.raises(ValueError, match="legal"):
            ring.step("not a move", START_MOVE)
    finally:
        ring.close()


def test_pool_refuses_bad_arguments():
    with pytest.raises(ValueError, match="at least one ring"):
        RingPool([])
    with pytest.raises(ValueError, match="at least one ring"):
        make_pool(rings=0)
    one, three = make_pool(rings=1), make_pool(rings=3)
    assert isinstance(one.rings[0], Ring) and all(isinstance(r, ProcessRing) for r in three.rings) and len(three) == 3
    one.close()
    three.close()


class Stubborn:
    """A ring whose close fails."""

    def __init__(self, name, closed):
        self.name, self.closed = name, closed

    def close(self):
        self.closed.append(self.name)
        if self.name != "fine":
            raise OSError("cannot close " + self.name)


def test_pool_close_finishes_every_step_and_reports_every_error():
    closed = []
    pool = RingPool([Stubborn("a", closed), Stubborn("fine", closed), Stubborn("c", closed)])
    with pytest.raises(OSError, match="cannot close a") as e:
        pool.close()
    assert closed == ["a", "fine", "c"]                                        # nothing was skipped
    assert len(e.value.__notes__) == 1 and "cannot close c" in e.value.__notes__[0]


def test_search_to_file_keeps_a_matching_file_and_refuses_another(ring, tmp_path):
    kw = dict(population=8, elite=2, generations=2, log=lambda *_: None)
    path, res = teacher.search_to_file(ring, str(tmp_path), "standing", "close", 0, 0, **kw)
    stamp = os.path.getmtime(path)
    assert teacher.search_to_file(make_pool(rings=1), str(tmp_path), "standing", "close", 0, 0, **kw) == (path, res)
    assert os.path.getmtime(path) == stamp
    for change, needle in ((dict(population=12), "population"), (dict(generations=3), "generations"), (dict(elite=3), "elite")):
        with pytest.raises(ValueError, match="other settings.*" + needle):
            teacher.search_to_file(ring, str(tmp_path), "standing", "close", 0, 0, **dict(kw, **change))
    with pytest.raises(ValueError, match="other settings.*population"):        # defaults are compared as well
        teacher.search_to_file(ring, str(tmp_path), "standing", "close", 0, 0, log=lambda *_: None)
    assert "opponent_files" not in res                      # files of searches without a teacher opponent are unchanged
    against = "teacher:" + path
    path2, res2 = teacher.search_to_file(ring, str(tmp_path), against, "close", 0, 0, **kw)
    assert list(res2["opponent_files"]) == [path]
    assert teacher.search_to_file(ring, str(tmp_path), against, "close", 0, 0, **kw) == (path2, res2)
    changed = json.load(open(path))
    changed["best"][0]["moves"][0] = "4" * N                # same file name, another sequence inside
    json.dump(changed, open(path, "w"))
    with pytest.raises(ValueError, match="opponent_files"):
        teacher.search_to_file(ring, str(tmp_path), against, "close", 0, 0, **kw)


class Slow:
    """A clocked fighter that records how many of its moves were being computed at the same moment."""
    timed, slug, revision = True, "slow", "local"

    def __init__(self):
        self.lock, self.now, self.most = threading.Lock(), 0, 0

    def move(self, obs):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
        time.sleep(0.002)
        with self.lock:
            self.now -= 1
        return "2" * N


def test_eval_does_not_depend_on_the_number_of_rings(ring):
    from cockpit.train.eval import evaluate
    one = evaluate(ring, Slow(), seeds=1, log=lambda *_: None)
    pool, fighter = make_pool(rings=4), Slow()
    try:
        many = evaluate(pool, fighter, seeds=1, log=lambda *_: None)
    finally:
        pool.close()
    assert many == one and many["random"]["summary"]["bouts"] == 6 and fighter.most > 1


def test_dataset_and_sanity_do_not_depend_on_the_number_of_rings(ring, tmp_path):
    from cockpit.train.make_dataset import build
    for i, opponent in enumerate(["standing", "standing+random:1,2"]):
        teacher.search_to_file(ring, str(tmp_path), opponent, "close", i, i, population=8, elite=2, generations=2,
                               log=lambda *_: None)
    files = sorted(str(p) for p in tmp_path.glob("*.json"))
    seeds = range(1000, 1003)
    pool = make_pool(rings=3)
    try:
        assert build(pool, files, log=lambda *_: None) == build(ring, files, log=lambda *_: None)
        assert teacher.sanity(pool, files, seeds) == teacher.sanity(ring, files, seeds)
    finally:
        pool.close()
    assert len(teacher.sanity(ring, files, seeds)) == 2


def test_model_processes_compute_moves_in_other_processes_with_their_own_clock(ring):
    from cockpit.fighters.processes import ModelProcesses, ProcessFighter
    workers = ModelProcesses(2)
    try:
        far = workers.add("cockpit.fighters.scripted:house", ("standing",), "standing", "house")
        assert isinstance(far, ProcessFighter)
        pids = {w.proc.pid for w in workers.workers}
        assert len(pids) == 2 and os.getpid() not in pids
        reply, seconds, fault = far.timed_move("anything", 5.0)
        assert reply == house("standing").move("anything") == START_MOVE and 0 <= seconds < 1 and fault is None
        there = play_bout(ring, far, OpenLoop(["1" * N], "open"), "standard", "b")
        here = play_bout(Ring(), house("standing"), OpenLoop(["1" * N], "open"), "standard", "b")
        assert without_seconds(there) == without_seconds(here)
        assert there["damage_taken"] == here["damage_taken"] and len(far.seconds) == len(there["turns"]) + 1
        assert workers.wrap(Standing()).__class__ is Standing                  # only models are moved
        with pytest.raises(ValueError, match="nobody"):
            workers.add("cockpit.fighters.scripted:house", ("nobody",), "nobody", "house")
        with pytest.raises(ValueError, match="at least one"):
            ModelProcesses(0)
    finally:
        workers.close()
