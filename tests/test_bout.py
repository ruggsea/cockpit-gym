import json
import time

import pytest

from cockpit.fighters.processes import ModelProcesses
from cockpit.fighters.scripted import OpenLoop, Random, Standing
from cockpit.game.bout import FORFEIT_FAULTS, bout_id_for, bout_seed, difference, play_bout, resimulate, verify
from cockpit.game.ring import score_bout
from cockpit.moves import START_MOVE

KICK = "33333333333333123333333311"


def test_score_bout():
    assert score_bout([0.0, 312.4]) == 0
    assert score_bout([10.0, 3.0]) == 1
    assert score_bout([0.0, 0.0]) is None
    assert score_bout([5.5, 5.5]) is None
    assert score_bout([4000.0, 310.0]) == 1                     # a knockout: all health taken


def test_record_has_the_bout_2_schema(ring):
    rec = play_bout(ring, Random(), Standing(), "close", "2026-12-18_random_vs_standing_close", "2026-12-18")
    assert set(rec) == {"schema", "id", "night", "obs_version", "opening", "red", "blue", "turns", "damage_taken",
                        "winner", "passive", "end", "engine", "platform", "replay", "replay_verified"}
    assert rec["schema"] == "bout/2" and rec["obs_version"] == 2 and rec["engine"].startswith("mujoco ")
    assert rec["red"] == {"slug": "random", "revision": "house"}
    assert 1 <= len(rec["turns"]) <= 10 and rec["end"] in ("time", "knockout")
    assert set(rec["turns"][0]) == {"moves", "damage_taken", "events", "fingerprint", "seconds", "slow", "fault"}
    assert rec["turns"][-1]["damage_taken"] == rec["damage_taken"]
    assert rec["winner"] == score_bout(rec["damage_taken"])
    assert json.loads(json.dumps(rec)) == rec                   # a record is plain JSON


def test_standing_vs_standing_is_a_passive_draw(ring):
    rec = play_bout(ring, Standing(), Standing(), "standard", "x")
    assert rec["damage_taken"] == [0.0, 0.0] and rec["winner"] is None and rec["passive"] is True
    assert len(rec["turns"]) == 10 and rec["end"] == "time"
    assert all(t["moves"] == [START_MOVE, START_MOVE] for t in rec["turns"])


def test_a_replay_gives_the_record_again_and_tampering_is_caught(ring):
    rec = play_bout(ring, Random(seed=5033), Random(seed=6033), "close", "y")
    assert sum(rec["damage_taken"]) > 0
    stored = json.loads(json.dumps(rec))                        # as read back from disk
    assert verify(stored, resimulate(ring, stored))
    for change in ("move", "damage", "fingerprint", "dropped turn", "event"):
        bad = json.loads(json.dumps(rec))
        if change == "move":
            bad["turns"][0]["moves"][0] = "1" * 26
        elif change == "damage":
            bad["turns"][-1]["damage_taken"][0] += 1e-9
        elif change == "fingerprint":
            bad["turns"][3]["fingerprint"] = "0" * 64
        elif change == "dropped turn":
            bad["turns"].pop()
        else:
            bad["turns"][2]["events"] = bad["turns"][2]["events"] + ["blue knocked out"]
        assert not verify(bad, resimulate(ring, bad)), change


def test_a_knockout_ends_the_fight_early_and_the_loser_has_no_health_left(ring):
    from cockpit.game.checks import fight_list, play
    name, opening, moves = fight_list(0, 1)[0]                  # a stored fight that ends in a knockout
    res = play(ring, (name, opening, moves))
    assert res["end"] == "knockout" and len(res["turns"]) < 10 and ring.done
    loser = 1 - res["winner"]
    assert res["damage_taken"][loser] == 4000.0 and ring.state.health[loser] == 0.0
    assert "%s knocked out" % ["red", "blue"][loser] in res["turns"][-1]["events"]
    with pytest.raises(RuntimeError):
        ring.step(START_MOVE, START_MOVE)


def test_random_seed_comes_from_bout_id_and_corner(ring):
    a = play_bout(ring, Random(), Random(), "close", "night_a")
    b = play_bout(ring, Random(), Random(), "close", "night_a")
    c = play_bout(ring, Random(), Random(), "close", "night_b")
    assert a["turns"] == b["turns"]
    assert a["turns"][0]["moves"] != c["turns"][0]["moves"]
    assert a["turns"][0]["moves"][0] != a["turns"][0]["moves"][1]
    assert bout_seed("x", 0) != bout_seed("x", 1)
    assert bout_id_for("2026-12-18", "a", "b", "close") == "2026-12-18_a_vs_b_close"


class Sleepy:
    slug, revision = "sleepy", "r1"

    def __init__(self, reply=KICK, sleep=0.0):
        self.reply, self.sleep = reply, sleep

    def move(self, obs):
        time.sleep(self.sleep)
        return self.reply


def test_a_late_reply_keeps_the_joints_and_three_of_them_forfeit(ring):
    rec = play_bout(ring, Sleepy(sleep=0.03), Standing(), "close", "z", move_seconds=0.01)
    assert len(rec["turns"]) == FORFEIT_FAULTS and (rec["end"], rec["winner"]) == ("forfeit", 1)
    assert all(t["slow"] == [True, False] and t["fault"] == ["no reply within 0.01 s", None] for t in rec["turns"])
    assert all(t["moves"][0] == START_MOVE for t in rec["turns"])
    assert all(t["seconds"][0] >= 0.03 and t["seconds"][1] == 0.0 for t in rec["turns"])
    assert verify(rec, resimulate(ring, rec))


class Moody:
    """Replies with KICK, except in the turns listed in `bad`, where it does `how`: raise, or sleep `sleep` s.
    The turn number is read from the observation, so it also works in a worker process that was started again."""
    slug, revision = "moody", "r1"

    def __init__(self, bad=(), how="raise", sleep=30.0):
        self.bad, self.how, self.sleep = set(bad), how, sleep

    def move(self, obs):
        turn = int(obs.split("turn ")[1].split()[0].split("/")[0])
        if turn in self.bad:
            if self.how == "raise":
                raise RuntimeError("out of memory in turn %d" % turn)
            time.sleep(self.sleep)
        return KICK


def test_a_fighter_that_raises_holds_its_joints_and_the_fight_goes_on(ring):
    rec = play_bout(ring, Moody(bad=[2, 4]), Standing(), "close", "z")
    turns = rec["turns"]
    assert len(turns) > 4 and rec["end"] != "forfeit"
    assert [t["fault"][0] for t in turns[:5]] == [None, "raised RuntimeError: out of memory in turn 2", None,
                                                  "raised RuntimeError: out of memory in turn 4", None]
    assert [t["slow"][0] for t in turns[:5]] == [False, True, False, True, False]
    assert [t["moves"][0] for t in turns[:2]] == [KICK, KICK]              # turn 2 held what turn 1 played
    assert all(t["fault"][1] is None for t in turns)
    assert verify(rec, resimulate(ring, rec))


@pytest.mark.parametrize("corner", [0, 1])
def test_three_failed_moves_forfeit_the_fight_and_the_record_replays(ring, corner):
    bad, good = Moody(bad=[1, 3, 4, 5]), Standing()
    rec = play_bout(ring, *((bad, good) if corner == 0 else (good, bad)), "close", "z")
    assert len(rec["turns"]) == 4 and rec["end"] == "forfeit" and rec["winner"] == 1 - corner
    assert verify(rec, resimulate(ring, rec))
    both = play_bout(ring, Moody(bad=[1, 2, 3]), Moody(bad=[1, 2, 3]), "close", "z")
    assert (both["end"], both["winner"], len(both["turns"])) == ("forfeit", None, 3)
    assert verify(both, resimulate(ring, both))


def change(rec, fn):
    out = json.loads(json.dumps(rec))
    fn(out)
    return out


def test_a_forfeit_cannot_be_written_into_a_record_or_out_of_it(ring):
    forfeit = play_bout(ring, Moody(bad=[1, 3, 4, 5]), Standing(), "close", "z")
    full = play_bout(ring, Moody(), Standing(), "close", "z")
    replay = lambda r: difference(r, resimulate(ring, r))
    assert replay(forfeit) is None and replay(full) is None
    cut = change(full, lambda r: (r.__setitem__("turns", r["turns"][:4]), r.update(end="forfeit", winner=0)))
    assert replay(cut) == "the fight is not over after the stored turns"       # no faults: nobody forfeited
    other = change(forfeit, lambda r: r.update(winner=0))
    assert replay(other) == "the winner of the forfeit differs"
    wiped = change(forfeit, lambda r: [t.update(fault=[None, None]) for t in r["turns"]])
    assert replay(wiped) == "the fight is not over after the stored turns"
    blamed = change(full, lambda r: [t["fault"].__setitem__(1, "raised X") for t in r["turns"][:3]])
    assert replay(blamed) == "turn 1: a fault that is not marked slow"
    blamed = change(full, lambda r: [(t["fault"].__setitem__(1, "raised X"), t["slow"].__setitem__(1, True))
                                     for t in r["turns"][:3]])
    assert replay(blamed) == "the fight went on after a forfeit"             # standing held anyway: only the count shows


def test_passive_and_slow_are_checked_by_the_replay(ring):
    rec = play_bout(ring, Moody(), Standing(), "close", "z")
    assert difference(change(rec, lambda r: r.update(passive=not r["passive"])), resimulate(ring, rec)) == \
        "the final damage differs"
    marked = change(rec, lambda r: r["turns"][1]["slow"].__setitem__(1, True))     # standing never changes its move:
    assert verify(marked, resimulate(ring, rec))                                 # a slow mark there changes nothing
    lied = change(rec, lambda r: r["turns"][0]["slow"].__setitem__(0, True))       # red moved in turn 1: not slow
    assert difference(lied, resimulate(ring, rec)) == "turn 1: marked slow, but the move is not the one held before"


def in_workers(n=1):
    workers = ModelProcesses(n)
    return workers, lambda slug, *args: workers.add("tests.test_bout:Moody", args, slug, "r1")


def test_a_fighter_that_hangs_in_its_worker_is_abandoned_at_the_limit_and_the_worker_starts_again(ring):
    workers, moody = in_workers()
    try:
        fighter = moody("naps", [2], "sleep")
        t0 = time.perf_counter()
        rec = play_bout(ring, fighter, Standing(), "close", "z", move_seconds=1.0)
        assert time.perf_counter() - t0 < 20                                  # not the 30 s the fighter sleeps
        assert [t["fault"][0] for t in rec["turns"][:3]] == [None, "no reply within 1 s", None]
        assert rec["turns"][2]["moves"][0] == KICK and rec["end"] != "forfeit"   # the new worker answered turn 3
        assert verify(rec, resimulate(ring, rec))
        raising = play_bout(ring, moody("raises", [1, 2, 3]), Standing(), "close", "z")
        assert (raising["end"], raising["winner"]) == ("forfeit", 1)
        assert raising["turns"][0]["fault"][0] == "raised RuntimeError: out of memory in turn 1"
    finally:
        workers.close()


def test_a_fighter_that_always_hangs_forfeits_and_the_other_fights_go_on():
    from cockpit.game.pool import make_pool
    workers, moody = in_workers(2)
    pool = make_pool(rings=2)
    try:
        hangs, fine = moody("hangs", range(1, 11), "sleep"), moody("fine")

        def play(ring, red):
            return play_bout(ring, red, Standing(), "close", "z", move_seconds=1.0)
        lost, won = pool.map(play, [hangs, fine])
        assert (lost["end"], lost["winner"], len(lost["turns"])) == ("forfeit", 1, 3)
        assert won["end"] != "forfeit" and not any(t["fault"][0] for t in won["turns"])
    finally:
        pool.close()
        workers.close()


def test_illegal_reply_keeps_the_joints(ring):
    rec = play_bout(ring, Sleepy(reply="hello"), Sleepy(), "close", "z")
    assert all(t["slow"] == [True, False] for t in rec["turns"])
    assert rec["turns"][0]["moves"] == [START_MOVE, KICK]
    rec = play_bout(ring, Sleepy(reply="1" * 22), Standing(), "close", "z")        # 22 digits are not a move
    assert all(t["slow"][0] for t in rec["turns"])


def test_open_loop_and_ring_guards(ring):
    seq = [KICK, START_MOVE]
    rec = play_bout(ring, OpenLoop(seq), Standing(), "far", "o")
    assert [t["moves"][0] for t in rec["turns"]] == (seq + [START_MOVE] * 8)[:len(rec["turns"])]
    if ring.done:
        with pytest.raises(RuntimeError):
            ring.step(START_MOVE, START_MOVE)
    with pytest.raises(ValueError):
        ring.reset("nowhere")
    ring.reset("close")
    with pytest.raises(ValueError):
        ring.step("9" * 26, START_MOVE)
    with pytest.raises(ValueError):
        ring.step("3" * 22, START_MOVE)
