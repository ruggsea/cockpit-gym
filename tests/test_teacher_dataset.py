import numpy as np

from cockpit.fighters import teacher
from cockpit.fighters.scripted import Standing
from cockpit.moves import N_JOINTS, START_MOVE, N, is_legal
from cockpit.train import eval as ev
from cockpit.train import make_dataset as md


def test_start_distribution_is_biased_to_the_start_move():
    p = teacher.start_probs()
    assert p.shape == (10, N, 4) and np.allclose(p.sum(-1), 1)
    assert np.allclose(p[:, :N_JOINTS, 2], teacher.HOLD_BIAS) and np.allclose(p[:, N_JOINTS:, 0], teacher.HOLD_BIAS)


def test_sample_is_legal_and_follows_the_distribution():
    rng = np.random.default_rng(0)
    seqs = [teacher.sample(teacher.start_probs(), rng) for _ in range(200)]
    assert all(len(s) == 10 and all(is_legal(m) for m in s) for s in seqs)
    share = np.mean([m[0] == "3" for s in seqs for m in s])
    assert 0.65 < share < 0.75
    certain = np.zeros((10, N, 4))
    certain[..., 3] = 1
    assert teacher.sample(certain, rng) == ["4" * N] * 10


def test_update_moves_towards_elites_and_keeps_the_floor():
    p = teacher.update(teacher.start_probs(), [["1" * N] * 10] * 8)
    assert np.allclose(p.sum(-1), 1) and p.min() >= teacher.FLOOR * 0.9
    assert (p[..., 0] > 0.7).all()


def test_search_improves_and_beats_standing(ring, tmp_path):
    path, res = teacher.search_to_file(ring, str(tmp_path), "standing", "close", 0, 0, population=24, elite=4,
                                       generations=6, log=lambda s: None)
    assert res["schema"] == "teacher/1" and "body" not in res
    assert res["best"][0]["value"] > 0
    assert res["history"][-1]["best"] >= res["history"][0]["best"]
    assert [b["value"] for b in res["best"]] == sorted((b["value"] for b in res["best"]), reverse=True)
    value, damage, passive = teacher.evaluate(ring, res["best"][0]["moves"], [Standing], "close", 0)
    assert value == res["best"][0]["value"] and not passive
    assert teacher.search_to_file(ring, str(tmp_path), "standing", "close", 0, 0, population=24, elite=4,
                                  generations=6)[1] == res                                       # idempotent
    rows = teacher.sanity(ring, [path], random_seeds=range(5))
    assert rows[0]["margin_vs_standing"] == value and 0 <= rows[0]["random_wins"] <= 5


def test_sanity_is_a_report_that_fails_only_when_the_median_sequence_is_weak():
    row = lambda wins, margin=100.0: {"random_wins": wins, "random_bouts": 30, "margin_vs_standing": margin}
    full_run = [row(w) for w in (18, 22, 30, 27, 25)] + [row(29, margin=-5.0)]       # one weak, one loses to standing
    s = teacher.sanity_summary(full_run)
    assert s == {"sequences": 6, "random_bouts": 30, "random_wins_min": 18, "random_wins_median": 26.0,
                 "beat_standing": 5, "floor": 15.0, "passed": True}
    assert teacher.sanity_summary([row(15), row(15), row(0)])["passed"] is True        # exactly the floor passes
    assert teacher.sanity_summary([row(14), row(14), row(30)])["passed"] is False
    assert teacher.sanity_summary([row(11), row(12), row(13), row(14)])["random_wins_median"] == 12.5


def test_opponent_specs(tmp_path, ring):
    assert len(teacher.make_opponents("random:1,2,3")) == 3
    assert teacher.make_opponents("standing")[0]().slug == "standing"
    path, _ = teacher.search_to_file(ring, str(tmp_path), "random:1,2", "far", 1, 3, population=6, elite=2,
                                     generations=2, log=lambda s: None)
    assert path.endswith("random-1-2_far_blue_3.json")
    assert teacher.make_opponents("teacher:" + path)[0]().slug == "teacher"


def test_dataset_pairs_match_the_replayed_bout(ring, tmp_path):
    path, res = teacher.search_to_file(ring, str(tmp_path), "standing", "close", 0, 0, population=24, elite=4,
                                       generations=4, log=lambda s: None)
    rows, stats = md.build(ring, [path], top_k=2, log=lambda s: None)
    assert stats["sequences"] == 2 and stats["replays"] == 4 and stats["examples"] == len(rows) > 0
    assert stats["kept"] + stats["dropped_not_winning"] + stats["dropped_passive"] == stats["replays"]
    first = [r for r in rows if r["meta"]["rank"] == 0 and r["meta"]["corner"] == 0]
    assert [r["output"] for r in first] == res["best"][0]["moves"]
    assert first[0]["input"].startswith("COCKPIT 2 | you RED | turn 1/10") and first[0]["input"].endswith("move ")
    assert "joints " + START_MOVE in first[0]["input"]
    assert "joints " + first[0]["output"] in first[1]["input"]          # the move in force shows up next turn
    assert all(r["meta"]["value"] > 0 for r in rows)
    out = str(tmp_path / "d" / "v1.jsonl")
    md.write_jsonl(out, rows)
    assert md.read_jsonl(out) == rows


def test_passive_sequences_are_excluded(ring, tmp_path):
    from cockpit.game.bout import write_json
    path = str(tmp_path / "t.json")
    write_json(path, {"opponent": "standing", "opening": "close", "corner": 0,
                      "best": [{"moves": [START_MOVE] * 10, "value": 0.0}]})
    rows, stats = md.build(ring, [path], log=lambda s: None)
    assert rows == [] and stats["dropped_passive"] == 2


def test_eval_counts(ring):
    res = ev.evaluate(ring, Standing(), seeds=2, log=lambda s: None)
    assert res["standing"]["summary"] == {"bouts": 6, "win": 0, "draw": 6, "loss": 0, "mean_margin": 0.0,
                                          "passive": 6, "slow_turns": 0}
    s = res["random"]["summary"]
    assert s["bouts"] == 12 and s["win"] + s["draw"] + s["loss"] == 12


def test_validation_split_holds_out_whole_searches():
    from cockpit.train.sft import group_of, split_groups
    ex = [{"input": "x", "output": "1" * N, "meta": {"teacher": "s%d.json" % (i % 8)}} for i in range(80)]
    held = split_groups(ex, 0.125, seed=0)
    assert len(held) == 1 and held == split_groups(ex, 0.125, seed=0)          # 1 of 8 searches, same pick every time
    train = [e for e in ex if group_of(e) not in held]
    val = [e for e in ex if group_of(e) in held]
    assert len(val) == 10 and len(train) == 70 and not {group_of(e) for e in train} & held
    assert split_groups(ex, 0.0, seed=0) == set()
    assert split_groups([{"input": "x", "output": "1" * N}], 0.5, seed=0) == set()   # one group: nothing to hold out


def test_opponents_can_be_mixed():
    from cockpit.fighters.teacher import make_opponents, out_name
    makers = make_opponents("standing+random:10,11")
    assert [m().slug for m in makers] == ["standing", "random", "random"]
    assert "/" not in out_name("standing+random:10,11", "close", 0, 0) and " " not in out_name("standing+random:10,11", "close", 0, 0)
