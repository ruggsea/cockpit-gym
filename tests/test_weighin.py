"""What an entrant can test at home: the fighter file and the weigh-in, on stand-in models."""
import time

import pytest

from cockpit.ladder.roster import RosterError, load_entry, load_roster
from cockpit.ladder.weighin import report, sample_observations, weigh_in
from cockpit.moves import START_MOVE

SHA = "3f2a" + "0" * 36
GOOD = """name: Gallo Zero
owner: someone
class: bantam-text
hf_repo: some-lab/gallo-zero
revision: %s
base: HuggingFaceTB/SmolLM2-360M-Instruct
notes: SFT on teacher data, 3 epochs
""" % SHA


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_roster_accepts_the_spec_example(tmp_path):
    e = load_entry(write(tmp_path, "gallo-zero.yaml", GOOD))
    assert e["slug"] == "gallo-zero" and e["revision"] == SHA and e["class"] == "bantam-text"
    assert list(load_roster(str(tmp_path))) == ["gallo-zero"]


@pytest.mark.parametrize("name,text,needle", [
    ("gallo-zero.yaml", GOOD.replace(SHA, "main"), "40-character"),
    ("gallo-zero.yaml", GOOD.replace("bantam-text", "heavy"), "unknown class"),
    ("gallo-zero.yaml", GOOD.replace("owner: someone\n", ""), "missing fields ['owner']"),
    ("gallo-zero.yaml", GOOD + "endpoint: http://x\n", "unknown fields ['endpoint']"),
    ("Gallo Zero.yaml", GOOD, "slug"),
    ("standing.yaml", GOOD, "house"),
    ("gallo-zero.yaml", "name: [unclosed", "not valid YAML"),
    ("gallo-zero.yaml", "- a\n- b\n", "mapping"),
])
def test_roster_rejects(tmp_path, name, text, needle):
    with pytest.raises(RosterError, match=needle.replace("[", r"\[").replace("]", r"\]")):
        load_entry(write(tmp_path, name, text))


def test_roster_local_revision_and_duplicate_names(tmp_path):
    local = GOOD.replace(SHA, "local")
    with pytest.raises(RosterError):
        load_entry(write(tmp_path, "a.yaml", local))
    assert load_entry(write(tmp_path, "a.yaml", local), allow_local=True)["revision"] == "local"
    write(tmp_path, "b.yaml", local.replace("owner: someone", "owner: someone-else"))
    with pytest.raises(RosterError, match="already used"):
        load_roster(str(tmp_path), allow_local=True)

KICK = "1" + START_MOVE[1:14] + "12" + START_MOVE[16:]             # legal, and moves three joints


class Model:
    """Stands in for a loaded model fighter."""
    timed = True

    def __init__(self, slug, params=1000, reply=KICK, seconds=0.01):
        self.slug, self.revision, self.params, self.reply, self._s, self.seconds = slug, "local", params, reply, seconds, []

    def move(self, obs):
        self.seconds.append(self._s)
        return self.reply


def entry(slug="gallo", rev="local"):
    return {"slug": slug, "name": slug.title(), "owner": "someone", "class": "bantam-text", "hf_repo": "x/" + slug,
            "revision": rev, "base": "b", "notes": ""}


def test_sampled_observations_are_real_obs(ring):
    obs = sample_observations(ring, 50)
    assert len(obs) == 50 and all(o.startswith("COCKPIT 2 | you ") and o.endswith("move ") for o in obs)
    assert len(set(obs)) > 25


def test_weigh_in_accepts_and_reports(ring):
    w = weigh_in(entry(), ring, load=lambda e: Model(e["slug"]))
    assert w["passed"] and [c["ok"] for c in w["checks"]] == [True] * 6
    assert len(w["sparring"]) == 6 and all(s["verified"] for s in w["sparring"]) and w["parameters"] == 1000
    md = report(w)
    assert "ACCEPTED" in md and md.count("| pass |") == 6


@pytest.mark.parametrize("kw,failed", [
    (dict(params=500_000_001), "parameters within the cap"),
    (dict(reply="33333"), "legal moves"),
    (dict(reply="1333333333333311333311"), "legal moves"),            # 22 digits: too few
    (dict(seconds=2.6), "speed"),
])
def test_weigh_in_stops_at_the_first_failure(ring, kw, failed):
    w = weigh_in(entry(), ring, load=lambda e: Model(e["slug"], **kw))
    assert not w["passed"] and w["checks"][-1] == {"name": failed, "ok": False, "detail": w["checks"][-1]["detail"]}
    assert "REJECTED" in report(w) and "sparring" not in w


def test_weigh_in_rejects_a_fighter_whose_calls_fail_and_goes_on_with_the_others(ring):
    from cockpit.ladder.weighin import weigh_in_many

    class Broken(Model):
        def move(self, obs):
            raise RuntimeError("shape mismatch")
    out = weigh_in_many([entry("broken"), entry("gallo")], ring, load=lambda e: (Broken if e["slug"] == "broken" else Model)(e["slug"]))
    w = out["broken"][0]
    assert not w["passed"] and w["checks"][-1]["name"] == "legal moves"
    assert w["checks"][-1]["detail"].endswith("; 3 calls failed, the first: raised RuntimeError: shape mismatch")
    assert out["gallo"][0]["passed"] and out["gallo"][1] is not None


def test_weigh_in_reports_a_fighter_that_cannot_load(ring):
    from cockpit.fighters.hf_text import FighterRejected

    def load(e):
        raise FighterRejected("cannot load x: needs custom code")
    w = weigh_in(entry(), ring, load=load)
    assert not w["passed"] and w["checks"][-1]["name"] == "loads without custom code"


def test_weigh_in_on_a_pool_gives_the_same_report_and_replays_sparring_on_the_referee(ring, monkeypatch):
    from cockpit.game.pool import make_pool
    from cockpit.ladder import weighin
    entries = [entry("gallo"), entry("pollo"), entry("lento")]
    load = lambda e: Model(e["slug"], seconds=9.0 if e["slug"] == "lento" else 0.01)
    serial = {e["slug"]: weigh_in(e, ring, load=load) for e in entries}
    replayed = []
    real = weighin.resimulate
    monkeypatch.setattr(weighin, "resimulate", lambda r, rec: (replayed.append(r), real(r, rec))[1])
    pool = make_pool(rings=3)
    try:
        many = weighin.weigh_in_many(entries, ring, load, pool)
        assert sample_observations(pool, 50) == sample_observations(ring, 50)
    finally:
        pool.close()
    assert {slug: w for slug, (w, _) in many.items()} == serial
    assert [slug for slug, (w, f) in many.items() if f is not None] == ["gallo", "pollo"] and many["lento"][1] is None
    assert serial["lento"]["checks"][-1]["name"] == "speed" and "sparring" not in serial["lento"]
    assert len(replayed) == 12 and all(r is ring for r in replayed)      # 6 fights per accepted fighter, never on the pool


# ---- the ratings believe a replay, never a stored flag ---------------------------------------------

def test_weigh_in_speed_check_is_one_model_call_at_a_time_whatever_the_pool(ring):
    import threading

    from cockpit.game.pool import make_pool
    from cockpit.ladder import weighin
    calls, running, lock = [], [0], threading.Lock()

    class Watched(Model):
        def move(self, obs):
            with lock:
                running[0] += 1
                calls.append((threading.get_ident(), running[0]))
            time.sleep(0.002)
            with lock:
                running[0] -= 1
            return super().move(obs)
    pool = make_pool(rings=4)
    try:
        many = weighin.weigh_in_many([entry("gallo"), entry("pollo")], ring, lambda e: Watched(e["slug"]), pool)
    finally:
        pool.close()
    assert all(w["passed"] for w, _ in many.values())
    check = calls[:2 * weighin.N_OBSERVATIONS]                  # the speed check comes before any sparring
    assert {thread for thread, _ in check} == {threading.get_ident()} and {n for _, n in check} == {1}
    assert max(n for _, n in calls[len(check):]) > 1            # the sparring after it does run side by side


def test_one_fighter_per_hugging_face_user(tmp_path):
    write(tmp_path, "first.yaml", GOOD)
    second = GOOD.replace("Gallo Zero", "Gallo Uno").replace("some-lab/gallo-zero", "Some-Lab/gallo-uno")
    write(tmp_path, "second.yaml", second)
    with pytest.raises(RosterError, match="some-lab already has a fighter on the roster \\(first\\)"):
        load_roster(str(tmp_path))
    write(tmp_path, "second.yaml", second.replace("Some-Lab/", "someone-else/"))       # another user: fine
    assert sorted(load_roster(str(tmp_path))) == ["first", "second"]
    (tmp_path / "first.yaml").unlink()                                                  # replacing the file supersedes
    write(tmp_path, "second.yaml", second)
    assert list(load_roster(str(tmp_path))) == ["second"]
