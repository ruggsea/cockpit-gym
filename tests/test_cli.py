"""The whole command line, end to end, on the game."""
import json
import os

import pytest

from cockpit.cli import main


def run(*argv):
    with pytest.raises(SystemExit) as e:
        main(list(argv))
    return e.value.code


@pytest.fixture(autouse=True)
def in_tmp(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def test_fight_and_replay_commands(tmp_path, capsys):
    assert run("bout", "--red", "random", "--blue", "standing", "--opening", "far", "--out", "fight.json") == 0
    rec = json.load(open("fight.json"))
    assert rec["opening"] == "far" and rec["replay_verified"] is None
    assert run("replay", "fight.json") == 0
    assert "the replay gave the record" in capsys.readouterr().out
    rec["turns"][1]["moves"][0] = "4" * 26                     # another move than the one that was played
    json.dump(rec, open("changed.json", "w"))
    assert run("replay", "changed.json") == 1
    assert "DID NOT give the record" in capsys.readouterr().out


def test_fight_is_filmed_with_sound(tmp_path, capsys):
    import subprocess

    from cockpit.game.film import ffmpeg_exe
    assert run("bout", "--red", "random", "--blue", "standing", "--out", "fight.json", "--film", "fight.mp4") == 0
    rec = json.load(open("fight.json"))
    assert rec["replay"] == "fight.mp4" and rec["replay_verified"] is True      # the filmed pass gave the same fight
    info = subprocess.run([ffmpeg_exe(), "-i", "fight.mp4"], capture_output=True, text=True).stderr
    assert "Video: h264" in info and "Audio: aac" in info and os.path.getsize("fight.mp4") > 50_000


def test_exactness_and_speed_commands(tmp_path, capsys):
    assert run("game", "exact", "--random", "6", "--ko", "3", "--rings", "2", "--history", "4", "--save", "ref.json",
               "--out", "exact.json") == 0
    out = capsys.readouterr().out
    assert out.count("9 of 9 identical") == 5 and "EXACT" in out and "NOT EXACT" not in out
    res = json.load(open("exact.json"))
    assert res["ok"] is True and res["changed_moves"] == {"fights": 9, "caught": 9} and res["ended_by_knockout"] >= 3
    # the same fights against a stored reference: the same machine agrees with itself ...
    assert run("game", "exact", "--random", "6", "--ko", "3", "--rings", "2", "--history", "4", "--reference", "ref.json",
               "--out", "again.json") == 0
    assert json.load(open("again.json"))["cases"]["x"]["identical"] == 9
    # ... and a reference with one changed fingerprint is noticed
    ref = json.load(open("ref.json"))
    ref["results"][2]["turns"][0]["fingerprint"] = "0" * 64
    json.dump(ref, open("other.json", "w"))
    run("game", "exact", "--random", "6", "--ko", "3", "--rings", "2", "--history", "4", "--reference", "other.json",
        "--out", "other_out.json")
    assert json.load(open("other_out.json"))["cases"]["x"]["identical"] == 8
    capsys.readouterr()
    assert run("game", "bench", "--processes", "1,2", "--fights-each", "2", "--out", "bench.json") == 0
    assert capsys.readouterr().out.count("fights per second") == 2 and len(json.load(open("bench.json"))["pool"]) == 2


def test_this_machine_against_the_ladders_physics(capsys, monkeypatch, tmp_path):
    """`cockpit game check`: 50 fixed fights against fingerprints made on Linux x86-64. On Linux x86-64 they must
    all match (this is the test that notices when a new version of a dependency changes the physics). On other
    platforms the command must say that they differ, not pass."""
    from cockpit.game import checks
    from cockpit.game.ring import platform_name
    code = run("game", "check")
    out = capsys.readouterr().out
    if platform_name() == "Linux-x86_64":
        assert code == 0 and "this machine matches the ladder's physics: 50 of 50" in out
    else:
        assert code == 1 and "does NOT match the ladder's physics (Linux-x86_64)" in out
    # the check itself, on any platform: it passes against this machine's own fights and notices one changed turn
    own = checks.ladder_reference()
    assert checks.machine_check(own)["identical"] == 50
    own["fights"]["random-3"]["turns"][2] = "0" * 16
    res = checks.machine_check(own)
    assert res["identical"] == 49 and res["different"] == [{"fight": "random-3", "first_turn": 3, "same_winner": True}]
    own["engine"] = "mujoco 0.0.1"
    res = checks.machine_check(own)
    assert not res["same_engine"] and "not compared" in checks.machine_check_line(res)


def test_teacher_search_with_rings_writes_the_same_file(tmp_path, capsys):
    args = ("teacher", "search", "--opponent", "random:1", "--opening", "far", "--corner", "blue", "--population", "16",
            "--elite", "4", "--generations", "3")
    assert run(*args, "--out", "one") == 0 and run(*args, "--out", "many", "--rings", "3") == 0
    one = json.load(open("one/random-1_far_blue_0.json"))
    assert json.load(open("many/random-1_far_blue_0.json")) == one


def test_teacher_search_grid_on_one_pool(tmp_path, capsys):
    assert run("teacher", "search", "--opponent", "standing", "standing+random:1,2", "--opening", "close", "far",
               "--corner", "red", "blue", "--seed", "0", "1", "--population", "8", "--elite", "2", "--generations", "2",
               "--rings", "4", "--out", "grid") == 0
    files = sorted(os.listdir("grid"))
    assert len(files) == 16 and "standing-random-1-2_far_blue_1.json" in files
    assert capsys.readouterr().out.count("best value") == 16
    # an interrupted command, started again: finished searches are kept as they are, the missing ones are run
    kept = {f: (os.path.getmtime("grid/" + f), open("grid/" + f).read()) for f in files}
    for f in files[5:8]:
        os.remove("grid/" + f)
    args = ("teacher", "search", "--opponent", "standing", "standing+random:1,2", "--opening", "close", "far",
            "--corner", "red", "blue", "--seed", "0", "1", "--elite", "2", "--generations", "2", "--rings", "4", "--out", "grid")
    assert run(*args, "--population", "8") == 0
    assert {f: open("grid/" + f).read() for f in files} == {f: text for f, (_, text) in kept.items()}
    assert all((os.path.getmtime("grid/" + f) == kept[f][0]) == (f not in files[5:8]) for f in files)
    with pytest.raises(ValueError, match="other settings"):                   # the same folder with another search size
        main([*args, "--population", "10"])
    capsys.readouterr()
    mix = json.load(open("grid/standing-random-1-2_far_blue_1.json"))
    assert mix["opponent"] == "standing+random:1,2" and mix["history"][-1]["evaluated"] <= 16


def test_training_commands(tmp_path, capsys):
    assert run("teacher", "search", "--opponent", "standing", "--opening", "close", "--population", "16", "--elite", "4",
               "--generations", "3", "--out", "teacher") == 0
    assert os.path.exists("teacher/standing_close_red_0.json")
    code = run("teacher", "sanity", "teacher/*.json", "--out", "sanity.json")
    report = json.load(open("sanity.json"))
    assert report["sequences"][0]["random_bouts"] == 30 and report["summary"]["floor"] == 15
    assert code == (0 if report["summary"]["random_wins_median"] >= 15 else 1)
    assert run("dataset", "--teacher", "teacher/*.json", "--out", "d/v1.jsonl", "--top-k", "2") == 0
    stats = json.load(open("d/v1.jsonl.stats.json"))
    assert stats["examples"] == sum(1 for _ in open("d/v1.jsonl")) > 0
    with pytest.raises(FileNotFoundError):
        main(["dataset", "--teacher", "nothing/*.json"])


def test_weigh_in_command_rejects_a_bad_file(tmp_path, capsys):
    os.mkdir("fighters")
    open("fighters/Bad Name.yaml", "w").write("name: x\n")
    assert run("weigh-in", "fighters/Bad Name.yaml", "--out", "w") == 1
    assert "REJECTED" in open("w/Bad Name.md").read() and json.load(open("w/Bad Name.json"))["passed"] is False


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for cmd in ("play", "bout", "replay", "game", "sounds", "teacher", "dataset", "sft", "rl", "eval", "weigh-in", "card"):
        assert cmd in out
    assert "ring" not in out.split()


def test_a_command_module_that_is_not_installed_adds_no_command_and_a_broken_one_is_an_error(monkeypatch):
    import cockpit.cli as cli
    monkeypatch.setattr(cli, "COMMAND_MODULES", ("train.cli", "nowhere.cli", "ladder.no_such_cli"))
    choices = cli.build_parser()._subparsers._group_actions[0].choices
    assert "teacher" in choices and "bout" in choices

    def needs_a_package_that_is_missing(full):
        raise ModuleNotFoundError("No module named 'starlette'", name="starlette")
    monkeypatch.setattr(cli.importlib, "import_module", needs_a_package_that_is_missing)
    with pytest.raises(ModuleNotFoundError, match="starlette"):
        cli.build_parser()
