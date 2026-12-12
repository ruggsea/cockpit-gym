"""`cockpit ...` command line: the game itself here; the training kit, the weigh-in and the rest from their folders."""
import argparse
import importlib
import json
import sys

from . import OPENINGS

# Each adds its commands when its code is installed; a copy of the package without one of them simply lacks its commands.
COMMAND_MODULES = ("train.cli", "ladder.cli")


def _optional(name):
    full = __package__ + "." + name
    try:
        return importlib.import_module(full)
    except ModuleNotFoundError as e:
        if e.name and (full + ".").startswith(e.name + "."):      # the module itself, or its package, is not there
            return None
        raise                                                      # it is there and one of its own imports is missing


def _play(a):
    from .game.server import serve
    if not a.no_browser:
        import threading
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open("http://localhost:%d" % a.port)).start()
    serve(a.port, "0.0.0.0" if a.lan else "127.0.0.1")
    return 0


def _bout(a):
    from .fighters import load_fighter
    from .game.bout import play_bout, write_json
    from .game.film import films
    from .game.ring import Ring
    red, blue = load_fighter(a.red), load_fighter(a.blue)
    rec = play_bout(Ring(), red, blue, a.opening, a.id)
    if a.film:
        rec["replay_verified"] = films([(rec, a.film, (red.slug.upper(), blue.slug.upper()))])[0]
        rec["replay"] = a.film
    if a.out:
        write_json(a.out, rec, indent=1)
    print(json.dumps({k: rec[k] for k in ("damage_taken", "winner", "passive", "end", "replay_verified")}))
    return 0


def _replay(a):
    """Play a stored fight again from its moves: says whether it came out the same, and films it with --out."""
    from .game.bout import read_json, resimulate, verify
    from .game.film import films
    from .game.ring import Ring, engine_name, platform_name
    rec = read_json(a.record)
    same = verify(rec, resimulate(Ring(), rec))
    if a.out:
        same = films([(rec, a.out, (rec["red"]["slug"].upper(), rec["blue"]["slug"].upper()))])[0] and same
    print("%s: the replay %s the record (played on %s, %s; this machine is %s, %s)" % (
        rec["id"], "gave" if same else "DID NOT give", rec["platform"], rec["engine"], platform_name(), engine_name()))
    return 0 if same else 1


def _check(a):
    """Does this machine play the ladder's fights the same way, bit for bit?"""
    from .game.bout import write_json
    from .game.checks import LADDER_PHYSICS, ladder_reference, machine_check, machine_check_line
    if a.write:
        write_json(LADDER_PHYSICS, ladder_reference(), indent=0)
        print("wrote", LADDER_PHYSICS)
        return 0
    res = machine_check()
    print(machine_check_line(res))
    for d in res["different"][:a.show]:
        print("  %s differs from turn %d, %s winner" % (d["fight"], d["first_turn"], "same" if d["same_winner"] else "OTHER"))
    return 0 if res["same_engine"] and not res["different"] else 1


def _exact(a):
    from .game.bout import read_json, write_json
    from .game.checks import exactness
    res = exactness(a.random, a.ko, a.rings, a.history, read_json(a.reference) if a.reference else None)
    if a.save:
        write_json(a.save, {k: res[k] for k in ("platform", "engine", "fights", "results")})
    summary = {k: v for k, v in res.items() if k != "results"}
    print(json.dumps(summary, indent=1))
    if a.out:
        write_json(a.out, summary, indent=1)
    print("EXACT" if res["ok"] else "NOT EXACT")
    return 0 if res["ok"] else 1


def _bench(a):
    from .game.bout import write_json
    from .game.checks import bench, split
    parts = split()
    print("one fight, seconds: %s" % json.dumps(parts))
    rows = bench([int(x) for x in a.processes.split(",")], a.fights_each)
    if a.out:
        write_json(a.out, {"split": parts, "pool": rows}, indent=1)
    return 0


def _sounds(a):
    from .game import chicken_sounds
    ev = chicken_sounds.demo_events()
    chicken_sounds.build_soundtrack(ev, ev[-1]["t"] + 2.0, a.demo)
    print("wrote", a.demo)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="cockpit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("play", help="play the game in the browser: against the computer, two players, or watch")
    p.add_argument("--port", type=int, default=8811)
    p.add_argument("--lan", action="store_true", help="listen on every interface, for a second computer")
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=_play)
    p = sub.add_parser("bout", help="one fight between two fighters")
    p.add_argument("--red", required=True, help="standing | random | <hf repo or folder>[@revision]")
    p.add_argument("--blue", required=True)
    p.add_argument("--opening", default="standard", choices=sorted(OPENINGS))
    p.add_argument("--id", default="manual")
    p.add_argument("--out", help="write the fight record here")
    p.add_argument("--film", help="also film the fight to this mp4")
    p.set_defaults(fn=_bout)
    p = sub.add_parser("replay", help="play a stored fight again from its record; with --out, film it")
    p.add_argument("record")
    p.add_argument("--out", help="write the video here (mp4)")
    p.set_defaults(fn=_replay)
    game = sub.add_parser("game", help="checks of the game: this machine against the ladder, exactness, speed")
    g = game.add_subparsers(dest="game_cmd", required=True)
    p = g.add_parser("check", help="play 50 fixed fights and compare them with the ladder's physics")
    p.add_argument("--show", type=int, default=5, help="list this many differing fights")
    p.add_argument("--write", action="store_true", help="maintainers: store this machine's fights as the ladder's")
    p.set_defaults(fn=_check)
    p = g.add_parser("exact", help="prove that the same moves give the same fight, bit for bit")
    p.add_argument("--random", type=int, default=200, help="fights of random moves")
    p.add_argument("--ko", type=int, default=50, help="stored fights with knockouts and torn-off parts")
    p.add_argument("--rings", type=int, default=4, help="worker processes of the pool that is compared")
    p.add_argument("--history", type=int, default=300, help="fights one ring plays before it is compared")
    p.add_argument("--save", help="write this machine's fights here, to compare on another machine")
    p.add_argument("--reference", help="fights written by --save on another machine")
    p.add_argument("--out", help="write the comparison here")
    p.set_defaults(fn=_exact)
    p = g.add_parser("bench", help="fights per second for each number of worker processes, and where a fight's time goes")
    p.add_argument("--processes", default="1,8", help="comma separated")
    p.add_argument("--fights-each", type=int, default=20)
    p.add_argument("--out")
    p.set_defaults(fn=_bench)
    p = sub.add_parser("sounds", help="audition the chicken sounds without a fight")
    p.add_argument("--demo", required=True, metavar="OUT.wav")
    p.set_defaults(fn=_sounds)

    for name in COMMAND_MODULES:
        mod = _optional(name)
        if mod:
            mod.add_commands(sub)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
