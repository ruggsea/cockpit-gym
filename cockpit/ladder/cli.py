"""The commands of an entrant: weigh-in (the checks a fighter must pass) and card (its model card)."""
import os


def _weigh_in(a):
    # the referee's ring for all files; with --rings, a pool for the sparring
    from ..fighters.processes import ModelProcesses
    from ..game.bout import write_json
    from ..game.pool import make_pool
    from ..game.ring import Ring
    from .roster import RosterError, load_entry, load_roster
    from .weighin import report, weigh_in_many
    pool, workers = make_pool(rings=a.rings) if a.rings > 1 else None, ModelProcesses(a.model_processes)
    status, ring = 0, Ring()
    try:
        for path in a.files:
            slug = os.path.splitext(os.path.basename(path))[0]
            try:
                entry = load_entry(path, a.allow_local)
                load_roster(os.path.dirname(path) or ".", a.allow_local)       # duplicate names across the roster
            except RosterError as e:
                w = {"schema": "weighin/1", "slug": slug, "name": slug, "hf_repo": "?", "revision": "?", "class": "?",
                     "passed": False, "checks": [{"name": "roster entry", "ok": False, "detail": str(e)}]}
            else:
                w = weigh_in_many([entry], ring, pool=pool, workers=workers)[slug][0]
            os.makedirs(a.out, exist_ok=True)
            write_json(os.path.join(a.out, slug + ".json"), w, indent=1)
            md = report(w)
            with open(os.path.join(a.out, slug + ".md"), "w") as f:
                f.write(md)
            print(md)
            status = status or (0 if w["passed"] else 1)
    finally:
        try:
            workers.close()
        finally:
            if pool:
                pool.close()
    return status


def _card(a):
    from .card import fighter_card
    print(fighter_card(a.name, a.run, a.eval, a.ratings, a.slug))


def add_commands(sub):
    p = sub.add_parser("card", help="write a fighter's Hugging Face model card from its result files")
    p.add_argument("--name", required=True)
    p.add_argument("--run", required=True, help="folder written by cockpit sft")
    p.add_argument("--eval", required=True, help="file written by cockpit eval --out")
    p.add_argument("--ratings", help="a ratings file, once the fighter has fought")
    p.add_argument("--slug", help="the fighter's slug in the ratings file")
    p.set_defaults(fn=_card)

    p = sub.add_parser("weigh-in", help="accept or reject fighter files")
    p.add_argument("files", nargs="+", help="fighters/<slug>.yaml")
    p.add_argument("--out", default="weighin_out")
    p.add_argument("--allow-local", action="store_true", help="accept `revision: local` with a folder (dry runs)")
    p.add_argument("--rings", type=int, default=1, help="rings (worker processes) for the sampled observations and the sparring "
                   "bouts; every sparring bout is still played again by the referee")
    p.add_argument("--model-processes", type=int, default=1, help="worker processes that compute the sparring moves")
    p.set_defaults(fn=_weigh_in)
