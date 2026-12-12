"""Training-kit commands: teacher, dataset, sft, eval, rl."""
import json

from .. import OPENINGS


def _teacher_search(a):
    from ..fighters import teacher
    from ..game.pool import make_pool
    pool = make_pool(rings=a.rings)
    try:                     # several values of an option: every combination, one after another, on the same games
        for opponent in a.opponent:
            for opening in a.opening:
                for corner in a.corner:
                    for seed in a.seed:
                        path, res = teacher.search_to_file(
                            pool, a.out, opponent, opening, ["red", "blue"].index(corner), seed,
                            population=a.population, elite=a.elite, generations=a.generations)
                        print("%s: best value %.1f" % (path, res["best"][0]["value"]), flush=True)
    finally:
        pool.close()


def _teacher_sanity(a):
    from ..fighters import teacher
    from ..game.bout import write_json
    from ..game.pool import make_pool
    from .make_dataset import expand
    pool = make_pool(rings=a.rings)
    try:
        rows = teacher.sanity(pool, expand(a.files))
    finally:
        pool.close()
    for r in rows:
        print("%-40s vs standing %+8.0f   vs random %d of %d" % (r["file"], r["margin_vs_standing"], r["random_wins"],
                                                                 r["random_bouts"]))
    s = teacher.sanity_summary(rows)
    if a.out:
        write_json(a.out, {"summary": s, "sequences": rows}, indent=1)
    print("%d sequences against %d unseen random opponents each: weakest beats %d, median %g; %d of %d beat standing" % (
        s["sequences"], s["random_bouts"], s["random_wins_min"], s["random_wins_median"], s["beat_standing"], s["sequences"]))
    print("median %g is %s the floor of %g: %s" % (s["random_wins_median"], "at or above" if s["passed"] else "below",
                                                 s["floor"], "passed" if s["passed"] else "NOT passed"))
    return 0 if s["passed"] else 1


def _dataset(a):
    from ..game.bout import write_json
    from ..game.pool import make_pool
    from .make_dataset import build, expand, write_jsonl
    pool = make_pool(rings=a.rings)
    try:
        rows, stats = build(pool, expand(a.teacher), top_k=a.top_k)
    finally:
        pool.close()
    write_jsonl(a.out, rows)
    write_json(a.out + ".stats.json", stats, indent=1)
    print("wrote %d examples to %s" % (len(rows), a.out))


def _sft(a):
    from . import sft
    s = sft.train(a.base, a.data, a.out, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, lora_r=a.lora_r,
                  device=a.device, max_steps=a.max_steps, seed=a.seed, val_fraction=a.val_fraction)
    groups = set(s["val_groups"])
    hits, n = sft.exact_match(a.out, a.data, groups=groups)
    print("the saved fighter reproduces %d of %d sampled training moves exactly" % (hits, n))
    hits, n = sft.exact_match(a.out, a.data, groups=groups, held_out=True)
    print("and %d of %d sampled moves from the %d held-out searches" % (hits, n, len(groups)))


def _eval(a):
    from ..fighters import load_fighter
    from ..fighters.processes import ModelProcesses
    from ..game.bout import write_json
    from ..game.pool import make_pool
    from .eval import evaluate
    workers, pool = ModelProcesses(a.model_processes), make_pool(rings=a.rings)
    try:
        fighter = workers.wrap(load_fighter(a.fighter))
        res = evaluate(pool, fighter, seeds=a.seeds)
    finally:
        pool.close()
        workers.close()
    res["fighter"] = {"spec": a.fighter, "revision": fighter.revision, "parameters": getattr(fighter, "params", None),
                      "dtype": getattr(fighter, "dtype", None)}      # the number format the fighter played in
    if a.out:
        write_json(a.out, res, indent=1)
    print(json.dumps({k: res[k]["summary"] for k in ("standing", "random")}))


def _rl(a):
    from dataclasses import fields

    from ..game.pool import make_pool
    from . import rl
    if a.export:
        params = rl.export_checkpoint(a.start, a.export, a.out, revision=a.revision)
        print("wrote %s (%d parameters)" % (a.out, params))
        return
    settings = rl.Settings(**{f.name: getattr(a, f.name) for f in fields(rl.Settings)})
    rings = make_pool(rings=a.rings)
    try:
        s = rl.train(a.start, a.out, rings, settings, updates=a.updates, minutes=a.minutes, eval_every=a.eval_every,
                     eval_seeds=a.eval_seeds, checkpoint_every=a.checkpoint_every, device=a.device, revision=a.revision,
                     stall_factor=a.stall_factor, log=lambda line: print(line, flush=True))
    finally:
        rings.close()
    keys = ("updates", "fights", "wall_seconds", "first_evaluation", "last_evaluation")
    print(json.dumps({k: s[k] for k in keys}))


def add_commands(sub):
    rings_help = "fights played side by side, one worker process each; the result does not depend on this number"
    t = sub.add_parser("teacher", help="search for good move sequences").add_subparsers(dest="teacher_cmd", required=True)
    p = t.add_parser("search", help="one search, or every combination when an option gets several values")
    p.add_argument("--opponent", nargs="+", default=["standing"],
                   help="standing | random:<seed>[,<seed>...] | teacher:<file>, joined with + for a mix")
    p.add_argument("--opening", nargs="+", default=["standard"], choices=sorted(OPENINGS))
    p.add_argument("--corner", nargs="+", default=["red"], choices=["red", "blue"])
    p.add_argument("--seed", nargs="+", type=int, default=[0])
    p.add_argument("--population", type=int, default=64)
    p.add_argument("--elite", type=int, default=8)
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--out", default="teacher")
    p.add_argument("--rings", type=int, default=1, help=rings_help)
    p.set_defaults(fn=_teacher_search)
    p = t.add_parser("sanity", help="report how the teacher sequences do against opponents their search never met")
    p.add_argument("files", nargs="+")
    p.add_argument("--out")
    p.add_argument("--rings", type=int, default=1, help=rings_help)
    p.set_defaults(fn=_teacher_sanity)

    p = sub.add_parser("dataset", help="replay teacher sequences into training pairs")
    p.add_argument("--teacher", nargs="+", default=["teacher/*.json"])
    p.add_argument("--out", default="datasets/v1.jsonl")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--rings", type=int, default=1, help=rings_help)
    p.set_defaults(fn=_dataset)

    p = sub.add_parser("sft", help="fine-tune a base model on a dataset")
    p.add_argument("--base", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--data", default="datasets/v1.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--val-fraction", type=float, default=0.125, help="share of whole teacher searches held out")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--device")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=_sft)

    p = sub.add_parser("eval", help="play a fighter against the house fighters")
    p.add_argument("fighter", help="<hf repo or folder>[@revision]")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out")
    p.add_argument("--rings", type=int, default=1, help=rings_help)
    p.add_argument("--model-processes", type=int, default=1, help="worker processes that compute the fighter's moves, "
                   "COCKPIT_THREADS cores each (8 unless set)")
    p.set_defaults(fn=_eval)

    from .rl import Settings
    d = Settings()
    p = sub.add_parser("rl", help="reinforcement learning in the game, from a base model or an SFT fighter")
    p.add_argument("--start", default="HuggingFaceTB/SmolLM2-360M-Instruct", help="folder or Hub repository to start from")
    p.add_argument("--revision", help="commit of a Hub repository to start from (a folder has none)")
    p.add_argument("--out", required=True)
    p.add_argument("--rings", type=int, default=8, help="fights played side by side, one worker process each")
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--minutes", type=float, help="stop starting updates after this much wall time")
    p.add_argument("--fights", type=int, default=d.fights, help="fights per update")
    p.add_argument("--opponents", default=d.opponents, help="shares of standing, random and self (frozen earlier copies)")
    p.add_argument("--reward-scale", type=float, default=d.reward_scale, help="damage points that make a reward of 1")
    p.add_argument("--reward-clip", type=float, default=d.reward_clip, help="largest reward of one turn, either sign")
    p.add_argument("--win-bonus", type=float, default=d.win_bonus)
    p.add_argument("--still-penalty", type=float, default=d.still_penalty, help="for a fight with every joint held throughout")
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--entropy-coef", type=float, default=d.entropy_coef)
    p.add_argument("--kl-coef", type=float, default=d.kl_coef, help="penalty for moving away from the starting model")
    p.add_argument("--max-grad-norm", type=float, default=d.max_grad_norm)
    p.add_argument("--update-batch", type=int, default=d.update_batch,
                   help="rows per backward pass: sets the GPU memory, not the result")
    p.add_argument("--snapshot-every", type=int, default=d.snapshot_every)
    p.add_argument("--snapshots-kept", type=int, default=d.snapshots_kept)
    p.add_argument("--lora-r", type=int, default=d.lora_r)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--eval-every", type=int, default=25, help="updates between greedy evaluations")
    p.add_argument("--eval-seeds", type=int, default=10, help="random opponents per opening and corner in an evaluation")
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--stall-factor", type=float, default=10.0, help="exit 3 when no step finishes in this many update times")
    p.add_argument("--device")
    p.add_argument("--export", metavar="CHECKPOINT", help="train nothing: turn this checkpoint-<update> folder of a run "
                   "that began from --start into the fighter folder --out")
    p.set_defaults(fn=_rl)
