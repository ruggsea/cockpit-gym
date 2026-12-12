"""Reinforcement learning in the game: REINFORCE with a baseline on the fighter's own fights.

One update:
  1. rollout   play `fights` fights at once on a pool of rings (game/pool.py). Each turn all observations go through the model
               in one batch and every move is SAMPLED from the model (policy.py), not the most likely one.
  2. reward    per turn, the change in (damage dealt - damage taken) / reward_scale; at the last turn a bonus
               for a win and a penalty for never having moved a joint. `turn_rewards` is the exact rule.
  3. return    discounted sum of the rewards from that turn to the end of the fight.
  4. update    advantage = return - mean return of that turn across the batch, then normalised over the batch.
               loss = -mean(advantage * log p(move)) - entropy_coef * mean(entropy) [+ kl_coef * KL to the start].
               log p(move) is computed again with gradients; one optimiser step per batch of fights.

Opponents are the standing chicken, random chickens with fresh seeds, and frozen earlier copies of the
learner. The learner plays both corners and all three openings. LoRA weights are trained (same settings as
sft.py) and merged before saving, so the output folder loads like any fighter. The evaluation during training
is the one of `cockpit eval` (eval.py), with the policy's most likely move.
"""
import json
import os
import random
import statistics
import sys
import threading
import time
from dataclasses import asdict, dataclass

from .. import N_TURNS, OPENINGS
from ..fighters.scripted import Random, Standing
from ..game.obs import observe
from ..game.ring import score_bout
from ..moves import N_JOINTS, N
from .eval import evaluate
from .sft import code_commit, lora_config, pick_device, sha256_of

TRAIN_SEED_BASE = 1_000_000     # random opponents in training: never the evaluation's (100...) or a teacher's (< 100)
HOLD = "3"


@dataclass
class Settings:
    fights: int = 64                    # fights per update
    opponents: str = "standing=1,random=2,self=1"     # shares of each kind of opponent
    reward_scale: float = 1000.0        # damage points that make a reward of 1
    reward_clip: float = 5.0            # a turn's reward is cut to [-clip, +clip] (damage has a long tail)
    win_bonus: float = 1.0              # added at the last turn of a won fight
    still_penalty: float = 1.0          # subtracted at the last turn of a fight in which the fighter held every joint
    gamma: float = 0.97                 # discount per turn
    lr: float = 3e-5
    entropy_coef: float = 0.01          # weight of the entropy of a whole move (26 digits)
    kl_coef: float = 0.0                # weight of KL(current || starting model) per move
    max_grad_norm: float = 1.0
    update_batch: int = 4               # (observation, move) rows per backward pass; sets the memory, not the result
    snapshot_every: int = 10            # updates between frozen copies of the learner for self-play
    snapshots_kept: int = 5
    lora_r: int = 16
    seed: int = 0


def parse_mix(text):
    """'standing=1,random=2,self=1' -> {'standing': 1.0, 'random': 2.0, 'self': 1.0}"""
    mix = {k.strip(): float(v) for k, _, v in (item.partition("=") for item in text.split(","))}
    unknown = set(mix) - {"standing", "random", "self"}
    if unknown or not mix or min(mix.values()) < 0 or sum(mix.values()) <= 0:
        raise ValueError("opponents must be shares of standing, random and self, got %r" % text)
    return mix


def make_plan(n, mix, first_seed, rng):
    """n fights: openings and corners in turn, opponent kinds in the shares of `mix` (shuffled), a fresh seed each."""
    total = sum(mix.values())
    kinds = [k for k, w in mix.items() for _ in range(round(n * w / total))]
    kinds = (kinds + [max(mix, key=mix.get)] * n)[:n]
    rng.shuffle(kinds)
    return [{"opening": list(OPENINGS)[i % len(OPENINGS)], "corner": (i // len(OPENINGS)) % 2, "opponent": kinds[i],
             "seed": first_seed + i} for i in range(n)]


def rollout(policy, rings, plan, self_weights=None):
    """Play the planned fights, `len(rings)` at a time. Returns one record per fight: the plan entry plus, per turn,
    the learner's prompt (token ids), its move (text and tokens), the move's log-probability, the opponent's
    move and the damage of both fighters after the turn."""
    fights = []
    for at in range(0, len(plan), len(rings)):
        wave = [dict(f, prompts=[], tokens=[], logp=[], moves=[], their=[], damage=[]) for f in plan[at:at + len(rings)]]
        house = [Standing() if f["opponent"] == "standing" else Random(seed=f["seed"]) if f["opponent"] == "random"
                 else None for f in wave]
        states, done = rings.reset([f["opening"] for f in wave]), [False] * len(wave)
        for turn in range(1, N_TURNS + 1):
            live = [i for i in range(len(wave)) if not done[i]]
            prompts = policy.encode([observe(states[i], wave[i]["corner"], turn) for i in live])
            mine, tokens, logp = policy.act(prompts)
            theirs = {i: house[i].move(None) for i in live if house[i]}
            mirror = [i for i in live if not house[i]]
            if mirror:                                  # self-play: a frozen copy sees the other corner and samples
                with policy.borrowed(self_weights):
                    replies = policy.act(policy.encode([observe(states[i], 1 - wave[i]["corner"], turn) for i in mirror]))[0]
                theirs.update(zip(mirror, replies))
            pairs = [None] * len(wave)
            for k, i in enumerate(live):
                f = wave[i]
                pairs[i] = (mine[k], theirs[i]) if f["corner"] == 0 else (theirs[i], mine[k])
                f["prompts"].append(prompts[k]), f["tokens"].append(tokens[k].tolist())
                f["logp"].append(float(logp[k])), f["moves"].append(mine[k]), f["their"].append(theirs[i])
            states, done = rings.step(pairs)
            for i in live:
                wave[i]["damage"].append([float(x) for x in states[i].damage])
            if all(done):
                break
        fights += wave
    return fights


def stood_still(moves):
    """True when the fighter held every one of its 24 joints on every turn (grips do not count)."""
    return all(m[:N_JOINTS] == HOLD * N_JOINTS for m in moves)


def turn_rewards(damage, corner, moves, s):
    """The reward of each turn of one fight. `damage[t]` = [red, blue] damage taken after turn t + 1.

    margin(t) = (damage the opponent took - damage the fighter took) / reward_scale, 0 before the first turn
    reward(t) = margin(t) - margin(t - 1), cut to [-reward_clip, +reward_clip]
    last turn: + win_bonus if the fighter took less damage than the opponent
               - still_penalty if the fighter held all 24 joints on every turn
    """
    margin = [0.0] + [(d[1 - corner] - d[corner]) / s.reward_scale for d in damage]
    rewards = [max(-s.reward_clip, min(s.reward_clip, b - a)) for a, b in zip(margin, margin[1:])]
    if score_bout(damage[-1]) == corner:
        rewards[-1] += s.win_bonus
    if stood_still(moves):
        rewards[-1] -= s.still_penalty
    return rewards


def returns_to_go(rewards, gamma):
    out, g = [], 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    return out[::-1]


def advantages(returns):
    """returns: per fight, the return of each turn. Baseline: the mean return of that turn across the batch.
    The advantages are then shifted and scaled to mean 0 and standard deviation 1 over the whole batch."""
    turns = max(len(g) for g in returns)
    baseline = [statistics.fmean(g[t] for g in returns if len(g) > t) for t in range(turns)]
    adv = [[x - baseline[t] for t, x in enumerate(g)] for g in returns]
    flat = [x for g in adv for x in g]
    mean, sd = statistics.fmean(flat), statistics.pstdev(flat)
    return [[(x - mean) / (sd + 1e-8) for x in g] for g in adv]


def update(policy, opt, fights, s):
    """One REINFORCE step on a batch of fights. Returns the numbers that go into the log."""
    torch = policy.torch
    returns = [returns_to_go(turn_rewards(f["damage"], f["corner"], f["moves"], s), s.gamma) for f in fights]
    rows = [(f["prompts"][t], f["tokens"][t], a, f["logp"][t])
            for f, adv in zip(fights, advantages(returns)) for t, a in enumerate(adv)]
    opt.zero_grad()
    loss_sum = entropy_sum = kl_sum = gap = 0.0
    tokens = 0
    clock = policy.clock
    for at in range(0, len(rows), s.update_batch):
        prompts, moves, adv, old_logp = zip(*rows[at:at + s.update_batch])
        with clock("forward"):
            if s.kl_coef:                               # the starting model's distributions: the same model, LoRA off
                with torch.no_grad(), policy.model.disable_adapter():
                    start = policy.score(prompts, moves)[2]
            logp, entropy, dists = policy.score(prompts, moves)
            loss = -(torch.tensor(adv, device=logp.device) * logp).sum() - s.entropy_coef * entropy.sum()
            if s.kl_coef:
                kl = sum((d.exp() * (d - d0)).sum() for d, d0 in zip(dists, start))     # KL(current || start), summed over rows
                loss = loss + s.kl_coef * kl
                kl_sum += float(kl.detach())
        with clock("backward"):
            (loss / len(rows)).backward()               # gradients add up over the chunks: one step per batch
            loss_sum, entropy_sum = loss_sum + float(loss.detach()), entropy_sum + float(entropy.detach().sum())
        gap = max(gap, float((logp.detach().cpu() - torch.tensor(old_logp)).abs().max()))
        tokens += sum(len(p) + N for p in prompts)
    with clock("optimiser"):
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.trainable, s.max_grad_norm))
        opt.step()
    policy.stale = True                                 # the weights moved: the copy that chooses moves is out of date
    return {"train_loss": loss_sum / len(rows), "entropy_per_digit": entropy_sum / len(rows) / N, "grad_norm": grad_norm,
            "kl_per_move": kl_sum / len(rows), "logp_gap": gap, "mean_return": statistics.fmean(g[0] for g in returns),
            "train_tokens": tokens}


def summarise(fights):
    """Shares of wins, draws and losses, fights in which the fighter held every joint (`still`), fights in which
    nobody took damage (`no_damage`, what a fight record calls passive), and the mean damage margin."""
    n = len(fights)
    won = [score_bout(f["damage"][-1]) for f in fights]
    return {"fights": n,
            "win": sum(w == f["corner"] for w, f in zip(won, fights)) / n, "draw": sum(w is None for w in won) / n,
            "loss": sum(w == 1 - f["corner"] for w, f in zip(won, fights)) / n,
            "still": sum(stood_still(f["moves"]) for f in fights) / n,
            "no_damage": sum(sum(f["damage"][-1]) == 0 for f in fights) / n,
            "margin": statistics.fmean(f["damage"][-1][1 - f["corner"]] - f["damage"][-1][f["corner"]] for f in fights)}


def by_opponent(fights):
    return {k: summarise([f for f in fights if f["opponent"] == k]) for k in sorted({f["opponent"] for f in fights})}


class Greedy:
    """The policy as a fighter, for eval.evaluate: the most likely move, which is what the referee decodes.
    It keeps every (prompt, move) it gave, for the comparison with the saved fighter."""
    slug, revision, timed = "learner", "in training", False

    def __init__(self, policy):
        self.policy, self.asked = policy, []

    def move(self, obs):
        prompt = self.policy.encode([obs])[0]
        move = self.policy.act([prompt], greedy=True)[0][0]
        self.asked.append((prompt, move))
        return move


class StallGuard(threading.Thread):
    """Ends the process (exit code 3) when no step finishes within `factor` x the median update time
    (at least `floor` seconds), or within `first` seconds before the first update has finished."""

    def __init__(self, factor=10.0, first=1800.0, floor=120.0, poll=5.0, on_stall=None):
        super().__init__(daemon=True)
        self.factor, self.first, self.floor, self.poll = factor, first, floor, poll
        self.on_stall = on_stall or self._exit
        self.updates, self.last, self.stopped = [], time.monotonic(), threading.Event()

    def beat(self, update_seconds=None):
        """Call after every finished step; pass the duration when the step was an update."""
        if update_seconds is not None:
            self.updates.append(update_seconds)
        self.last = time.monotonic()

    def limit(self):
        return max(self.floor, self.factor * statistics.median(self.updates)) if self.updates else self.first

    def run(self):
        while not self.stopped.wait(self.poll):
            waited = time.monotonic() - self.last
            if waited > self.limit():
                self.on_stall("no step finished for %.0f s (limit %.0f s): stalled" % (waited, self.limit()))
                return

    def _exit(self, message):
        print("STALL: " + message, file=sys.stderr, flush=True)
        os._exit(3)


def load_model(start, device, s, revision=None):
    """Tokenizer and model in float32, with LoRA matrices added. Dropout stays off (eval mode) so that the
    policy that is updated is the policy that played."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..fighters.hf_text import n_threads
    torch.set_num_threads(n_threads())              # COCKPIT_THREADS, default 8: never all the cores of the machine
    tok = AutoTokenizer.from_pretrained(start, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(start, revision=revision, trust_remote_code=False,
                                                 torch_dtype=torch.float32).to(device)
    from peft import get_peft_model
    return tok, get_peft_model(model, lora_config(s.lora_r)).eval()


def save_fighter(model, tok, out_dir):
    """The fighter as a plain model folder: LoRA merged into the weights, safetensors, tokenizer beside it."""
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    return sum(p.numel() for p in merged.parameters())


def export_checkpoint(start, checkpoint, out_dir, revision=None):
    """Turn a LoRA checkpoint written during training into a fighter folder."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(start, revision=revision, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(start, revision=revision, trust_remote_code=False, torch_dtype=torch.float32)
    return save_fighter(PeftModel.from_pretrained(base, checkpoint), tok, out_dir)


def same_moves(out_dir, asked, n=20):
    """How many of `n` evaluation observations the saved folder, loaded as the referee loads it, answers with
    the move the trained policy gave. `asked`: the (prompt, move) pairs of the last evaluation."""
    from ..fighters.hf_text import HFTextFighter
    fighter = HFTextFighter(out_dir, warm_up=False)
    rows = asked[::max(1, len(asked) // n)][:n]
    return sum(fighter._generate(prompt) == move for prompt, move in rows), len(rows)


def train(start, out_dir, rings, s=None, updates=100, minutes=None, eval_every=25, eval_seeds=10, checkpoint_every=25,
          device=None, revision=None, stall_factor=10.0, stall_first=1800.0, log=print):
    """Train `start` (a folder or Hub repository) on `rings` for `updates` updates, or until `minutes` have passed.
    Writes train_log.jsonl, checkpoint-<update>/, the merged fighter, train_summary.json and manifest.json."""
    import torch

    from .policy import Policy
    s = s or Settings()
    if s.fights < 2:
        raise ValueError("an update needs at least 2 fights: the baseline is the batch mean, so 1 fight teaches nothing")
    commit = code_commit()                          # asked first: a run that cannot name its commit stops before training
    device = device or pick_device()
    random.seed(s.seed), torch.manual_seed(s.seed)
    rng, mix = random.Random(s.seed), parse_mix(s.opponents)
    tok, model = load_model(start, device, s, revision)
    policy = Policy(model, tok, device)
    opt = torch.optim.AdamW(policy.trainable, lr=s.lr)
    snapshots = [policy.snapshot()]                 # the starting model is the first self-play opponent
    os.makedirs(out_dir, exist_ok=True)
    guard = StallGuard(factor=stall_factor, first=stall_first)
    guard.start()
    t0, fights_played, train_tokens, evals, done, clock = time.time(), 0, 0, [], 0, policy.clock
    with open(os.path.join(out_dir, "train_log.jsonl"), "w") as logf:
        def write(line):
            logf.write(json.dumps(line) + "\n")
            logf.flush()

        def run_eval(update_no):
            learner = Greedy(policy)
            res = {k: v["summary"] for k, v in evaluate(rings, learner, eval_seeds, log=lambda line: None).items()}
            evals.append({"update": update_no, **res})
            write({"update": update_no, "eval": res, "minutes": round((time.time() - t0) / 60, 2)})
            log("update %d greedy evaluation: %s" % (update_no, "; ".join(
                "vs %s %d wins %d draws %d losses in %d fights (%d with no damage)" % (
                    k, r["win"], r["draw"], r["loss"], r["bouts"], r["passive"]) for k, r in res.items())))
            guard.beat()
            return learner.asked

        asked = run_eval(0)
        for u in range(1, updates + 1):
            if minutes and time.time() - t0 > minutes * 60:
                log("time is up after %d updates" % done)
                break
            t1, before = time.time(), dict(clock.seconds)
            plan = make_plan(s.fights, mix, TRAIN_SEED_BASE + fights_played, rng)
            with clock("rollout"):                  # the game and the model; "moves" and "merge" are the model's part
                fights = rollout(policy, rings, plan, self_weights=rng.choice(snapshots))
            t2 = time.time()
            with clock("update"):                   # "forward", "backward" and "optimiser" are its parts
                stats = update(policy, opt, fights, s)
            t3 = time.time()
            done, fights_played, train_tokens = u, fights_played + len(fights), train_tokens + stats.pop("train_tokens")
            line = {"update": u, **summarise(fights), **stats, "by_opponent": by_opponent(fights),
                    "stage_seconds": clock.since(before),
                    "fights_per_second": round(len(fights) / (t2 - t1), 2), "minutes": round((t3 - t0) / 60, 2)}
            write(line)
            log("update %d: return %+.3f, win %.2f draw %.2f loss %.2f, still %.2f, entropy/digit %.3f, train loss %+.4f, "
                "grad %.3f, rollout %.1f s, update %.1f s, %.1f fights/s" % (
                    u, line["mean_return"], line["win"], line["draw"], line["loss"], line["still"], line["entropy_per_digit"],
                    line["train_loss"], line["grad_norm"], t2 - t1, t3 - t2, line["fights_per_second"]))
            guard.beat(t3 - t1)
            if u % s.snapshot_every == 0:
                snapshots = (snapshots + [policy.snapshot()])[-s.snapshots_kept:]
            if u % checkpoint_every == 0:
                model.save_pretrained(os.path.join(out_dir, "checkpoint-%d" % u))
            if u % eval_every == 0:
                asked = run_eval(u)
        if evals[-1]["update"] != done:
            asked = run_eval(done)
    guard.stopped.set()
    seconds, forward_tokens = time.time() - t0, policy.forward_tokens
    params = save_fighter(model, tok, out_dir)
    same, checked = same_moves(out_dir, asked)
    log("the saved fighter gives the trained policy's move on %d of %d evaluation observations" % (same, checked))
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else device
    summary = {"start": start, "updates": done, "fights": fights_played, "eval_fights_each": 6 + 6 * eval_seeds,
               "evaluations": evals, "first_evaluation": evals[0], "last_evaluation": evals[-1],
               "saved_fighter_same_moves": [same, checked], "parameters": params, "device": device, "hardware": hardware,
               "wall_seconds": round(seconds, 1), "evaluation_dtype": "float32",
               "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
               "training_tokens": train_tokens, "forward_tokens": forward_tokens,
               "estimated_flops": 6.0 * params * train_tokens + 2.0 * params * forward_tokens,
               "rings": len(rings), "settings": asdict(s)}
    with open(os.path.join(out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    weights = os.path.join(start, "model.safetensors")
    manifest = {"command": " ".join(sys.argv), "commit": commit, "seed": s.seed, "start": start,
                "start_revision": revision, "start_sha256": sha256_of(weights) if os.path.exists(weights) else None,
                "model_path": os.path.abspath(out_dir), "config": asdict(s), "device": device, "hardware": hardware,
                "wall_seconds": summary["wall_seconds"], "fights": fights_played, "training_tokens": train_tokens,
                "forward_tokens": forward_tokens, "estimated_flops": summary["estimated_flops"],
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return summary
