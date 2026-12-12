"""Reinforcement learning on a tiny, randomly initialised language model built here (no download); fights in the real game."""
import json
import math
import os
import random
import string
import time

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from cockpit.game.obs import observe  # noqa: E402
from cockpit.game.pool import make_pool  # noqa: E402
from cockpit.game.ring import Ring  # noqa: E402
from cockpit.moves import DIGITS, N_JOINTS, START_MOVE, N, is_legal  # noqa: E402
from cockpit.train import rl  # noqa: E402
from cockpit.train.policy import Policy  # noqa: E402
from tests.conftest import spec_state  # noqa: E402


def tiny_tokenizer():
    """One token per character, so each digit is a single token, as the referee needs. Also " 1" to " 4" as single
    tokens, the spaced forms the referee allows at the first position of a move (SmolLM2 has them too)."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    chars = ["<pad>", "<unk>"] + sorted(set(string.ascii_letters + string.digits + string.punctuation + " \n"))
    chars += [" " + d for d in DIGITS]
    t = Tokenizer(models.WordLevel({c: i for i, c in enumerate(chars)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split(Regex(r" [1-4]|[\s\S]"), "isolated")
    return transformers.PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", unk_token="<unk>")


def tiny_model(tok, seed=0):
    """A Llama-shaped model (the architecture of SmolLM2) with about 8,000 parameters."""
    torch.manual_seed(seed)
    config = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1024,
                                      pad_token_id=0, bos_token_id=None, eos_token_id=None)
    return transformers.AutoModelForCausalLM.from_config(config).eval()


@pytest.fixture
def policy():
    tok = tiny_tokenizer()
    return Policy(tiny_model(tok), tok, "cpu")


def prompts_of(policy, n=6):
    """Observations of different lengths, so that batches need padding."""
    obs = [observe(spec_state(), i % 2, 1 + i) for i in range(n)]
    return policy.encode([o + "x" * (3 * i) for i, o in enumerate(obs)])


def test_sampled_moves_use_only_digit_tokens(policy):
    plain, spaced = set(policy.later.tolist()), set(policy.first.tolist()) - set(policy.later.tolist())
    assert len(plain) == 4 and len(spaced) == 4 and sorted(policy.digit_of.values()) == sorted(DIGITS * 2)
    assert {policy.tok.decode([t]) for t in spaced} == {" " + d for d in DIGITS}
    prompts = prompts_of(policy, 12)
    for greedy in (False, True):
        moves, tokens, logp = policy.act(prompts, greedy=greedy)
        assert all(is_legal(m) for m in moves) and tokens.shape == (12, N)
        assert set(tokens[:, 0].tolist()) <= plain | spaced and set(tokens[:, 1:].flatten().tolist()) <= plain
        assert moves == ["".join(policy.tok.decode([t]).strip() for t in row) for row in tokens.tolist()]
        assert bool((logp < 0).all()) and bool((logp > N * math.log(1e-6)).all())
    torch.manual_seed(2)                                                   # the first position uses its larger set:
    firsts = {int(t) for _ in range(6) for t in policy.act(prompts)[1][:, 0]}
    assert firsts & spaced and firsts & plain                              # spaced and plain tokens are both drawn there
    assert policy.act(prompts, greedy=True)[0] == moves                    # greedy is deterministic
    torch.manual_seed(1)
    sampled = {policy.act(prompts[:1])[0][0] for _ in range(5)}
    assert len(sampled) > 1                                                # sampling is not


def test_the_cut_down_distribution_is_the_models_own_over_the_allowed_tokens(policy):
    """Position 1 of `score` against a plain forward pass of the whole model, renormalised over the four digits."""
    prompt = prompts_of(policy, 1)[0]
    move = policy.act([prompt])[1]
    with torch.no_grad():
        dists = policy.score([prompt], move)[2]
        logits = policy.model(input_ids=torch.tensor([prompt])).logits[0, -1]
    want = torch.log_softmax(logits[policy.first], dim=-1)
    assert torch.allclose(dists[0][0], want, atol=1e-5)
    assert torch.allclose(dists[0].exp().sum(-1), torch.ones(1), atol=1e-5)
    assert torch.allclose(dists[1].exp().sum(-1), torch.ones(1, N - 1), atol=1e-5)


def test_recomputed_log_probabilities_equal_the_rollout(policy):
    """The update scores moves in other batches than the rollout sampled them in: alone, reversed, in chunks."""
    prompts = prompts_of(policy, 6)
    assert len({len(p) for p in prompts}) > 3
    torch.manual_seed(3)
    moves, tokens, logp = policy.act(prompts)
    with torch.no_grad():
        again = policy.score(prompts, tokens)[0]
        alone = torch.cat([policy.score([p], tokens[i:i + 1])[0] for i, p in enumerate(prompts)])
        backwards = policy.score(prompts[::-1], tokens.flip(0))[0].flip(0)
    assert torch.allclose(again, logp, atol=1e-4) and torch.allclose(alone, logp, atol=1e-4)
    assert torch.allclose(backwards, logp, atol=1e-4)
    other = tokens.clone()
    other[:, 0] = policy.later[(policy.later == other[:, :1]).int().argmax(1) - 1]       # another first digit
    with torch.no_grad():
        assert not torch.allclose(policy.score(prompts, other)[0], logp, atol=1e-4)      # the check can fail


def test_greedy_batch_equals_the_referees_decoding(policy, tmp_path):
    """The saved folder, loaded the way the referee loads a fighter, plays the policy's greedy moves."""
    from cockpit.fighters.hf_text import HFTextFighter
    policy.model.save_pretrained(tmp_path, safe_serialization=True)
    policy.tok.save_pretrained(tmp_path)
    fighter = HFTextFighter(str(tmp_path), warm_up=False)
    prompts = prompts_of(policy, 5)
    assert [fighter._generate(p) for p in prompts] == policy.act(prompts, greedy=True)[0]


def test_rewards_on_a_hand_made_fight():
    s = rl.Settings(reward_scale=1000, reward_clip=5, win_bonus=1, still_penalty=2, gamma=0.5)
    damage = [[0, 0], [0, 2000], [1000, 2000], [1000, 9000]]            # [red, blue] after each of four turns
    moving = ["1" * N] * 4
    assert rl.turn_rewards(damage, 0, moving, s) == [0, 2, -1, 5 + 1]    # +7 cut to +5, then the win bonus
    assert rl.turn_rewards(damage, 1, moving, s) == [0, -2, 1, -5]       # blue lost: no bonus
    grips_only = ["3" * N_JOINTS + "44"] * 4
    assert rl.turn_rewards(damage, 0, grips_only, s) == [0, 2, -1, 5 + 1 - 2]    # held all joints: the penalty
    assert rl.turn_rewards([[0, 0]] * 3, 0, [START_MOVE] * 3, s) == [0, 0, -2]    # a 0-0 draw standing still
    assert rl.turn_rewards([[0, 0]] * 3, 0, [START_MOVE, "1" + START_MOVE[1:], START_MOVE], s) == [0, 0, 0]
    assert rl.stood_still([START_MOVE]) and not rl.stood_still(["4" + START_MOVE[1:]])
    assert rl.returns_to_go([0, 2, -1, 6], 0.5) == [0 + 0.5 * (2 + 0.5 * (-1 + 0.5 * 6)), 2 + 0.5 * (-1 + 3), -1 + 3, 6]
    assert rl.returns_to_go([1, 1, 1], 1.0) == [3, 2, 1]


def test_advantages_subtract_the_per_turn_mean_and_normalise():
    adv = rl.advantages([[4.0, 1.0], [2.0, 1.0], [0.0, 1.0]])
    flat = [x for g in adv for x in g]
    assert abs(sum(flat)) < 1e-9 and abs(sum(x * x for x in flat) / 6 - 1) < 1e-6
    assert adv[0][0] > 0 > adv[2][0] and adv[1][0] == adv[0][1] == adv[1][1] == adv[2][1] == 0


def test_plan_and_mix():
    assert rl.parse_mix("standing=1, random=2,self=1") == {"standing": 1, "random": 2, "self": 1}
    for bad in ("standing", "boxer=1", "standing=0", "random=-1,self=2"):
        with pytest.raises(ValueError):
            rl.parse_mix(bad)
    plan = rl.make_plan(24, rl.parse_mix("standing=1,random=2,self=1"), 500, random.Random(0))
    assert [sum(f["opponent"] == k for f in plan) for k in ("standing", "random", "self")] == [6, 12, 6]
    assert {(f["opening"], f["corner"]) for f in plan} == {(o, c) for o in ("close", "standard", "far") for c in (0, 1)}
    assert [f["seed"] for f in plan] == list(range(500, 524))
    from cockpit.train.eval import EVAL_SEED_BASE
    assert min(f["seed"] for f in plan) > EVAL_SEED_BASE + 9 and rl.TRAIN_SEED_BASE > EVAL_SEED_BASE + 9


def made_up_fights(policy, n, rewarded_digit="1"):
    """A made-up game of one turn: the return is 1 when the first digit of the move is `rewarded_digit`, else 0."""
    prompts = prompts_of(policy, 4)
    rows = [prompts[i % 4] for i in range(n)]
    moves, tokens, logp = policy.act(rows)
    return [{"prompts": [p], "tokens": [t.tolist()], "logp": [float(lp)], "moves": [m], "corner": 0, "opponent": "made-up",
             "damage": [[0.0, 1000.0 if m[0] == rewarded_digit else 0.0]]} for p, m, t, lp in zip(rows, moves, tokens, logp)]


def three_turn_fights(policy, n, act_turn, pay_turn):
    """A made-up game of three turns, each with its own observation. The opponent takes 1000 damage at `pay_turn`
    when the fighter's move at `act_turn` began with 1; nothing else is ever rewarded."""
    prompts = prompts_of(policy, 3)
    acts = [policy.act([prompts[t]] * n) for t in range(3)]
    fights = []
    for i in range(n):
        paid = 1000.0 if acts[act_turn][0][i][0] == "1" else 0.0
        fights.append({"prompts": prompts, "tokens": [a[1][i].tolist() for a in acts], "logp": [float(a[2][i]) for a in acts],
                       "moves": [a[0][i] for a in acts], "corner": 0, "opponent": "made-up",
                       "damage": [[0.0, paid if t >= pay_turn else 0.0] for t in range(3)]})
    return fights


def chance_of_one_at(policy, turn):
    """Chance that the move answering the observation of `turn` (0, 1, 2) in the three-turn game begins with 1."""
    with torch.no_grad():
        first = policy.score(prompts_of(policy, 3)[turn:turn + 1], torch.full((1, N), int(policy.later[0])))[2][0].exp()
    return float(first[0, [i for i, t in enumerate(policy.first.tolist()) if policy.digit_of[t] == "1"]].sum())


def learn_three_turns(policy, act_turn, pay_turn, gamma, updates=20):
    s = rl.Settings(win_bonus=0, still_penalty=0, entropy_coef=0.0, update_batch=48, gamma=gamma)
    opt = torch.optim.Adam(policy.trainable, lr=0.01)
    torch.manual_seed(0)
    before = [chance_of_one_at(policy, t) for t in range(3)]
    for _ in range(updates):
        rl.update(policy, opt, three_turn_fights(policy, 32, act_turn, pay_turn), s)
    return before, [chance_of_one_at(policy, t) for t in range(3)]


def test_credit_goes_to_the_turn_that_earned_it(policy):
    """Only the move of the first turn is rewarded, at once. Its chance must rise. A bug that hands each turn
    another turn's advantage (reversed or shifted within the fight) leaves it where it was."""
    before, after = learn_three_turns(policy, act_turn=0, pay_turn=0, gamma=0.97)
    assert after[0] > before[0] + 0.3, (before, after)


def test_gamma_decides_whether_a_late_reward_reaches_an_early_move(policy):
    """The first move is paid two turns later. With gamma 1 it gets the credit and its chance rises; with gamma 0
    a turn sees only its own reward, so the first move learns nothing. An update that ignores gamma fails the second."""
    before, after = learn_three_turns(policy, act_turn=0, pay_turn=2, gamma=1.0)
    assert after[0] > before[0] + 0.3, (before, after)


def test_gamma_zero_gives_no_credit_for_a_late_reward(policy):
    before, after = learn_three_turns(policy, act_turn=0, pay_turn=2, gamma=0.0)
    assert abs(after[0] - before[0]) < 0.15, (before, after)


def test_entropy_bonus_alone_raises_entropy(policy):
    """First make the policy sure of itself, then update with no reward at all and the entropy bonus on."""
    learn_first_digit(policy)
    s = rl.Settings(win_bonus=0, still_penalty=0, entropy_coef=1.0, update_batch=16)
    opt = torch.optim.Adam(policy.trainable, lr=0.01)

    def no_reward_fights():
        fights = made_up_fights(policy, 32)
        return [dict(f, damage=[[0.0, 0.0]]) for f in fights]
    torch.manual_seed(0)
    history = [rl.update(policy, opt, no_reward_fights(), s)["entropy_per_digit"] for _ in range(15)]
    assert history[-1] > history[0] + 0.05, history


def test_kl_penalty_is_kl_from_the_current_policy_to_the_start(policy):
    """The logged KL against a value computed here from two separate models: KL(current || start), not the reverse.
    The current policy is trained until it is sure of its first digit, so the two directions differ widely.
    (Here the start is reached by swapping weights; the LoRA switch itself runs in the end-to-end test below.)"""
    start_weights = policy.snapshot()
    learn_first_digit(policy)
    policy.model.disable_adapter = lambda: policy.borrowed(start_weights)
    fights = made_up_fights(policy, 4)
    stats = rl.update(policy, torch.optim.SGD(policy.trainable, lr=0.0), fights, rl.Settings(kl_coef=1.0, update_batch=4))
    start = Policy(tiny_model(policy.tok), policy.tok, "cpu")            # the same starting weights, built again
    prompts, tokens = [f["prompts"][0] for f in fights], [f["tokens"][0] for f in fights]
    with torch.no_grad():
        now, then = policy.score(prompts, tokens)[2], start.score(prompts, tokens)[2]
    forward = sum(float((a.exp() * (a - b)).sum()) for a, b in zip(now, then)) / 4
    reverse = sum(float((b.exp() * (b - a)).sum()) for a, b in zip(now, then)) / 4
    assert forward > 0.5 and abs(forward - reverse) > 0.2 * forward, (forward, reverse)      # far apart, so a swap shows
    assert abs(stats["kl_per_move"] - forward) < 1e-3 * forward, (stats["kl_per_move"], forward, reverse)


def test_one_fight_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least 2 fights"):
        rl.train("nowhere", str(tmp_path), None, rl.Settings(fights=1))


def chance_of_first_digit(policy, digit="1"):
    prompts, any_move = prompts_of(policy, 4), torch.full((4, N), int(policy.later[0]))
    with torch.no_grad():
        first = policy.score(prompts, any_move)[2][0].exp()
    columns = [i for i, t in enumerate(policy.first.tolist()) if policy.digit_of[t] == digit]      # "1" and " 1"
    return float(first[:, columns].sum(-1).mean())


def learn_first_digit(policy, updates=30):
    s = rl.Settings(win_bonus=0, still_penalty=0, entropy_coef=0.0, update_batch=16)
    opt = torch.optim.Adam(policy.trainable, lr=0.01)
    torch.manual_seed(0)
    before = chance_of_first_digit(policy)
    for _ in range(updates):
        stats = rl.update(policy, opt, made_up_fights(policy, 32), s)
        assert stats["logp_gap"] < 1e-4                                   # recomputed log-probabilities match, every update
    return before, chance_of_first_digit(policy)


def test_update_raises_the_chance_of_the_rewarded_digit(policy):
    before, after = learn_first_digit(policy)
    assert before < 0.5 and after > before + 0.3, (before, after)


def test_update_with_a_flipped_advantage_sign_lowers_it(policy, monkeypatch):
    """The planted bug: with the sign of the advantage flipped, the test above would fail (the chance falls)."""
    right = rl.advantages
    monkeypatch.setattr(rl, "advantages", lambda returns: [[-x for x in g] for g in right(returns)])
    before, after = learn_first_digit(policy)
    assert after < before and not after > before + 0.3, (before, after)


def test_rollout_in_the_game_records_what_the_update_needs(policy):
    pool = make_pool(rings=3)
    try:
        plan = rl.make_plan(6, rl.parse_mix("standing=1,random=1,self=1"), 1000, random.Random(1))
        fights = rl.rollout(policy, pool, plan, self_weights=policy.snapshot())         # 6 fights on 3 rings: 2 waves
        assert len(fights) == 6
        for f in fights:                                                  # a fight can end early: every list has its length
            keys = ("prompts", "tokens", "logp", "moves", "their", "damage")
            assert 1 <= len(f["moves"]) <= 10 and all(len(f[k]) == len(f["moves"]) for k in keys)
        assert all(is_legal(m) for f in fights for m in f["moves"] + f["their"])
        for f in fights:                                                  # the prompt is the referee's observation
            state = Ring().reset(f["opening"])
            assert f["prompts"][0] == policy.encode([observe(state, f["corner"], 1)])[0]
        for f in fights:                                                  # and the damage is the game's for these moves
            replay = Ring()
            replay.reset(f["opening"])
            for t, (mine, theirs) in enumerate(zip(f["moves"], f["their"])):
                state, _ = replay.step(*((mine, theirs) if f["corner"] == 0 else (theirs, mine)))
                assert [float(x) for x in state.damage] == f["damage"][t]
        s = rl.summarise(fights)
        assert s["fights"] == 6 and abs(s["win"] + s["draw"] + s["loss"] - 1) < 1e-9
    finally:
        pool.close()


def test_the_evaluation_in_training_is_the_one_of_cockpit_eval_and_does_not_depend_on_the_rings(policy):
    """One evaluation for both: eval.evaluate, asked through the policy's most likely move."""
    from cockpit.train.eval import evaluate
    pools = [make_pool(rings=1), make_pool(rings=3)]
    try:
        learners = [rl.Greedy(policy) for _ in pools]
        one, many = [evaluate(p, f, seeds=1, log=lambda line: None) for p, f in zip(pools, learners)]
    finally:
        for p in pools:
            p.close()
    assert one == many and one["standing"]["summary"]["bouts"] == 6 == one["random"]["summary"]["bouts"]
    assert all(sum(r["summary"][k] for k in ("win", "draw", "loss")) == 6 for r in one.values())
    assert sorted(learners[0].asked) == sorted(learners[1].asked) and len(learners[0].asked) >= 12
    prompt, move = learners[0].asked[0]
    assert policy.act([prompt], greedy=True)[0][0] == move and is_legal(move)


def test_borrowed_weights_are_given_back(policy):
    own = policy.snapshot()
    other = [w + 1 for w in own]
    prompts = prompts_of(policy, 2)
    mine = policy.act(prompts, greedy=True)[2]
    with policy.borrowed(other):
        assert all(torch.equal(p, w) for p, w in zip(policy.trainable, other))
        assert not torch.allclose(policy.act(prompts, greedy=True)[2], mine)
    assert all(torch.equal(p, w) for p, w in zip(policy.trainable, own))


def test_stall_guard_fires_only_on_a_stall():
    fired = []
    guard = rl.StallGuard(factor=3, first=0.3, floor=0.0, poll=0.02, on_stall=fired.append)
    assert guard.limit() == 0.3
    guard.start()
    for _ in range(5):                                                    # steps arrive in time: quiet
        time.sleep(0.05)
        guard.beat(0.05)
    assert not fired and abs(guard.limit() - 0.15) < 1e-9
    time.sleep(0.4)                                                       # then nothing for 8 update times
    assert len(fired) == 1 and "stalled" in fired[0] and not guard.is_alive()
    quiet = rl.StallGuard(factor=3, first=0.1, floor=0.0, poll=0.02, on_stall=fired.append)
    quiet.start()
    time.sleep(0.25)                                                      # no first update within `first` seconds
    assert len(fired) == 2
    assert rl.StallGuard(factor=10, floor=120).limit() == 1800 and rl.StallGuard().on_stall.__name__ == "_exit"


def test_train_end_to_end_in_the_game(tmp_path):
    """Three updates with LoRA on the tiny model: log, checkpoint, merged fighter the referee's loader accepts."""
    pytest.importorskip("peft")
    from cockpit.fighters.hf_text import HFTextFighter
    tok = tiny_tokenizer()
    start, out = str(tmp_path / "start"), str(tmp_path / "out")
    tiny_model(tok).save_pretrained(start, safe_serialization=True)
    tok.save_pretrained(start)
    rings = make_pool(rings=4)
    s = rl.Settings(fights=8, lora_r=2, snapshot_every=1, kl_coef=0.1, lr=1e-3)
    logs = []
    try:
        summary = rl.train(start, out, rings, s, updates=3, eval_every=2, eval_seeds=1, checkpoint_every=2, device="cpu",
                           log=logs.append)
    finally:
        rings.close()
    lines = [json.loads(x) for x in open(os.path.join(out, "train_log.jsonl"))]
    updates = [x for x in lines if "eval" not in x]
    assert [x["update"] for x in updates] == [1, 2, 3] and [x["update"] for x in lines if "eval" in x] == [0, 2, 3]
    for key in ("mean_return", "win", "draw", "loss", "still", "no_damage", "entropy_per_digit", "train_loss", "grad_norm",
                "stage_seconds", "fights_per_second", "logp_gap", "kl_per_move", "by_opponent"):
        assert key in updates[0], key
    assert all(abs(x["win"] + x["draw"] + x["loss"] - 1) < 1e-9 for x in updates)      # shares, not the training loss
    stages = {"rollout", "moves", "merge", "update", "forward", "backward", "optimiser"}
    assert all(set(x["stage_seconds"]) == stages and min(x["stage_seconds"].values()) > 0 for x in updates)
    assert all(x["stage_seconds"]["moves"] < x["stage_seconds"]["rollout"] for x in updates)
    assert all(x["logp_gap"] < 1e-4 and x["fights"] == 8 for x in updates) and updates[0]["kl_per_move"] < 1e-6
    assert updates[2]["kl_per_move"] > 0                                  # the model has moved away from its start
    assert summary["fights"] == 24 and summary["updates"] == 3 and summary["eval_fights_each"] == 12
    assert summary["training_tokens"] > 0 and summary["forward_tokens"] > 0 and summary["estimated_flops"] > 0
    assert summary["saved_fighter_same_moves"][0] == summary["saved_fighter_same_moves"][1] > 0
    assert os.path.exists(os.path.join(out, "checkpoint-2", "adapter_model.safetensors"))
    manifest = json.load(open(os.path.join(out, "manifest.json")))
    assert len(manifest["commit"]) >= 7 and len(manifest["start_sha256"]) == 64 and manifest["fights"] == 24
    fighter = HFTextFighter(out, warm_up=False)                           # plain safetensors folder, no LoRA files
    assert os.path.exists(os.path.join(out, "model.safetensors")) and not os.path.exists(os.path.join(out, "adapter_config.json"))
    assert fighter.params == summary["parameters"] and is_legal(fighter.move(observe(spec_state(), 0, 3)))
    exported = str(tmp_path / "exported")
    rl.export_checkpoint(start, os.path.join(out, "checkpoint-2"), exported)
    assert is_legal(HFTextFighter(exported, warm_up=False).move(observe(spec_state(), 1, 2)))
    assert any("greedy evaluation" in x for x in logs) and any("saved fighter gives" in x for x in logs)


# ---- the copy that chooses moves (LoRA folded into the weights) -----------------------------------

def lora_policy(seed=0):
    """The tiny model with LoRA matrices that are not zero, as after some training."""
    peft = pytest.importorskip("peft")
    tok = tiny_tokenizer()
    model = peft.get_peft_model(tiny_model(tok), rl.lora_config(2)).eval()
    torch.manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.5)
    return Policy(model, tok, "cpu")


def act_on(policy, prompts, seed, copy):
    """Sampled moves and their log-probabilities with a fixed seed, on the merged copy or on the LoRA model itself."""
    player, policy.player = policy.player, (policy.player if copy else None)
    torch.manual_seed(seed)
    try:
        moves, _, logp = policy.act(prompts)
    finally:
        policy.player = player
    return moves, logp


def test_the_merged_copy_samples_the_moves_of_the_lora_model():
    policy = lora_policy()
    assert policy.player is not None and len(policy.lora) > 0
    prompts = prompts_of(policy, 8)
    for seed in range(5):
        with_copy, without = act_on(policy, prompts, seed, True), act_on(policy, prompts, seed, False)
        assert with_copy[0] == without[0]
        assert torch.allclose(with_copy[1], without[1], atol=1e-4)
    plain = lora_policy()
    with torch.no_grad():                                   # the LoRA matrices matter: without them, other moves
        for p in plain.trainable:
            p.zero_()
    plain.stale = True
    assert act_on(plain, prompts, 0, True)[0] != act_on(policy, prompts, 0, True)[0]


def test_the_copy_is_filled_again_after_every_optimiser_step_and_every_borrowed_snapshot():
    policy = lora_policy()
    prompts = prompts_of(policy, 6)
    opt = torch.optim.AdamW(policy.trainable, lr=0.05)
    act_on(policy, prompts, 0, True)
    assert policy.stale is False
    rl.update(policy, opt, made_up_fights(policy, 6), rl.Settings(update_batch=3))
    assert policy.stale is True                                        # set by update, right after opt.step()
    after = act_on(policy, prompts, 0, False)[1]                       # what the updated LoRA model says
    assert torch.allclose(act_on(policy, prompts, 0, True)[1], after, atol=1e-4) and policy.stale is False
    other = [w + 0.3 for w in policy.snapshot()]
    with policy.borrowed(other):
        inside = act_on(policy, prompts, 0, True)[1]
        assert torch.allclose(inside, act_on(policy, prompts, 0, False)[1], atol=1e-4)
        assert not torch.allclose(inside, after, atol=1e-2)
    assert torch.allclose(act_on(policy, prompts, 0, True)[1], after, atol=1e-4)      # and given back


def test_a_skipped_refresh_would_be_seen(monkeypatch):
    """The two tests above can fail: with the stale mark never set, the copy keeps playing the old weights."""
    policy = lora_policy()
    prompts = prompts_of(policy, 6)
    opt = torch.optim.AdamW(policy.trainable, lr=0.05)
    before = act_on(policy, prompts, 0, True)[1]
    monkeypatch.setattr(Policy, "stale", property(lambda self: False, lambda self, value: None),
                        raising=False)                                          # the mark is lost
    rl.update(policy, opt, made_up_fights(policy, 6), rl.Settings(update_batch=3))
    copy, model = act_on(policy, prompts, 0, True)[1], act_on(policy, prompts, 0, False)[1]
    assert torch.equal(copy, before)                                   # the copy did not move
    assert not torch.allclose(copy, model, atol=1e-2)                  # the model did: the comparison above would fail


def test_sft_loss_at_the_answer_positions_is_the_plain_loss():
    from cockpit.train import sft
    peft = pytest.importorskip("peft")
    tok = tiny_tokenizer()
    model = peft.get_peft_model(tiny_model(tok), rl.lora_config(2)).eval()
    rows = [sft.encode_example(tok, {"input": observe(spec_state(), i % 2, 1 + i) + "x" * (5 * i),
                                     "output": "".join(random.Random(i).choice(DIGITS) for _ in range(N))}) for i in range(7)]
    ids, labels, mask = sft.collate(rows, 0)
    assert int((labels != -100).sum()) == 7 * N                         # 26 answer positions per row
    plain = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    fast = sft.answer_loss(model, ids, mask, labels)
    assert abs(float(plain) - float(fast)) < 1e-5
    grads = []
    for loss in (plain, fast):                                          # and the same gradient
        model.zero_grad()
        loss.backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad]))
    assert torch.allclose(grads[0], grads[1], atol=1e-6) and float(grads[0].abs().max()) > 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.5)
    one_by_one = sum(float(model(input_ids=i[None, :len(r[0])], labels=l[None, :len(r[0])]).loss)
                     for i, l, r in zip(ids, labels, rows)) / len(rows)
    sft_batch, sft.VAL_BATCH = sft.VAL_BATCH, 3                        # several batches, the last one smaller
    try:
        assert abs(sft.validation_loss(model, rows, 0, "cpu") - one_by_one) < 1e-5
    finally:
        sft.VAL_BATCH = sft_batch
    assert sft.validation_loss(model, [], 0, "cpu") is None
