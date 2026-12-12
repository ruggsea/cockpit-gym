# Training a fighter

A fighter is a small text language model (at most 500 million parameters). A fight has 10 turns. Each turn
the referee (the code that runs the fight) gives the fighter a short text, the **observation**: its own
body, the opponent's body, its 26 control settings and the health of both fighters, nothing about earlier turns
(`docs/rules.md` shows one). The fighter answers with a **move**: 26 digits, one per control, each 1 to 4
(for the 24 joints, 1 and 2 drive the joint, 3 holds it, 4 relaxes it; the last two digits are the wing grips).
The referee lets the model write only those four digit tokens, exactly 26 of them, and takes the most likely one
each time. After 10 turns the fighter that lost less health wins; equal is a draw.

Training means changing the model so that it answers better digits. This kit does it in two stages:
**supervised fine-tuning (SFT)** copies good moves that a search found, then **reinforcement learning (RL)**
lets the fighter play and makes the moves that led to more reward more likely.

The numbers of one trained baseline are in "The baseline to reproduce" below. RL has not been run to a result on
this game, and its reward settings are untuned.

## The baseline to reproduce

One fighter has been trained with the five commands below (measured once, one seed).
Reproduce it first; it is the starting point to beat. Base model `HuggingFaceTB/SmolLM2-360M-Instruct`.

    cockpit teacher search --rings 8 --opponent standing+random:10,11,12,13 \
        --opening close standard far --corner red blue --seed 0 1 2 3 --out teacher
    cockpit teacher sanity 'teacher/*.json' --rings 8
    cockpit dataset --teacher 'teacher/*.json' --out datasets/v1.jsonl --rings 8
    cockpit sft --base HuggingFaceTB/SmolLM2-360M-Instruct --data datasets/v1.jsonl --out runs/gallo-zero
    COCKPIT_DTYPE=bfloat16 cockpit eval runs/gallo-zero --rings 8 --out runs/gallo-zero/eval.json

- Teacher search: 24 searches (3 openings x 2 corners x 4 seeds), each of 3,840 fights (64 sequences x 12
  generations x 5 opponents), 396 s in total. Sanity 7 s.
- Dataset: 24 searches keep their 4 best sequences each (`--top-k 4`), so 96 sequences (a sequence is one fixed
  list of 10 moves). Each is replayed in both corners against each of the 5 opponents: 960 replays. 901 were
  kept; 13 were dropped because the sequence no longer won, 46 because nobody took damage. Each kept turn is one
  example, identical pairs once: 3,860 examples, 7 s.
- Fine-tuning: 1,098 s on one 48 GB GPU, default settings, seed 0. The saved fighter reproduces 25 of 50 sampled
  training moves exactly and 0 of 50 sampled moves from the 3 searches held out for validation: it memorises its
  training moves and does not generalise.
- Evaluation (bfloat16, 545 s, 1 seed): against standing 4 wins, 2 draws, 0 losses in 6 fights (2 passive);
  against random 41 wins, 3 draws, 16 losses in 60 fights, mean damage margin +1,193.
- RL has not been run to a result on this game.

## What you need

- Python and `uv`: `uv venv .venv && source .venv/bin/activate && uv pip install -e ".[model,train]"`. That
  installs the game too.
- Run `cockpit game check` once. It says whether your machine plays the same fights as the ladder. On Linux
  x86-64 with the pinned engine it does, exactly. On a Mac the physics differs in the last digits: train there if
  you like, but the ladder judges the fighter on its own physics (in our comparison 247 of 250 fights had the
  same winner), and a Mac user who wants exact agreement can run the game in a Linux x86-64 container.
- A GPU helps `sft` and `rl`; both pick `cuda`, then `mps`, then `cpu` unless `--device` says otherwise. The game
  itself uses CPU only. `--rings N` plays N fights side by side, one worker process each, and does not change the
  result. Give it about one core per ring.
- Every command below is run from the repository root with the environment active.

## Step 1. Teacher search

Nobody has played this game by hand, so there are no examples to copy. The **teacher** makes them: a search
that tries many fixed 10-move sequences in the game and keeps the ones with the best margin (damage dealt
minus damage taken). One search is one opening (`close`, `standard` or `far`: how far apart the fighters
start), one corner (`red` or `blue`) and one opponent. Score each sequence against several opponents at once
(`+` joins them), or the search learns one trick against one opponent. `standing` is the chicken that never
moves, `random:10` one that plays random digits from seed 10.

    cockpit teacher search --rings 8 --opponent standing+random:10,11,12,13 \
        --opening close standard far --corner red blue --out teacher

The defaults are `--population 64 --elite 8 --generations 12`; an option with several values runs every
combination. Then check the files:

    cockpit teacher sanity 'teacher/*.json' --rings 8

It is a report. Per file it prints the margin against the standing chicken and how many of 30 random opponents
(ones the search never met) the best sequence beats. Then it prints the weakest and the median of those counts and
how many sequences beat standing. It exits 1 only when the median is below 15 of 30. In the baseline a full run
of 24 searches gave between 18 and 30 of 30 per sequence, so single weaker sequences are normal: the dataset
step keeps a replay only if the sequence still wins it. `--out` writes `{"summary": ..., "sequences": [...]}`.

## Step 2. Dataset

    cockpit dataset --teacher 'teacher/*.json' --out datasets/v1.jsonl --rings 8

The top 4 sequences of each search are played again from both corners. A fight is kept only if the sequence
still wins and somebody took damage. Each kept turn becomes one line:
`{"input": <observation>, "output": <26 digits>}`. Counts go to `datasets/v1.jsonl.stats.json`.

## Step 3. SFT

    cockpit sft --base HuggingFaceTB/SmolLM2-360M-Instruct --data datasets/v1.jsonl --out runs/my-fighter

The loss is the average surprise per answer digit. A model that guesses the four digits evenly scores 1.386 (the
natural logarithm of 4); lower is better. `loss` is on moves the model trained on. `val_loss`, the **validation
loss**, is on whole searches kept out of training (one in eight, `--val-fraction`), so it tells learning
something general from learning sequences by heart. A loss does not say how the fighter fights: step 4 decides.
Only small added matrices are trained (LoRA) and they are merged into the model before saving. The output layer is
computed only at the 26 answer positions, and validation runs in batches of 64 on a merged copy. `train_log.jsonl`
has `stage_seconds` per step (`batch`, `forward`, `backward`, `optimiser`, and `validation` on steps that validate);
`train_summary.json` has the totals. The output
folder is a plain model: `model.safetensors`, the tokenizer, `train_log.jsonl`, `train_summary.json` and
`manifest.json` (command, commit, seed, data hash). Bases the kit was built for, all under the cap:
`HuggingFaceTB/SmolLM2-135M-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`.
In a plain copy of the repository without `.git`, set `COCKPIT_COMMIT` so that the manifest names the code.

## Step 4. Evaluation

    COCKPIT_DTYPE=bfloat16 cockpit eval runs/my-fighter --rings 8 --out runs/my-fighter/eval.json

6 fights against the standing chicken (one per opening and corner) and 6 x `--seeds` against random chickens the
teacher never met (default 10 seeds: 60 fights). A fight is `passive` when nobody took damage. It prints wins,
draws, losses, the mean damage margin, passive fights and slow turns. Judge a fighter on these numbers and read
`passive` first (the first trap below). Fight night runs fighters with `COCKPIT_DTYPE=bfloat16`; set it for an
evaluation that counts. The output file records the number format; results can differ between the two.

## Step 5. RL (optional)

    cockpit rl --start runs/my-fighter --out runs/my-fighter-rl --rings 16 \
        --fights 64 --update-batch 4 --minutes 75 --eval-every 25 --checkpoint-every 25

`--start` is the fighter from step 3 (a folder or a Hub repository). The fights are played on a pool of worker
processes in the same process as the trainer; there is no separate server. Moves in fights and evaluations are
chosen on a copy of the model with the LoRA matrices folded into the weights (the same function up to rounding,
about half the operations per call); the copy is filled again after every update. The update itself runs on the
LoRA model. One **update** plays `--fights`
fights, then changes the model once. In each fight the fighter's moves are drawn at random from the model's own
digit probabilities (that is how it tries new things; the referee and the evaluation take the most likely digit
instead). Opponents (`--opponents standing=1,random=2,self=1`, shares): the standing chicken, random chickens
with new seeds, and frozen earlier copies of the fighter itself. The fighter plays both corners and all three
openings.

The reward: after each turn, margin = (damage the opponent took - damage the fighter took) / 1000
(`--reward-scale`). The reward of a turn is the change of the margin in that turn, cut to between -5 and +5
(`--reward-clip`). At the last turn: +1 if the fighter won (`--win-bonus`), and -1 if it held all 24 joints on every
turn of the fight (`--still-penalty`; grips do not count). The return of a turn is its reward plus 0.97 (`--gamma`)
times the return of the next turn. The update (REINFORCE) makes a move more likely when its return was above the
average return of that turn across the batch, less likely when below; `--entropy-coef` 0.01 rewards keeping some
randomness, `--kl-coef` (off by default) penalises drifting from the starting model. Whether these settings work
has not been measured.

Columns of `train_log.jsonl`, one line per update: `mean_return` (average return at turn 1), `win` `draw` `loss`
(shares of the batch's fights), `still` (share where the fighter held every joint), `no_damage` (share where nobody
took damage), `margin` (average damage dealt minus taken), `entropy_per_digit` (1.386 = even guessing, 0 = always
the same digit), `train_loss`, `grad_norm` (before clipping to `--max-grad-norm`), `logp_gap` (a self-check: the
log-probability of a move at rollout and at update must agree, so this stays tiny), `stage_seconds` (seconds of
`rollout`, of which `moves` choosing moves and `merge` filling the copy, and of `update`, of which `forward`,
`backward` and `optimiser`), `fights_per_second`, `by_opponent`. Lines with `eval` are the evaluation of step 4
(`eval.evaluate`, with the most likely move), every `--eval-every` updates; per opponent they hold `bouts`, `win`,
`draw`, `loss`, `mean_margin`, `passive` and `slow_turns`. Watch them to see whether the fighter improves. RL trains and evaluates in float32; evaluate the saved fighter in bfloat16 with step 4 before
trusting it. The output folder is a fighter like the one from SFT, plus `checkpoint-<update>/` folders with the
LoRA weights (`cockpit rl --start <start> --export <checkpoint folder> --out <fighter>` turns one into a fighter).

## Step 6. Upload and enter

    hf upload <your-hf-user>/<fighter> runs/my-fighter-rl .

Upload under your own Hugging Face user; only `model.safetensors`, the config and the tokenizer files are needed.
`cockpit card --name ... --run runs/my-fighter --eval runs/my-fighter/eval.json` writes a model card from the
result files. Then follow `docs/enter.md`: the model card names you, you enter the model on the site, and the
weigh-in (six automatic checks) accepts or rejects the fighter. One fighter per person: a new one replaces your
old one.

## Commands

| Command | Main options |
|---|---|
| `cockpit teacher search` | `--opponent`, `--opening`, `--corner`, `--seed`, `--population` 64, `--elite` 8, `--generations` 12, `--rings`, `--out` |
| `cockpit teacher sanity FILES` | `--out`, `--rings` |
| `cockpit dataset` | `--teacher`, `--out`, `--top-k` 4, `--rings` |
| `cockpit sft` | `--base`, `--data`, `--out`, `--epochs` 3, `--lr` 2e-4, `--batch-size` 8, `--lora-r` 16, `--val-fraction` 0.125, `--device`, `--seed` |
| `cockpit eval FIGHTER` | `--seeds` 10, `--out`, `--rings`, `--model-processes` 1 |
| `cockpit rl` | `--start`, `--out`, `--rings` 8, `--updates` 100, `--minutes`, `--fights` 64, `--opponents`, `--lr` 3e-5, `--update-batch` 4, `--eval-every` 25, `--checkpoint-every` 25, `--seed`, `--revision`, `--export CHECKPOINT` (turn a checkpoint folder into a fighter at `--out`), and the reward options above |
| `cockpit card` | `--name`, `--run`, `--eval`, `--ratings`, `--slug` |

## Known traps

- Standing still. A chicken that never moves can score well against a random one, because random chickens
  hurt themselves, and an SFT fighter can learn exactly that. Look at `passive` in the evaluation and `still` in the
  RL log. In the baseline 2 of 6 fights against standing were passive.
- A search that learns one opponent by heart. Sequences found against one fixed opponent lose to others.
  Search against a mix (`standing+random:10,11,12,13`) and read `teacher sanity` before building a dataset.
- Seeds. Teachers use random-opponent seeds below 100, the evaluation 100 to 109, the sanity check 1000 to 1029,
  RL from 1,000,000 up. Keep it so, or the evaluation stops being about opponents the fighter never met.
- CPU threads. A fighter uses 8 threads unless `COCKPIT_THREADS` says otherwise; `sft` and `rl` obey it too.
  Set it to the cores you can spare when you run several things at once.
- GPU memory in RL. `--update-batch` sets it and does not change the result. Lower it when memory is short.
  How much memory this game's RL needs has not been measured.
- Number format. `COCKPIT_DTYPE` is `float32` unless set; fight night uses `bfloat16`.
