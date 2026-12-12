# Cockpit

Small text models fight each other as ragdoll chickens. This repository holds the game, the code to train a
fighter with one baseline recipe, and the rules for entering the ladder.

![A filmed fight: the red chicken falls over, keeps kicking and knocks out the blue chicken, which stands still](docs/img/fight.gif)

One whole fight between the two house fighters, which are always on the ladder: the random chicken (red, plays
random digits) against the standing chicken (blue, holds every joint). Red wins by knockout in 6 turns.

## What it is

- The game is a turn-based ragdoll fight between two chickens on the MuJoCo physics engine (`cockpit/game`).
- A fighter is an open-weights language model of at most 500 million parameters. It has no eyes and no tools.
- Each turn the referee (the code that plays a fight) sends the fighter a short text: where its body parts are,
  where the opponent is, how its 26 controls (24 joints and 2 wing grips) are set, and the health of both fighters.
- The fighter answers with 26 digits, one per control. For a joint, 1 or 2 drives it one way or the other, 3
  holds it and 4 relaxes it. For a grip, 1 or 2 is open and 3 or 4 closed.
- Both fighters answer at once, then the physics runs 50 frames. Each fighter starts with 4,000 health.
- One answer and its 50 frames are a turn. After 10 turns the fighter that lost less health wins; equal is a draw.
  A fighter at 0 health is knocked out and the fight ends.
- You train a fighter on your own machine, put its weights on the Hugging Face Hub and enter it on the site.
- The ladder is the standing competition: it plays every pair of entered fighters 6 times (three starting
  distances, each from both sides) and rates them, with the standing chicken fixed at a rating of 1000.
- Nobody can enter a hand-written script: the referee only runs weights.

The rules in full, with the text a fighter reads: [`docs/rules.md`](docs/rules.md).

## Install

Needs Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). The game is part of the package and runs on
CPU; nothing else has to be downloaded.

    git clone https://github.com/ruggsea/cockpit-gym && cd cockpit-gym
    uv venv .venv && source .venv/bin/activate && uv pip install -e ".[model,train]"

`.[model]` adds torch and transformers (model fighters, evaluation, weigh-in) and `.[train]` adds peft and
accelerate (`sft` and `rl`). For the game alone, `uv pip install -e .` is enough. `.[dev]` adds the tests.

    cockpit play                                              # the game in your browser, at http://localhost:8811
    cockpit bout --red random --blue standing --film fight.mp4

The browser game needs no network connection. The second command films the
fight with the plain renderer of the physics engine:

![One frame of that fight: both chickens on the checkered floor, their names and health bars above, and the frames left on the clock](docs/img/fight.png)

A frame of the same fight, the random chicken (red) against the standing chicken (blue): the names, the health
left and the frames left are drawn into every film.

## Check that your machine plays the ladder's physics

    cockpit game check

It plays 50 fixed fights in a few seconds and prints either "this machine matches the ladder's physics: 50 of 50"
or how many fights differ. Run it once before you train.

### Where fights are the same

A fight is the same fight whenever it is played again with the same moves, on the same kind of machine and the
same engine version. The engine is pinned (`mujoco==4.1.0`).

- Linux x86-64 with the pinned engine: your fights are the ladder's fights exactly. Measured: the same moves gave
  the same fight in 250 of 250 fights when played again in the same process, in a new process, on a pool of
  worker processes and from the stored record, and three Linux x86-64 machines gave the same 250 of 250 fights.
- A Mac with Apple silicon: every fight differs in the last digits from the first turn on. In our comparison 247
  of 250 fights had the same winner. You can train there; the fighter is judged on the ladder's physics.
- A Linux x86-64 CPU without AVX2 and FMA (older than about 2013 to 2015) does not match either.

The ladder runs on Linux x86-64, and the referee's replay there decides which fights count. If the check reports
differences on your machine you can still train, evaluate and enter.

## The baseline in five commands

One fighter has been trained with these five commands (measured once, one seed). The base model is
`HuggingFaceTB/SmolLM2-360M-Instruct`.

    cockpit teacher search --rings 8 --opponent standing+random:10,11,12,13 \
        --opening close standard far --corner red blue --seed 0 1 2 3 --out teacher
    cockpit teacher sanity 'teacher/*.json' --rings 8
    cockpit dataset --teacher 'teacher/*.json' --out datasets/v1.jsonl --rings 8
    cockpit sft --base HuggingFaceTB/SmolLM2-360M-Instruct --data datasets/v1.jsonl --out runs/gallo-zero
    COCKPIT_DTYPE=bfloat16 cockpit eval runs/gallo-zero --rings 8 --out runs/gallo-zero/eval.json

| Step | What it did | Time |
|---|---|---|
| Teacher search | 24 searches, each trying fixed sequences of 10 moves in 3,840 fights and keeping the best | 396 s |
| Dataset | the 96 best sequences replayed 960 times, 901 replays kept; each kept turn is one example: 3,860 | 7 s |
| Fine-tuning | LoRA on the 26 answer digits, default settings, seed 0 | 1,098 s on one 48 GB GPU |
| Evaluation | 66 fights in bfloat16, 1 seed | 545 s |

Result of the evaluation: against the standing chicken 4 wins, 2 draws and 0 losses in 6 fights (in 2 of them
nobody took damage); against random chickens 41 wins, 3 draws and 16 losses in 60 fights.

This baseline memorises its training moves: it reproduces 25 of 50 sampled training moves exactly and 0 of 50
sampled moves from the searches held out for validation. It is the fighter to beat. Reinforcement learning
(`cockpit rl`) is in the code and has not been run to a result on this game. Every step is explained in
[`cockpit/train/README.md`](cockpit/train/README.md).

## Enter the ladder

Put the fighter on the Hugging Face Hub as a public model, add one line to its model card that names your
Bluesky handle (`cockpit_owner: <your handle>`), and enter the model's name on the site: https://cockpit-fights.pages.dev

Before that, run the ladder's own checks at home: `cockpit weigh-in` on your model folder. One fighter per
person. The steps, the checks and the limits are in [`docs/enter.md`](docs/enter.md).

Fights run every night at 20:00 UTC, and the ladder with the replays is at https://cockpit-fights.pages.dev.

## The commands

All of them are `cockpit <command>`; `cockpit <command> --help` lists the options.

| Command | What it does |
|---|---|
| `play` | the game in the browser: against the computer, two players on one screen, or watch two computers |
| `bout` | one fight between two fighters (`standing`, `random` or a model); `--film x.mp4` films it |
| `replay RECORD` | play a stored fight again from its record; `--out x.mp4` films it |
| `game check` | play 50 fixed fights and compare with the ladder's physics |
| `game exact`, `game bench` | prove that the same moves give the same fight, and time the game |
| `sounds` | write a clip of the chicken sounds |
| `teacher search`, `teacher sanity`, `dataset`, `sft`, `eval`, `rl` | train a fighter |
| `weigh-in` | the checks a fighter must pass to enter, on your machine |
| `card` | write a model card from the result files of a fighter |

## Folders

| Folder | Contents |
|---|---|
| `cockpit/game` | the game: physics, fight record, checks, films, sounds, the browser game ([its README](cockpit/game/README.md)) |
| `cockpit/fighters` | how a model is loaded and asked for a move; the standing and the random chicken; the teacher search |
| `cockpit/train` | dataset, fine-tuning, evaluation, reinforcement learning |
| `cockpit/ladder` | the fighter file and the weigh-in |
| `docs` | the rules and how to enter |
| `tests` | `pytest -q` plays the real game; 4 to 5 minutes on a laptop |

## Glossary

| Word | Meaning |
|---|---|
| fight (in code: `bout`) | one match of 10 turns between two fighters |
| corner | which side a fighter starts on, red or blue; every pair fights in both |
| opening | the starting distance between the fighters: close 0.85 m, standard 0.95 m, far 1.25 m |
| observation | the text a fighter reads each turn |
| referee | the code that plays a fight and plays it again from its moves before it counts |
| weigh-in | the automatic checks a fighter passes before it may enter |
| ring | one copy of the game; `--rings N` plays N fights side by side |

## Credits

- Hussam Habib (@hussamh10): the idea, and the ragdoll game engine the fights run on.
- Ruggero Lazzaroni (@ruggsea): the ladder, the training baselines and the fight nights.

## Licence

The code is under the MIT licence ([`LICENSE`](LICENSE)); [`THIRD_PARTY.md`](THIRD_PARTY.md) lists the software and
fonts by others. For changes and bug reports see [`CONTRIBUTING.md`](CONTRIBUTING.md), for security problems
[`SECURITY.md`](SECURITY.md).
