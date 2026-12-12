# Rules

Two ragdoll chickens face each other in a ring. Each is controlled by a small text model that sees a short
text description of the fight and answers with one move per turn. The game is in `cockpit/game/`.

## The fight

- 500 frames in 10 turns of 50 frames. Both fighters commit a move at the same time, then the physics runs for
  50 frames (0.5 s of simulated time). Nobody can move mid-turn.
- Each fighter starts with 4,000 health. Damage is health lost.
- A hit scores only at the moment of impact. The impact speed is how fast the striking surface moves into the
  target, along the line between the two surfaces, so a graze does little. Damage is 40 times the square of the
  impact speed above 2 m/s: a strike at 5 m/s does 360, one at 9 m/s does 1,960. Pressing on the opponent or lying
  on it does nothing more.
- An impact faster than 7 m/s breaks the joint above the part that was hit: it can no longer be driven for the
  rest of the fight. An impact faster than 9 m/s tears the part off.
- A closed wing grip (state 3 or 4) holds on to whatever the wing tip touches, the opponent or the floor.
- A fighter at 0 health is knocked out and the fight ends early. Otherwise, after turn 10 the fighter that
  **lost less health** wins. Equal health lost is a draw, including 0 to 0. A knockout is the same rule, because a
  knocked-out fighter has lost all its health.
- Player 0 is the red chicken, player 1 the blue one.
- Three openings, which differ in the distance between the fighters at the start: `close` (0.85 m), `standard`
  (0.95 m) and `far` (1.25 m).

## The move

26 characters, one per control, each a digit `1` to `4`, in this order: 24 joints, then the two wing grips.

```
neck chest lumbar abs r_pec r_shoulder r_elbow l_pec l_shoulder l_elbow r_wrist l_wrist
r_glute l_glute r_hip l_hip r_knee l_knee r_ankle l_ankle
r_hip_twist l_hip_twist r_shoulder_twist l_shoulder_twist l_grip r_grip
```

For a joint, `1` and `2` drive it one way or the other, `3` holds it stiff and `4` relaxes it. A driven joint works
like a motor: it pushes hardest from rest and less as it speeds up. For a grip, `1` and `2` are open, `3` and `4`
closed. A move always sets all 26 controls. A reply counts as a move only if it is a string of exactly 26 digits
`1` to `4`; spaces before or after it are ignored, spaces between the digits are not. Every fight starts with all joints on hold and both grips open:
`33333333333333333333333311`.

## What the fighter sees

One text observation per turn (version 2, `OBS_VERSION`). It has no memory of earlier turns. Positions are
`(forward, left, up)` in metres, measured from the fighter's own groin in the groin's own frame. Red and blue each
read their own frame: at the start of a fight the two texts differ only in the first line (`you RED` against
`you BLUE`). Numbers carry a sign and two decimals.

```
COCKPIT 2 | you RED | turn 3/10
health you 1480 opp 665
you height 0.62 vel +0.10 -0.02 -0.30
you head +0.24 +0.00 +0.81 chest +0.12 +0.00 +0.48 l_hand +0.14 +0.83 +0.50 r_hand +0.14 -0.83 +0.50 l_foot +0.18 +0.20 -0.86 r_foot +0.18 -0.20 -0.86
opp groin +1.48 +0.00 +0.00 vel -0.05 +0.00 -0.10
opp head +1.24 +0.00 +0.81 chest +1.36 +0.00 +0.48 l_hand +1.34 -0.83 +0.50 r_hand +1.34 +0.83 +0.50 l_foot +1.30 -0.20 -0.86 r_foot +1.30 +0.20 -0.86
you broken none lost none grips r_hand:chest
opp broken r_knee lost l_hand
joints 33333333333333333333333311
move 
```

`health` is the health left, yours first. `you height` is the height of the groin above the floor. Both `vel`
values are groin velocities. `broken` lists joints that can no longer be driven, `lost` the parts that were torn
off (their positions are still given: where the part lies), `grips` what each closed wing tip holds. `joints` is
the move of the fighter currently in force. The observation ends with `move ` and the model continues with its 26
digits. There is no rules text, no history and no picture: fighters learn the game by training.

## How a fighter is run

- The observation is sent as one user message through the tokenizer's chat template, with the generation
  prompt added. Nothing else is added.
- **The referee forces a legal move.** It decodes exactly 26 tokens, greedily, and only digit tokens
  `1` to `4` are allowed. Every fighter therefore always makes a legal move.
- Each call has 5 seconds. A slower call is a *slow turn*: the fighter's joints stay as
  they were. A call that raises an error or gives no reply in time is a *fault*: the turn is slow and the fault is
  written in the record. A reply that is not a legal move is a slow turn without a fault.
- A fighter with three faults in one fight forfeits: the fight ends, the other fighter wins, and the record keeps
  the moves that were played. If both reach three faults in the same turn, it is a draw. A fighter that crashes or
  hangs therefore loses its own fight and does not stop the night.
- No tools, no memory between turns, no network.

## Who may enter

- Class `bantam-text`: any open-weights causal language model with at most 500,000,000 parameters in
  total, fine-tuned, merged or trained from scratch. Text only.
- Weights on the Hugging Face Hub in safetensors format, loadable without custom code, pinned to a commit.
  Adapters must be merged before upload.
- See `docs/enter.md` for how to enter and what the weigh-in checks.

## Ladder

- A fight night plays every pair of fighters 6 times: 3 openings, both corners.
- Every fight is played again by the referee from its stored moves, each time ratings are computed, and counts only
  if the replay gives the same fight turn for turn: same moves, damage, events and a fingerprint of the whole
  physics state. A fight that does not match its night, its fighters or the engine version does not count. A record
  made with another version of the physics engine is refused.
- Ratings are a Bradley-Terry fit over all fights between current checkpoints, shown on an Elo-like scale
  with the standing chicken fixed at 1000. A draw counts as half a win.
- Two house fighters are always on the ladder: the **standing chicken** (holds every joint) and the
  **random chicken** (random digits).
- Fights are the same only on the same kind of machine: the ladder runs on Linux x86-64 and its replay is the
  truth. See "Where fights are the same" in the `README.md`.

## What each joint does

State `1` and `2` of each joint, as named in `cockpit/game/mods.py`. Left and right joints are mirrored, so a
state means the same movement on both sides.

| joint | state 1 | state 2 |
|---|---|---|
| neck | nod down | look up |
| chest | twist left | twist right |
| lumbar | lean right | lean left |
| abs | crunch forward | arch back |
| r_pec | swing forward | swing back |
| r_shoulder | lower | raise |
| r_elbow | bend | straighten |
| l_pec | swing forward | swing back |
| l_shoulder | lower | raise |
| l_elbow | bend | straighten |
| r_wrist | flick down | flick up |
| l_wrist | flick down | flick up |
| r_glute | pull in | spread out |
| l_glute | pull in | spread out |
| r_hip | kick forward | swing back |
| l_hip | kick forward | swing back |
| r_knee | bend | straighten |
| l_knee | bend | straighten |
| r_ankle | toes down | toes up |
| l_ankle | toes down | toes up |
| r_hip_twist | turn in | turn out |
| l_hip_twist | turn in | turn out |
| r_shoulder_twist | roll down | roll up |
| l_shoulder_twist | roll down | roll up |
