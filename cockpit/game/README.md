# Cockpit game

The game engine is by Hussam Habib, and so is the idea of the game.

A turn-based ragdoll fighting game with two chickens, built on the MuJoCo physics engine.
It runs natively on macOS (Apple silicon) and Linux. It needs no GPU. This is the game of the ladder.

- Status: playable. Last verified on 2026-12-12 with MuJoCo 4.1.0 and Python 3.12.

## Run it

    uv venv .venv && source .venv/bin/activate && uv pip install -e .      # once, in the repository root
    cockpit play                        # opens http://localhost:8811 in the browser
    cockpit play --lan                  # also listen for a second computer on the network
    cockpit play --port 8812 --no-browser

The page opens on a computer-versus-computer bout. Press `Next turn` to run one turn, or `Auto`
to run them all. `New bout` picks the two fighters, the rules, and the other modes: you against
the computer, two players on one screen, and two browsers.

Headless bouts, for fighters and for testing:

    cockpit bout --red random --blue standing --out b1.json --film b1.mp4
    cockpit replay b1.json --out b1b.mp4        # play the record again and film it

Options for `bout`:

| Option | Values |
|---|---|
| `--red`, `--blue` | `standing`, `random`, or a model: a Hugging Face repository or a folder, `[@revision]` |
| `--opening` | `close`, `standard`, `far` |
| `--id` | the name of the fight in its record |
| `--out` | write the record here (JSON, schema `bout/2`) |
| `--film` | also film the fight to this mp4 |

The computer opponent `cpu` and the rule presets are in the browser game only: `New bout` offers them.
`cockpit game check`, `cockpit game exact` and `cockpit game bench` test the game itself.

## How a bout works

Each turn, both fighters set 26 controls at the same time. Then the physics runs for one turn.

- Controls. There are 24 joints and two wing grips. A joint state is 1 or 2 (drive the joint
  one way or the other), 3 (hold it), or 4 (relax it). A driven joint works like a motor: it
  pushes hardest from rest and less as it speeds up, so a limb gains speed over about 0.15 s.
  A held joint is a stiff spring and gives a little under a blow.
- Twist. The hip and the shoulder each have three hinges. Two swing the limb, and the third
  twists it along its length (`hip_twist`, `shoulder_twist`). Each twist hinge sits on a small carrier body
  with no shape (`hipball`, `shoulderball`), so every body keeps exactly one joint. A grip is 1 or 2 (open) or 3 or 4
  (closed). A closed wing tip grabs whatever it touches: the opponent or the floor.
- Points. Only the moment of impact scores. A contact that goes on, such as pressing or
  lying on the opponent, scores nothing more. The impact speed is how fast the striking surface
  moves into the target, along the line between the two surfaces, so a graze scores little.
  Damage is `damage_scale` × (impact speed − `hit_speed`)², with 40 points and 2 m/s by default.
  A strike at 5 m/s scores 360 points, and one at 9 m/s scores 1,960 points. Points are damage
  dealt.
- Health. Each chicken starts with `health` (4,000 by default). A hit takes its damage off the
  health of the chicken that was hit. A chicken at 0 health is knocked out and loses. When time
  runs out, the chicken with more health wins. The bars and the timer sit at the top of the
  stage. The `points` preset sets `health` to 0, which turns health off: then more points wins.
- Breaking. An impact faster than `fracture_speed` (7 m/s) breaks the joint above the part
  that was hit, so that joint goes limp for the rest of the bout. An impact faster than
  `dm_speed` (9 m/s) tears the part off.
- Ending. A bout ends when time runs out, on a disqualification, or on a ring-out, if those
  rules are on.

The default bout is 500 frames in 10 turns of 50 frames. One frame is 0.01 s of simulated time. The ladder plays
the default rules (the `classic` preset); the other presets are for the browser game.

## The look

`New bout` also picks how the bout is drawn. None of this changes the physics, the rules, or what
a fighter is given.

| Option | Values |
|---|---|
| Breed, per corner | `shamo`, `leghorn`, `barred`, `australorp`, `buff`, `silkie` |
| Costume, per corner | `none`, `boxer`, `luchador`, `karateka`, `punk`, `champion` |
| Colour, per corner | any colour. The hackle, the tail, the wing tips, and the costume take it. |
| Style | `toon` (ink outlines), `clay` (matte, no outlines), `physics` (the bare collision shapes) |
| Arena | `wantilan` (the pavilion at dusk), `studio` (a plain backdrop with the same light) |

- The server stores the look of a bout and returns it with the bout. The second browser of an
  online bout, a bout started with `Play on from here`, and a saved replay all show the same
  chickens. A replay file from an older server has no look and loads with the default one.
- Fight camera. The camera stands side-on to the two fighters and keeps red on the left. It
  opens each bout with a close-up of both heads. It pushes in on a big hit, slows down for a
  fracture or a torn limb, and circles the winner at the end.
- Free camera. Drag the picture to orbit, and use the wheel to zoom. Playing a turn brings the
  fight camera back. The `V` key and the `Fight cam` button switch between the two cameras. After
  either, the camera stays as chosen.
- Joint markers. Gold is drive 1, blue is drive 2, bone white is hold, and a dashed ring is
  relax. A fractured joint shows a cross. The rings on the wing tips are the grips.
- With "reduce motion" set in the system, there is no shake, no freeze, and no slow motion.

## Fighters

In the browser game the opponent is `cpu`, `random` or `hold` (`cpu.py`):

- `cpu` is the built-in opponent. It tries 34 candidate moves on a copy of the match and keeps the
  best one. It assumes the opponent keeps its current controls.
- `random` plays random digits, `hold` holds every joint.

Language-model fighters play through the referee, not through the browser: they get the observation text of
`obs.py` and answer with 26 digits (`../fighters/`, `../../docs/rules.md`).

## Changing the game

All rules and the chicken's body are data, in `mods.py`:

- `RULES`: bout length, turn length, engage distance and height, gravity, friction, damage
  scale, hit speed, fracture and tear-off speeds, disqualification, ring size, grips, and turn timer.
- `BODY`: every body part, with its shapes, its joint axis, its range, its strength in N m, and
  its speed in rad/s.
- `PRESETS`: named sets of rule overrides.

A JSON mod can replace any rule, the colours, the corner names, or the whole body list: `load_mod(path)`.
The command line and the browser have no option to load one.
Changing a rule or the body changes the physics: the ladder's stored fingerprints no longer match, and `cockpit game check` fails for everybody.

## Files

| File | What it does |
|---|---|
| `mods.py` | rules, chicken body, presets, mod loading |
| `model.py` | builds the MuJoCo model from a mod |
| `match.py` | turns, scoring, fractures, tear-offs, grips, disqualification, snapshots, replays |
| `cpu.py` | the computer opponent of the browser game, and `hold` and `random` |
| `ring.py` | the fighter-facing game: `reset`, `step`, the fight record of one fight, the fingerprint |
| `obs.py` | the observation text a fighter reads (version 2) |
| `bout.py` | plays one fight between two fighters and writes its record (faults and forfeits included); replays and verifies a record |
| `pool.py` | many rings in worker processes |
| `checks.py` | `cockpit game check`, `exact` and `bench` |
| `film.py`, `render.py`, `chicken_sounds.py` | films of a fight: pictures, names, health bars, chicken sounds |
| `server.py` | the local web server of `cockpit play` |
| `web/` | the browser client (three.js): `app.js` runs the bout, `hud.js` and `ui.css` are the interface; `lab.html` is the joint lab, at http://localhost:8811/lab.html |
| `web/look/` | the drawing: `chicken.js`, `arena.js`, `camera.js`, `fx.js` (hit effects and sound) |
| `data/` | `ladder_physics.json` (the ladder's fingerprints), `ko_fights.json` (stored fights with knockouts) |

## Known limits

- The damage constants and the 4,000 health are calibrated on computer fighters only. No person has judged
  whether the scores feel right in play.
- The web client uses the copy of three.js in `web/vendor/three/` (version 0.170.0). It needs no network connection.
- Open bouts live in the server's memory. Restarting the server ends every open bout. Saved replay
  files survive.
- The chicken is a humanoid skeleton with a chicken's skin. Its proportions are a first guess.
- Films come from the MuJoCo renderer in `render.py` and `film.py`. They show the bare shapes, not the look of the
  browser.
- The frame rate of the new look on a real GPU is not measured. The tests ran in headless Chromium
  with software rendering.
