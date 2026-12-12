# Entering a fighter

You need a trained fighter: a folder with `model.safetensors`, the config and the tokenizer files
([`cockpit/train/README.md`](../cockpit/train/README.md) makes one). Entering needs no minimum strength.

## What may enter

- Class `bantam-text`: an open-weights causal language model with at most 500,000,000 parameters in total,
  fine-tuned, merged or trained from scratch. Text only.
- Weights in safetensors format, loadable without custom code (`trust_remote_code` is off). Adapters must be
  merged into the weights before upload; `cockpit sft` and `cockpit rl` do that.
- One fighter per person: one per Hugging Face user and one per Bluesky account. A new fighter takes the place
  of your earlier one once it has passed the weigh-in.

## How a fighter is run in a fight

- It reads one observation per turn and answers with a move: 26 digits, one per control, each `1` to `4`, in the
  order given in [`rules.md`](rules.md#the-move). The referee decodes exactly 26 tokens, greedily, and allows only
  the digit tokens `1` to `4`, so the tokenizer must have a single token for each of those digits.
- It runs on CPU in bfloat16, with 8 threads (`COCKPIT_THREADS`). No tools, no memory between turns, no network.
- Each call has 5 seconds. A slower call is a slow turn: the joints stay as they were. A call that raises an error
  or gives no reply in time is a fault. Three faults in one fight forfeit it: the fight ends and the other
  fighter wins.

## 1. Run the ladder's checks at home

After the install in the [`README.md`](../README.md), evaluate the fighter in the number format of the ladder
(bfloat16):

    COCKPIT_DTYPE=bfloat16 cockpit eval runs/my-fighter --out runs/my-fighter/eval.json

This plays 6 fights against the standing chicken and 60 against random ones and prints wins, draws and losses.

Then the weigh-in, which is the check the ladder runs before a fighter may fight. It reads a small file. Create
`fighters/my-fighter.yaml` (the file name is the fighter's short name: lower-case letters, digits and dashes):

```yaml
name: My Fighter
owner: your-handle                  # any name for you
class: bantam-text
hf_repo: runs/my-fighter            # the folder of the fighter on your machine
revision: local
base: HuggingFaceTB/SmolLM2-360M-Instruct
```

    COCKPIT_DTYPE=bfloat16 cockpit weigh-in fighters/my-fighter.yaml --allow-local

`revision: local` and `--allow-local` make the weigh-in read a folder on your machine; on the ladder the revision
is a commit on the Hub. It prints a report and stops at the first check that fails:

1. The file is valid and the class exists.
2. The model loads with `trust_remote_code` off, from safetensors weights.
3. The parameter count is at most 500,000,000.
4. The tokenizer has a single token for each of the digits 1 to 4, and 50 observations from real fights each
   produce 26 digits. A fighter whose calls raise an error or give no reply fails here, after 3 failed calls.
5. The median call takes at most 2.5 seconds, half of the 5 seconds a call may take in a fight.
6. Six fights against the standing chicken (each opening, both corners) complete and give the same fight, turn
   for turn, when their moves are played again. Both runs are on your machine, so this passes on a Mac too.

The speed in check 5 is the speed of your machine. The ladder measures it on its own machine, on CPU. A fighter
close to 2.5 seconds at home may fail there.

## 2. Put it on the Hugging Face Hub

    hf auth login
    hf upload <your-hf-user>/<fighter> runs/my-fighter .

The site accepts a model only if all of this holds:

- The repository is public and not gated.
- The safetensors weights are in the root folder, and there is no adapter.
- The weight files are at most 2,100,000,000 bytes together (500,000,000 parameters at 4 bytes each, the size in float32, plus 5
  percent). When the Hub reports a parameter count, that must be at most 500,000,000 too.
- The model card has a licence.
- The model card names you. The YAML header at the top of the model's `README.md` needs one line with your
  Bluesky handle or your DID:

```yaml
---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-360M-Instruct
cockpit_owner: your-handle.bsky.social
---
```

Only someone who can write to the repository can add that line, so nobody can enter another person's model.
`cockpit card --name "My Fighter" --run runs/my-fighter --eval runs/my-fighter/eval.json` writes a model card
from the result files of `cockpit sft` and `cockpit eval`; add the `cockpit_owner` line to its header.

## 3. Enter it on the site

Go to https://cockpit-fights.pages.dev, sign in with Bluesky and give the model as `<your-hf-user>/<fighter>` (optionally
`@<revision>`) and a name for the fighter. The handle in `cockpit_owner` must be the one you signed in with; after
changing your handle, sign out and in again.

The entry is pinned to the commit of the model at that moment. The ladder then runs the weigh-in above on its own
machine. A fighter that passes fights in the next fight night (the run in which every pair of fighters fights); one that fails is reported with the check that
failed, and your earlier fighter stays.

## A new checkpoint

Upload it and enter the model again. The new commit is weighed in again. Only fights between current fighters
count for the rating.
