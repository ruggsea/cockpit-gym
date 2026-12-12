"""The fighter's page on the Hugging Face Hub: a model card written from the result files, never by hand.

    cockpit card --name "Gallo Zero" --run runs/gallo-zero --eval runs/gallo-zero/eval.json > README.md
"""
import json
import os

REPO_URL = "https://github.com/ruggsea/cockpit-gym"


def _load(path):
    with open(path) as f:
        return json.load(f)


def _record(s):
    return "%d wins, %d draws, %d losses in %d fights" % (s["win"], s["draw"], s["loss"], s["bouts"])


def fighter_card(name, run_dir, eval_path, ratings_path=None, slug=None, license="apache-2.0"):
    """Markdown with Hub front matter. `run_dir` holds train_summary.json and manifest.json from `cockpit sft`,
    `eval_path` is the file `cockpit eval --out` wrote, `ratings_path` the ladder's ratings.json once the
    fighter has fought (its row is found by `slug`)."""
    summary, manifest = _load(os.path.join(run_dir, "train_summary.json")), _load(os.path.join(run_dir, "manifest.json"))
    ev = _load(eval_path)
    standing, random = ev["standing"]["summary"], ev["random"]["summary"]
    lines = ["---", "license: %s" % license, "base_model: %s" % summary["base"], "library_name: transformers",
             "pipeline_tag: text-generation", "tags:", "- cockpit", "- fighter", "---", "",
             "# %s" % name, "",
             "A fighter for [Cockpit](%s): small language models fight as ragdoll chickens. Each turn "
             "the model reads a short text describing both chickens and answers 26 digits, one per joint "
             "(1 = drive one way, 2 = the other way, 3 = hold still, 4 = relax). Ten turns make a fight; the "
             "chicken with more health left wins, and a chicken at zero health is knocked out." % REPO_URL, "",
             "## Tale of the tape", "",
             "| | |", "|---|---|",
             "| Class | bantam-text (at most 500,000,000 parameters) |",
             "| Parameters | {:,} |".format(summary["parameters"]),
             "| Base model | `%s` |" % summary["base"]]
    if ratings_path:
        rows = [f for f in _load(ratings_path)["fighters"] if f["slug"] == slug]
        if not rows:
            raise ValueError("%s has no row for %r" % (ratings_path, slug))
        r = rows[0]
        lines += ["| Rating | %.0f (interval %.0f to %.0f; the standing chicken is fixed at 1000) |"
                  % (r["rating"], r["low"], r["high"]),
                  "| Ladder record | %d wins, %d draws, %d losses in %d fights |"
                  % (r["wins"], r["draws"], r["losses"], r["bouts"])]
    lines += ["",
              "## Evaluation in the game", "",
              "Played by `cockpit eval`, moves chosen greedily, one model (seed %s of training)." % summary["seed"], "",
              "| Opponent | Record | Fights where it never moved a joint |", "|---|---|---|",
              "| The standing chicken (never moves) | %s | %d |" % (_record(standing), standing["passive"]),
              "| Random chickens with seeds never used in training | %s | %d |" % (_record(random), random["passive"]),
              "",
              "## Training", "",
              "Supervised fine-tuning with LoRA (rank %d, merged into the weights afterwards) on moves found by "
              "search in the game. Loss on the 26 answer digits only." % summary["lora_r"], "",
              "| | |", "|---|---|",
              "| Examples | {:,} for training, {:,} held out ({} whole searches) |".format(
                  summary["train_examples"], summary["val_examples"], len(summary["val_groups"])),
              "| Epochs, steps | %d, %d |" % (summary["epochs"], summary["steps"]),
              "| Learning rate, batch size | %g, %d (%s) |" % (summary["lr"], summary["batch_size"], summary["schedule"]),
              "| Loss on held-out examples | %.3f per digit (guessing among four digits gives 1.386) |"
              % summary["final_val_loss"],
              "| Tokens trained on | {:,} |".format(summary["training_tokens"]),
              "| Time | %.0f s on %s |" % (summary["seconds"], summary["device"]),
              "| Data file | `%s`, sha256 `%s` |" % (manifest["data"], manifest["data_sha256"][:16]),
              "| Code | [`%s`](%s/tree/%s) |" % (manifest["commit"][:7], REPO_URL, manifest["commit"]),
              "",
              "## Use", "",
              "The model only makes sense inside the game. To fight with it or train your own, see the "
              "[training guide](%s/tree/main/cockpit/train)." % REPO_URL, ""]
    return "\n".join(lines)
