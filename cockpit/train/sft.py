"""Fine-tune a base model on (observation, move) pairs. Loss on the 26 output tokens only.

The prompt is built by the same function as at fight time (fighters.hf_text.encode_input) and the target
is the same 26 single-digit tokens the referee decodes (moves.encode_move). LoRA weights are trained and merged before
saving, so the output folder loads like any plain checkpoint.
"""
import copy
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from contextlib import contextmanager

from ..fighters.hf_text import encode_input, n_threads
from ..moves import encode_move
from .make_dataset import read_jsonl


def code_commit():
    """The commit the code runs from: COCKPIT_COMMIT (set where the checkout is a plain copy), else git."""
    if os.environ.get("COCKPIT_COMMIT"):
        return os.environ["COCKPIT_COMMIT"]
    here = os.path.dirname(os.path.abspath(__file__))
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True).stdout.strip()


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def group_of(ex):
    """The search an example comes from. Examples of one search are near-copies, so they stay on one side of the split."""
    return (ex.get("meta") or {}).get("teacher", "none")


def split_groups(examples, val_fraction, seed):
    """Names of the searches held out for validation: a seeded pick of whole searches, never single examples."""
    groups = sorted({group_of(ex) for ex in examples})
    n = round(val_fraction * len(groups)) if len(groups) > 1 else 0
    return set(random.Random(seed).sample(groups, n))


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Clock:
    """Seconds spent in each named stage of training. On a GPU both edges of a stage wait for the GPU, which
    otherwise runs behind Python, so that a stage is charged its own work and not its neighbour's."""

    def __init__(self, device="cpu"):
        self.seconds, self.wait = {}, None
        if str(device).startswith("cuda"):
            import torch
            self.wait = torch.cuda.synchronize

    @contextmanager
    def __call__(self, stage):
        self.wait and self.wait()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.wait and self.wait()
            self.seconds[stage] = self.seconds.get(stage, 0.0) + time.perf_counter() - t0

    def since(self, before):
        """Seconds per stage added since `before`, an earlier copy of `seconds`."""
        return {k: round(v - before.get(k, 0.0), 3) for k, v in self.seconds.items() if v > before.get(k, 0.0)}


def lora_config(r):
    """The LoRA settings of the kit, shared by sft.py and rl.py: every linear layer, alpha = 2 x rank."""
    from peft import LoraConfig
    return LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")


def encode_example(tok, ex):
    x = encode_input(tok, ex["input"])
    y = encode_move(tok, ex["output"])
    return x + y, [-100] * len(x) + y


def collate(batch, pad_id):
    import torch
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(y)] = torch.tensor(y)
        mask[i, :len(x)] = 1
    return ids, labels, mask


def answer_loss(model, ids, mask, labels):
    """Mean cross-entropy over the answer tokens: the number `model(..., labels=labels).loss` gives, but the output
    layer (one score per vocabulary entry, 49,152 for SmolLM2) is computed only at the 26 positions that predict
    an answer token and not at every prompt token."""
    import torch
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model     # under a LoRA wrapper
    hidden = getattr(lm, lm.base_model_prefix)(input_ids=ids, attention_mask=mask).last_hidden_state
    asked = labels[:, 1:] != -100                                                   # position j predicts token j + 1
    scores = lm.get_output_embeddings()(hidden[:, :-1][asked])
    return torch.nn.functional.cross_entropy(scores.float(), labels[:, 1:][asked])


VAL_BATCH = 64          # validation keeps no gradients, so it takes larger batches than training; same number


def validation_loss(model, val_rows, pad_id, device):
    """Mean loss on the 26 answer digits over the held-out searches, or None without any. Computed on a copy with
    the LoRA matrices folded into the weights: the model the run will save, in fewer operations."""
    import torch
    if not val_rows:
        return None
    net, total = copy.deepcopy(model).merge_and_unload().eval(), 0.0
    with torch.no_grad():
        for i in range(0, len(val_rows), VAL_BATCH):
            ids, labels, mask = collate(val_rows[i:i + VAL_BATCH], pad_id)
            total += float(answer_loss(net, ids.to(device), mask.to(device), labels.to(device))) * len(ids)
    return total / len(val_rows)


def train(base, data, out_dir, epochs=3, lr=2e-4, batch_size=8, lora_r=16, device=None, max_steps=None,
          seed=0, revision=None, log=print, val_fraction=0.125, eval_every=50, warmup=0.05):
    """Writes manifest.json (command, commit, seed, data hash) beside the weights."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or pick_device()
    commit = code_commit()                          # asked first: a run that cannot name its commit stops before training
    torch.set_num_threads(n_threads())              # on CPU: COCKPIT_THREADS (default 8), never every core
    random.seed(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(base, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, trust_remote_code=False,
                                                 torch_dtype=torch.float32).to(device)
    base_params = sum(p.numel() for p in model.parameters())
    from peft import get_peft_model
    model = get_peft_model(model, lora_config(lora_r))
    examples = read_jsonl(data)
    held_out = split_groups(examples, val_fraction, seed)
    rows = [encode_example(tok, ex) for ex in examples if group_of(ex) not in held_out]
    val_rows = [encode_example(tok, ex) for ex in examples if group_of(ex) in held_out]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    total = max_steps or epochs * math.ceil(len(rows) / batch_size)
    ramp = max(1, int(warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: (k + 1) / ramp if k < ramp else 0.5 * (1 + math.cos(math.pi * (k - ramp) / max(1, total - ramp))))

    os.makedirs(out_dir, exist_ok=True)
    step, tokens, t0, done, last_val, clock = 0, 0, time.time(), False, None, Clock(device)
    model.train()
    with open(os.path.join(out_dir, "train_log.jsonl"), "w") as logf:
        for epoch in range(epochs):
            order = list(range(len(rows)))
            random.shuffle(order)
            for i in range(0, len(order), batch_size):
                before = dict(clock.seconds)
                with clock("batch"):
                    ids, labels, mask = collate([rows[j] for j in order[i:i + batch_size]], pad_id)
                    ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
                with clock("forward"):
                    loss = answer_loss(model, ids, mask, labels)
                with clock("backward"):
                    loss.backward()
                    last = float(loss.detach())
                with clock("optimiser"):
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                step += 1
                tokens += int(mask.sum())
                line = {"step": step, "epoch": epoch + 1, "loss": last, "lr": sched.get_last_lr()[0]}
                if val_rows and (step % eval_every == 0 or step == 1 or step == total):
                    with clock("validation"):
                        line["val_loss"] = last_val = validation_loss(model, val_rows, pad_id, device)
                    log("step %d epoch %d loss %.4f val_loss %.4f" % (step, epoch + 1, last, last_val))
                line["stage_seconds"] = clock.since(before)
                logf.write(json.dumps(line) + "\n")
                logf.flush()
                if max_steps and step >= max_steps:
                    done = True
                    break
            if done:
                break
    model = model.eval().merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    params = sum(p.numel() for p in model.parameters())
    summary = {"base": base, "data": data, "examples": len(rows), "epochs": epochs, "steps": step, "lr": lr,
               "batch_size": batch_size, "lora_r": lora_r, "seed": seed, "device": device,
               "parameters": params, "base_parameters": base_params, "training_tokens": tokens,
               "seconds": round(time.time() - t0, 1), "stage_seconds": clock.since({}),
               "final_loss": last, "final_val_loss": last_val,
               "train_examples": len(rows), "val_examples": len(val_rows), "val_groups": sorted(held_out),
               "schedule": "linear warmup %.2f then cosine to 0" % warmup,
               "estimated_flops": 6.0 * params * tokens}
    with open(os.path.join(out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    manifest = {"command": " ".join(sys.argv), "commit": commit, "seed": seed,
                "data": data, "data_sha256": sha256_of(data), "base": base, "base_revision": revision,
                "model_path": os.path.abspath(out_dir),
                "config": {k: summary[k] for k in ("epochs", "lr", "batch_size", "lora_r")},
                "device": device, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    log(json.dumps(summary))
    return summary


def exact_match(model_dir, data, n=50, seed=0, groups=None, held_out=False):
    """How many sampled examples the saved fighter reproduces exactly. With `groups` (the held-out searches from
    train_summary.json): held_out=False samples the training side (a memorisation check), True the validation side."""
    from ..fighters.hf_text import HFTextFighter
    rows = read_jsonl(data)
    if groups is not None:
        rows = [ex for ex in rows if (group_of(ex) in groups) == held_out]
    random.Random(seed).shuffle(rows)
    rows = rows[:n]
    if not rows:
        return 0, 0
    f = HFTextFighter(model_dir, warm_up=False)
    hits = sum(f.move(ex["input"]) == ex["output"] for ex in rows)
    return hits, len(rows)
