"""The language model as a policy: many observations in, one sampled move each, with its log-probability.

A move is 26 tokens. At every position the model's distribution is cut down to the digit tokens the referee
allows there (fighters/hf_text.py: the digits 1-4, and at the first position also their " 1"-style forms)
and renormalised. `act` samples from that (or takes the most likely token, which is what the referee does);
`score` computes the log-probability of given moves again, with gradients, for the update.

Rows of different length are padded on the left and every token gets its true position, so a row's numbers
do not depend on what else is in the batch. The model is called as body + output head, and the head only at
the positions that predict a digit: full-vocabulary scores for every prompt token would not fit in memory.

With LoRA, `act` runs on a copy of the model whose weights are base + LoRA product in one matrix per layer:
the same function up to rounding, in about half the operations per call. The copy is filled again before the
next move whenever `stale` is set, and whoever changes the trainable weights sets it: `rl.update` right after
its optimiser step, and `_load` here. `score` (the update) always runs on the LoRA model itself.
"""
import copy
import inspect
from contextlib import contextmanager

from ..fighters.hf_text import encode_input
from ..moves import DIGITS, N, digit_token_ids
from .sft import Clock


class Policy:
    def __init__(self, model, tok, device):
        import torch
        self.torch, self.model, self.tok, self.device = torch, model, tok, device
        lm = model.get_base_model() if hasattr(model, "get_base_model") else model     # under a LoRA wrapper
        self.body, self.head = getattr(lm, lm.base_model_prefix), lm.get_output_embeddings()
        # the key-value cache of earlier tokens was renamed between transformers versions
        self.cache = "cache" if "cache" in inspect.signature(self.body.forward).parameters else "past_key_values"
        plain, spaced = digit_token_ids(tok)
        later = sorted(i for d in DIGITS for i in plain[d])
        first = sorted(later + [i for d in DIGITS for i in spaced[d]])
        self.digit_of = {i: d for d in DIGITS for i in plain[d] + spaced[d]}
        self.first, self.later = torch.tensor(first, device=device), torch.tensor(later, device=device)
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        self.trainable = [p for p in model.parameters() if p.requires_grad]
        self.forward_tokens = 0                    # tokens through the model without gradients (rollouts)
        self.clock = Clock(device)                 # seconds per stage: "moves" and "merge" here, the rest in rl.py
        self.player, self.stale = None, True       # the copy that chooses moves, and whether it is out of date
        if hasattr(model, "get_base_model"):
            plain = copy.deepcopy(model).merge_and_unload().eval().requires_grad_(False)
            self.player = getattr(plain, plain.base_model_prefix), plain.get_output_embeddings()
            self.lora = [(layer, plain.get_submodule(name[len("base_model.model."):]))      # each LoRA layer and its twin
                         for name, layer in model.named_modules() if hasattr(layer, "get_delta_weight")]

    def encode(self, observations):
        """Token ids of each prompt, built by the function the referee's runtime uses."""
        return [encode_input(self.tok, obs) for obs in observations]

    def _pad(self, rows):
        torch = self.torch
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, width - len(r):] = torch.tensor(r)
            mask[i, width - len(r):] = 1
        positions = (mask.cumsum(1) - 1).clamp(min=0)
        return ids.to(self.device), mask.to(self.device), positions.to(self.device)

    def _allowed(self, k):
        return self.first if k == 0 else self.later

    def _player(self):
        """The (body, head) that choose moves: the merged copy, filled again first if the weights changed since."""
        if self.player is None:
            return self.body, self.head
        if self.stale:
            with self.clock("merge"), self.torch.no_grad():
                for layer, twin in self.lora:
                    twin.weight.copy_(layer.base_layer.weight + layer.get_delta_weight(layer.active_adapters[0]))
            self.stale = False
        return self.player

    def act(self, prompts, greedy=False):
        """One move per prompt. Returns (moves as 26-digit strings, token ids (B, 26), log-probability of each move (B,))."""
        torch = self.torch
        body, head = self._player()
        with self.clock("moves"), torch.no_grad():
            ids, mask, positions = self._pad(prompts)
            length = mask.sum(1, keepdim=True)
            out = body(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True)
            tokens, logp = [], torch.zeros(len(prompts), device=self.device)
            for k in range(N):
                allowed = self._allowed(k)
                dist = torch.log_softmax(head(out.last_hidden_state[:, -1])[:, allowed].float(), dim=-1)
                pick = dist.argmax(-1) if greedy else torch.multinomial(dist.exp(), 1).squeeze(1)
                logp += dist.gather(1, pick[:, None]).squeeze(1)
                tokens.append(allowed[pick])
                if k < N - 1:
                    mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
                    out = body(input_ids=tokens[-1][:, None], attention_mask=mask, position_ids=length + k,
                               use_cache=True, **{self.cache: getattr(out, self.cache)})
            tokens = torch.stack(tokens, dim=1).cpu()
        self.forward_tokens += sum(len(p) for p in prompts) + (N - 1) * len(prompts)
        moves = ["".join(self.digit_of[t] for t in row) for row in tokens.tolist()]
        return moves, tokens, logp.cpu()

    def score(self, prompts, tokens):
        """Log-probability (B,) and entropy (B,) of whole moves, each the sum over the 26 positions, and the
        cut-down distributions themselves (first position, later positions). Gradients flow unless the caller
        turned them off."""
        torch = self.torch
        tokens = torch.as_tensor(tokens)
        ids, mask, positions = self._pad([p + t for p, t in zip(prompts, tokens.tolist())])
        hidden = self.body(input_ids=ids, attention_mask=mask, position_ids=positions).last_hidden_state
        scores = self.head(hidden[:, -N - 1:-1])                       # position j predicts token j + 1
        dists = (torch.log_softmax(scores[:, 0][:, self.first].float(), dim=-1),
                 torch.log_softmax(scores[:, 1:][:, :, self.later].float(), dim=-1))
        tokens = tokens.to(self.device)
        logp = dists[0][tokens[:, :1] == self.first].view(len(prompts))                         # the chosen token's entry
        logp = logp + dists[1][tokens[:, 1:, None] == self.later].view(len(prompts), N - 1).sum(1)
        entropy = -(dists[0].exp() * dists[0]).sum(-1) - (dists[1].exp() * dists[1]).sum(-1).sum(-1)
        return logp, entropy, dists

    def snapshot(self):
        """A frozen copy of the weights being trained (the LoRA matrices)."""
        return [p.detach().clone() for p in self.trainable]

    @contextmanager
    def borrowed(self, weights):
        """Play with another snapshot's weights inside the block, then put the learner's back."""
        own = self.snapshot()
        self._load(weights)
        try:
            yield
        finally:
            self._load(own)

    def _load(self, weights):
        with self.torch.no_grad():
            for p, w in zip(self.trainable, weights):
                p.copy_(w)
        self.stale = True
