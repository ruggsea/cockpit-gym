"""A text-only language model as a fighter: one call per turn, an observation in, 26 digits out."""
import os
import time

from .. import FORCE_LEGAL, OBS_VERSION
from ..moves import DIGITS, N, digit_token_ids


class FighterRejected(Exception):
    """The repository cannot be entered (custom code, no safetensors, no digit tokens, ...)."""


def build_input(tokenizer, obs):
    """The exact prompt, shared by the runtime and the training kit.

    The observation is one user message through the tokenizer's chat template with the generation prompt
    added. A tokenizer without a chat template gets the raw observation. Nothing else is added.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role": "user", "content": obs}], tokenize=False,
                                             add_generation_prompt=True)
    return obs


def encode_input(tokenizer, obs):
    """Token ids of build_input(). The chat template already carries its special tokens."""
    text = build_input(tokenizer, obs)
    return tokenizer(text, add_special_tokens=not getattr(tokenizer, "chat_template", None))["input_ids"]


DEFAULT_THREADS = 8      # threads per fighter in a fight; never all the cores of the machine


def n_threads():
    return int(os.environ.get("COCKPIT_THREADS") or min(DEFAULT_THREADS, os.cpu_count() or 1))


DTYPES = ("float32", "bfloat16")


def dtype_name():
    """Number format of the weights at fight time: `COCKPIT_DTYPE`, float32 unless set. bfloat16 is about
    three times faster on CPUs with AVX512-BF16 and much slower without."""
    name = os.environ.get("COCKPIT_DTYPE") or "float32"
    if name not in DTYPES:
        raise ValueError("COCKPIT_DTYPE must be one of %s, got %r" % (DTYPES, name))
    return name


class HFTextFighter:
    timed = True

    def __init__(self, repo, revision=None, slug=None, device="cpu", warm_up=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.repo, self.device = torch, repo, device
        self.slug = slug or os.path.basename(str(repo).rstrip("/"))
        self.revision = revision or "local"
        torch.set_num_threads(n_threads())
        self.dtype = dtype_name()
        try:
            self.tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
            self.model = AutoModelForCausalLM.from_pretrained(
                repo, revision=revision, trust_remote_code=False, use_safetensors=True,
                torch_dtype=getattr(torch, self.dtype)).to(device).eval()
        except Exception as e:      # any loading failure is a rejection with the loader's own message
            raise FighterRejected("cannot load %s@%s without custom code from safetensors weights: %s: %s"
                                  % (repo, self.revision, type(e).__name__, e)) from e
        self.params = sum(p.numel() for p in self.model.parameters())
        try:
            plain, spaced = digit_token_ids(self.tok)
        except ValueError as e:
            raise FighterRejected(str(e)) from e
        self.digit_of = {i: d for d in DIGITS for i in plain[d]}
        self.first_digit_of = {**self.digit_of, **{i: d for d in DIGITS for i in spaced[d]}}
        self.seconds = []
        if warm_up:
            self.move("COCKPIT %d | warm-up\nmove " % OBS_VERSION)
            self.seconds = []

    def _generate(self, ids):
        """Greedy decoding of exactly N (26) tokens, each restricted to the digit tokens."""
        torch = self.torch
        first, later, n = sorted(self.first_digit_of), sorted(self.digit_of), len(ids)
        x = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            out = self.model.generate(
                x, attention_mask=torch.ones_like(x), max_new_tokens=N, min_new_tokens=N, do_sample=False,
                num_beams=1, pad_token_id=self.tok.eos_token_id,
                prefix_allowed_tokens_fn=lambda _, seen: first if len(seen) == n else later)
        new = out[0, n:].tolist()
        return self.first_digit_of[new[0]] + "".join(self.digit_of[t] for t in new[1:])

    def _generate_free(self, ids, max_new_tokens=32):
        torch = self.torch
        with torch.no_grad():
            out = self.model.generate(torch.tensor([ids], device=self.device), max_new_tokens=max_new_tokens,
                                      do_sample=False)
        return self.tok.decode(out[0, len(ids):], skip_special_tokens=True)

    def move(self, obs):
        t0 = time.perf_counter()
        ids = encode_input(self.tok, obs)
        reply = self._generate(ids) if FORCE_LEGAL else self._generate_free(ids)
        self.seconds.append(time.perf_counter() - t0)
        return reply
