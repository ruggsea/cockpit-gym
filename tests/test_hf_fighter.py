"""Fighter runtime against a real small model. Marked `model`: downloads SmolLM2-135M-Instruct (about 270 MB)."""
import pytest

from cockpit.fighters.scripted import Standing
from cockpit.game.bout import play_bout
from cockpit.game.obs import observe
from cockpit.moves import is_legal
from tests.conftest import spec_state

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def fighter():
    from cockpit.fighters.hf_text import HFTextFighter
    return HFTextFighter(BASE)


def test_prompt_is_one_user_message_with_generation_prompt(fighter):
    from cockpit.fighters.hf_text import build_input, encode_input
    text = build_input(fighter.tok, "OBS\nmove ")
    assert text.endswith("<|im_start|>user\nOBS\nmove <|im_end|>\n<|im_start|>assistant\n")
    ids = encode_input(fighter.tok, "OBS\nmove ")
    assert fighter.tok.decode(ids) == text                      # no special token added twice

    class NoTemplate:
        chat_template = None
    assert build_input(NoTemplate(), "OBS") == "OBS"


def test_digit_tokens_are_single_tokens(fighter):
    assert sorted(set(fighter.digit_of.values())) == ["1", "2", "3", "4"]
    assert all(fighter.tok.decode([i]) == d for i, d in fighter.digit_of.items())
    assert len(fighter.first_digit_of) >= len(fighter.digit_of)


def test_untrained_model_always_makes_a_legal_move(fighter, ring):
    assert is_legal(fighter.move(observe(spec_state(), 0, 3)))
    assert fighter.params == 134_515_008
    for corner in (0, 1):
        red, blue = (fighter, Standing()) if corner == 0 else (Standing(), fighter)
        rec = play_bout(ring, red, blue, "close", "m2_%d" % corner)
        assert all(is_legal(t["moves"][corner]) and not t["slow"][corner] for t in rec["turns"])
        assert all(t["seconds"][corner] > 0 and t["seconds"][1 - corner] == 0.0 for t in rec["turns"])


def test_forced_decoding_equals_argmax_over_digits(fighter):
    """The first forced digit is the highest-scoring digit token of an unconstrained forward pass."""
    import torch

    from cockpit.fighters.hf_text import encode_input
    obs = observe(spec_state(), 1, 5)
    ids = encode_input(fighter.tok, obs)
    with torch.no_grad():
        logits = fighter.model(input_ids=torch.tensor([ids])).logits[0, -1]
    best = max(fighter.first_digit_of, key=lambda i: float(logits[i]))
    assert fighter.move(obs)[0] == fighter.first_digit_of[best]


def test_sft_round_trip_learns_one_example(tmp_path, fighter):
    """Two dozen steps on one pair: the saved, merged fighter loads from safetensors and plays that move."""
    import json
    import os

    from cockpit.train import sft
    ex = {"input": observe(spec_state(), 0, 3), "output": "12341234123412341234123412"}
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(ex) for _ in range(8)) + "\n")
    out = str(tmp_path / "fighter")
    s = sft.train(BASE, str(data), out, epochs=6, lr=1e-3, batch_size=4, lora_r=8, device="cpu", log=lambda m: None)
    assert s["parameters"] == s["base_parameters"] == 134_515_008 and s["steps"] == 12
    assert os.path.exists(os.path.join(out, "model.safetensors"))
    assert sft.exact_match(out, str(data), n=1) == (1, 1)
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert len(m["commit"]) >= 7 and len(m["data_sha256"]) == 64 and m["seed"] == 0 and m["model_path"] == os.path.abspath(out)
