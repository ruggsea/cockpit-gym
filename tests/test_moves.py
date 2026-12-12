import pytest

from cockpit import moves


def test_control_order_is_the_spec_order():
    assert " ".join(moves.CONTROLS) == (
        "neck chest lumbar abs r_pec r_shoulder r_elbow l_pec l_shoulder l_elbow r_wrist l_wrist "
        "r_glute l_glute r_hip l_hip r_knee l_knee r_ankle l_ankle "
        "r_hip_twist l_hip_twist r_shoulder_twist l_shoulder_twist l_grip r_grip")
    assert moves.START_MOVE == "33333333333333333333333311" and moves.N == 26 and moves.N_JOINTS == 24


@pytest.mark.parametrize("text,move", [
    ("33333333333333333333333311", "33333333333333333333333311"),
    (" 12341234123412341234123412\n", "12341234123412341234123412"),
    ("\t\r\n12341234123412341234123412  \n\n", "12341234123412341234123412"),
])
def test_parse_accepts(text, move):
    assert moves.parse_move(text) == move


@pytest.mark.parametrize("text", ["", None, 33333333333333333333333311, 3.0, ["3"] * 26, b"33333333333333333333333311",
                                  "12341234 12341234 1234123412", "1234123412341\n2341234123412",
                                  "１２３４１２３４１２３４１２３４１２３４１２３４１２",
                                  "3333333333333333333311", "3333333333333333333333331",
                                  "333333333333333333333333111", "33333333333333333333333310",
                                  "33333333333333333333333315", "move 33333333333333333333333311",
                                  "3333333333333333333333331a"])
def test_parse_rejects(text):
    assert moves.parse_move(text) is None


def test_actions_round_trip():
    m = "12341234123412341234123412"
    assert moves.from_actions(moves.to_actions(m)) == m
    with pytest.raises(ValueError):
        moves.to_actions("123")


class ToyTokenizer:
    """Vocabulary with merged digits ('12'), spaced digits and one digit under two ids."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.text = {i: t for t, i in vocab.items()}

    def get_vocab(self):
        return self.vocab

    def decode(self, ids, **kw):
        return "".join(self.text[i].replace("Ġ", " ") for i in ids)


def test_digit_tokens_plain_and_spaced():
    tok = ToyTokenizer({"1": 5, "2": 6, "3": 7, "4": 8, "Ġ1": 9, "Ġ3": 10, "12": 11, "5": 12, "a1": 13, "Ġ12": 14})
    plain, spaced = moves.digit_token_ids(tok)
    assert plain == {"1": [5], "2": [6], "3": [7], "4": [8]}
    assert spaced == {"1": [9], "2": [], "3": [10], "4": []}
    assert moves.encode_move(tok, "33333333333333333333333311") == [7] * 24 + [5, 5]


def test_tokenizer_without_a_digit_is_rejected():
    tok = ToyTokenizer({"1": 5, "2": 6, "3": 7, "Ġ4": 8, "44": 9})
    with pytest.raises(moves.NoDigitTokens, match="4"):
        moves.digit_token_ids(tok)


def test_fighter_threads_are_capped(monkeypatch):
    from cockpit.fighters import hf_text
    monkeypatch.delenv("COCKPIT_THREADS", raising=False)
    monkeypatch.setattr(hf_text.os, "cpu_count", lambda: 128)
    assert hf_text.n_threads() == 8
    monkeypatch.setenv("COCKPIT_THREADS", "3")
    assert hf_text.n_threads() == 3


def test_fight_time_number_format_is_explicit(monkeypatch):
    from cockpit.fighters import hf_text
    monkeypatch.delenv("COCKPIT_DTYPE", raising=False)
    assert hf_text.dtype_name() == "float32"
    monkeypatch.setenv("COCKPIT_DTYPE", "bfloat16")
    assert hf_text.dtype_name() == "bfloat16"
    monkeypatch.setenv("COCKPIT_DTYPE", "int8")
    with pytest.raises(ValueError, match="COCKPIT_DTYPE"):
        hf_text.dtype_name()
