"""The move: 26 characters, one per control, each 1-4. Also the digit tokens of a tokenizer."""
from .game.mods import CONTROLS, JOINTS

N = len(CONTROLS)                       # 26: 24 joints, then the two wing grips
N_JOINTS = len(JOINTS)
DIGITS = "1234"                         # joints: 1 and 2 drive, 3 holds, 4 relaxes; grips: 1-2 open, 3-4 closed
START_MOVE = "3" * N_JOINTS + "11"      # all joints hold, both grips open


def is_legal(move):
    return isinstance(move, str) and len(move) == N and all(c in DIGITS for c in move)


def parse_move(text):
    """The move in a fighter's reply, or None. The reply must be a string of exactly 26 digits 1-4; whitespace
    before and after it is ignored, whitespace between the digits is not allowed. Anything that is not a
    string (None, a number, a list) is no move."""
    if not isinstance(text, str):
        return None
    move = text.strip()
    return move if is_legal(move) else None


def to_actions(move):
    """Move string -> list of 26 ints for the game."""
    if not is_legal(move):
        raise ValueError("not a legal move: %r" % (move,))
    return [int(c) for c in move]


def from_actions(states):
    return "".join(str(int(s)) for s in states)


class NoDigitTokens(ValueError):
    pass


def digit_token_ids(tokenizer):
    """Token ids whose decoded text is exactly one digit 1-4.

    Returns (plain, spaced): two dicts digit -> sorted ids. `plain` decode to "1".."4"; `spaced` decode
    to " 1".." 4" and are allowed only at the first position. Raises NoDigitTokens when one of the four
    digits has no single-token form.
    """
    plain = {d: [] for d in DIGITS}
    spaced = {d: [] for d in DIGITS}
    for tok, i in tokenizer.get_vocab().items():
        if not any(d in tok for d in DIGITS) or len(tok) > 3:
            continue
        text = tokenizer.decode([i], clean_up_tokenization_spaces=False)
        if text in plain:
            plain[text].append(i)
        elif len(text) == 2 and text[0] == " " and text[1] in spaced:
            spaced[text[1]].append(i)
    missing = [d for d in DIGITS if not plain[d]]
    if missing:
        raise NoDigitTokens("tokenizer has no single token for digit(s) %s" % ", ".join(missing))
    return ({d: sorted(v) for d, v in plain.items()}, {d: sorted(v) for d, v in spaced.items()})


def encode_move(tokenizer, move):
    """The 26 token ids a fighter is trained to produce: one single-digit token per control."""
    plain, _ = digit_token_ids(tokenizer)
    to_actions(move)                      # raises on an illegal move
    return [plain[c][0] for c in move]
