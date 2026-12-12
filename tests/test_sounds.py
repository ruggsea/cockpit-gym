import wave

import numpy as np

from cockpit.cli import main
from cockpit.game import chicken_sounds as cs


def read(path):
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (2, cs.SR, 2)
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2) / 32767


def test_demo_has_every_sound_for_both_birds(tmp_path):
    ev = cs.demo_events()
    assert [(e["kind"], e["who"]) for e in ev] == [(k, w) for w in (0, 1) for k in cs.DEMO_KINDS]
    assert cs.DEMO_KINDS == ["cluck", "phrase", "squawk", "thud", "crow", "sad", "huh"]
    try:
        main(["sounds", "--demo", str(tmp_path / "demo.wav")])
    except SystemExit as e:
        assert e.code == 0
    a = read(tmp_path / "demo.wav")
    assert abs(a).max() <= cs.PEAK + 1e-3                        # never above the -6 dB ceiling
    for e in ev:                                                 # each slot is audible
        seg = a[int(e["t"] * cs.SR): int((e["t"] + 1.5) * cs.SR)]
        assert abs(seg).max() > 0.05, e


def test_events_follow_the_damage_timeline():
    tl = [(1.0 + i / 30, [0.0, 0.0]) for i in range(60)]
    tl += [(3.0, [0.0, 5000.0]), (3.1, [0.0, 5000.0]), (5.0, [400.0, 5000.0])]
    ev = cs.events_from_timeline(tl, 6.0, winner=0, seed=1)
    thuds = [e for e in ev if e["kind"] == "thud"]
    assert [(round(e["t"], 1), e["who"]) for e in thuds] == [(3.0, 1), (5.0, 0)]
    squawks = [e for e in ev if e["kind"] == "squawk"]
    assert len(squawks) == 1 and squawks[0]["who"] == 1          # only the hard hit makes the victim squawk
    assert [(e["kind"], e["who"]) for e in ev[-2:]] == [("crow", 0), ("sad", 1)]
    draw = cs.events_from_timeline(tl[:60], 6.0, winner=None, seed=1)
    assert [e["kind"] for e in draw[-2:]] == ["huh", "huh"] and not [e for e in draw if e["kind"] == "thud"]


def test_soundtrack_has_the_asked_duration(tmp_path):
    cs.build_soundtrack([{"t": 0.2, "kind": "flap", "who": 0}, {"t": 0.5, "kind": "thud", "who": 1, "gain": 0.5}],
                        2.0, str(tmp_path / "t.wav"))
    assert len(read(tmp_path / "t.wav")) == 2 * cs.SR
