"""Chicken soundtrack for Cockpit replays. Every sound is synthesised here; no audio files are used.

    build_soundtrack(events, duration, path)

events: list of dicts {"t": seconds, "kind": "cluck"|"phrase"|"squawk"|"thud"|"flap"|"crow"|"sad"|"huh",
                       "who": 0|1, "gain": 0..1}
"""
import wave

import numpy as np

SR = 44100
PITCH = [1.00, 1.15]        # red is the deeper bird, blue the higher one
PAN = [0.40, 0.60]          # red slightly left, blue slightly right

# v2: softer voices. Lower pitches, few harmonics with a steep roll-off, no hard tremolo, no clipping,
# a low-pass on the whole mix and a little room. v1 was harsh: square-wave tremolo, 14 harmonics,
# pitches up to 1.5 kHz and a saturating limiter.


def _formant_gain(freq, formants):
    g = np.full_like(freq, 0.04, dtype=float)
    for centre, width, amp in formants:
        g += amp * np.exp(-0.5 * ((freq - centre) / width) ** 2)
    return g


def _voice(f0, formants, n_harm=7, wobble=0.0, breath=0.0, rng=None):
    """Harmonic voice with a moving pitch `f0` (array, Hz), shaped by vocal-tract-like formants."""
    rng = rng or np.random.default_rng(0)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    out = np.zeros_like(f0)
    for k in range(1, n_harm + 1):
        fk = k * f0
        out += _formant_gain(fk, formants) / k * np.sin(k * phase) * (fk < 5000)
    if wobble > 0:                      # a gentle flutter, sine-shaped so it adds no buzz
        t = np.arange(len(f0)) / SR
        out *= 1 - wobble * (0.5 + 0.5 * np.sin(2 * np.pi * 24 * t))
    if breath > 0:
        n = rng.standard_normal(len(f0))
        n = np.convolve(n, np.ones(40) / 40, mode="same")          # soft, low-passed breath
        out += breath * n * np.abs(out).max() * 4
    return out


def _env(n, attack, decay_shape=3.0):
    t = np.linspace(0, 1, n)
    a = 0.5 - 0.5 * np.cos(np.pi * np.clip(t / max(attack, 1e-4), 0, 1))     # rounded attack
    r = 0.5 - 0.5 * np.cos(np.pi * np.clip((1 - t) / 0.25, 0, 1))            # rounded release
    return a * np.exp(-decay_shape * t) * r


def _glide(points, dur):
    """Piecewise-linear pitch contour through (position 0..1, Hz) points, lightly smoothed."""
    n = int(dur * SR)
    x = np.linspace(0, 1, n)
    f = np.interp(x, [p[0] for p in points], [p[1] for p in points])
    k = max(1, int(0.012 * SR))
    return np.convolve(np.pad(f, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")[:n]


CHICKEN = [(850, 260, 1.0), (1800, 380, 0.40)]


def cluck(who, rng, up=False):
    dur = rng.uniform(0.07, 0.10)
    p = PITCH[who] * rng.uniform(0.95, 1.06)
    pts = [(0, 300 * p), (0.3, 360 * p), (1, 250 * p)] if not up else [(0, 270 * p), (1, 400 * p)]
    f0 = _glide(pts, dur)
    return _voice(f0, CHICKEN, wobble=0.05, breath=0.01, rng=rng) * _env(len(f0), 0.15, 3.0)


def phrase(who, rng):
    """bok bok bok ba-GAWK"""
    gaps = [0.0, 0.19, 0.37, 0.54]
    out = np.zeros(int(1.2 * SR))
    for g in gaps[:3]:
        c = cluck(who, rng)
        i = int(g * SR); out[i:i + len(c)] += 0.8 * c
    s = squawk(who, rng, 0.3)
    i = int(gaps[3] * SR); out[i:i + len(s)] += s[:len(out) - i]
    return out


def squawk(who, rng, strength=1.0):
    """A startled 'bawk': short, mid-pitched, rising then falling."""
    dur = 0.16 + 0.14 * strength
    p = PITCH[who] * rng.uniform(0.96, 1.05)
    f0 = _glide([(0, 380 * p), (0.25, (520 + 130 * strength) * p), (1, 330 * p)], dur)
    return _voice(f0, CHICKEN, wobble=0.18, breath=0.02, rng=rng) * _env(len(f0), 0.12, 1.8)


def crow(who, rng):
    """cock-a-doodle-doo: four syllables, the last one longer and falling. Kept below 800 Hz."""
    p = PITCH[who]
    parts = [(0.15, [(0, 420), (1, 520)]), (0.11, [(0, 500), (1, 520)]),
             (0.26, [(0, 540), (0.6, 680), (1, 640)]),
             (0.70, [(0, 700), (0.15, 740), (0.55, 640), (1, 380)])]
    chunks = []
    for dur, pts in parts:
        f0 = _glide([(x, hz * p) for x, hz in pts], dur)
        if dur > 0.5:
            f0 = f0 * (1 + 0.012 * np.sin(2 * np.pi * 5.5 * np.arange(len(f0)) / SR))
        chunks.append(_voice(f0, CHICKEN, wobble=0.08, breath=0.015, rng=rng) * _env(len(f0), 0.12, 1.0))
        chunks.append(np.zeros(int(0.04 * SR)))
    return np.concatenate(chunks)


def sad(who, rng):
    p = PITCH[who]
    f0 = _glide([(0, 360 * p), (1, 230 * p)], 0.45)
    return _voice(f0, CHICKEN, wobble=0.10, breath=0.02, rng=rng) * _env(len(f0), 0.15, 1.4)


def huh(who, rng):
    return np.concatenate([cluck(who, rng), np.zeros(int(0.10 * SR)), cluck(who, rng, up=True)])


def thud(who, rng, strength=1.0):
    """A soft, low bump. No click."""
    n = int(0.14 * SR)
    t = np.arange(n) / SR
    body = np.sin(2 * np.pi * (78 - 120 * t) * t) * np.exp(-24 * t)
    return body * _env(n, 0.03, 0.0) * (0.5 + 0.5 * strength)


def flap(who, rng):
    out = np.zeros(int(0.34 * SR))
    for k in range(3):
        n = int(0.07 * SR)
        burst = np.convolve(rng.standard_normal(n), np.ones(90) / 90, mode="same") * np.hanning(n)
        i = int(k * 0.1 * SR); out[i:i + n] += burst
    return out


MAKERS = {"cluck": cluck, "phrase": phrase, "squawk": squawk, "crow": crow, "sad": sad, "huh": huh,
          "thud": thud, "flap": flap}
LEVEL = {"cluck": 0.16, "phrase": 0.30, "squawk": 0.42, "crow": 0.50, "sad": 0.34, "huh": 0.30, "thud": 0.45, "flap": 0.10}
PEAK = 0.5                  # -6 dBFS ceiling for the finished track


def _soften(mix):
    """Low-pass the whole track and add a short, quiet room tail."""
    from scipy.signal import butter, fftconvolve, sosfiltfilt
    sos = butter(4, 3400, btype="low", fs=SR, output="sos")
    mix = sosfiltfilt(sos, mix, axis=0)
    rng = np.random.default_rng(7)
    n = int(0.22 * SR)
    ir = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.05 * SR))
    ir = sosfiltfilt(butter(2, 2200, btype="low", fs=SR, output="sos"), ir)
    ir /= np.sqrt((ir ** 2).sum())
    wet = np.stack([fftconvolve(mix[:, c], ir)[: len(mix)] for c in range(2)], axis=1)
    return mix + 0.12 * wet


def build_soundtrack(events, duration, path, seed=0):
    rng = np.random.default_rng(seed)
    n = int((duration + 0.5) * SR)
    mix = np.zeros((n, 2))
    for e in sorted(events, key=lambda e: e["t"]):
        kind, who = e["kind"], int(e.get("who", 0))
        gain = float(e.get("gain", 1.0))
        if kind in ("squawk", "thud"):
            snd = MAKERS[kind](who, rng, min(1.0, gain))
        else:
            snd = MAKERS[kind](who, rng)
        peak = np.abs(snd).max() or 1.0
        snd = snd / peak * LEVEL[kind] * (0.5 + 0.5 * min(1.0, gain))
        i = max(0, int(e["t"] * SR))
        snd = snd[:max(0, n - i)]
        pan = 0.5 if kind == "thud" else PAN[who]
        mix[i:i + len(snd), 0] += snd * (1 - pan) * 2
        mix[i:i + len(snd), 1] += snd * pan * 2
    mix = _soften(mix)
    top = np.abs(mix).max()
    if top > PEAK:                                   # scale the whole track down, never clip or saturate
        mix *= PEAK / top
    pcm = (mix[: int(duration * SR)] * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


def events_from_timeline(timeline, t_end, winner, seed=0, hit_threshold=300.0):
    """timeline: list of (seconds, [damage_taken_red, damage_taken_blue]) in video time, one per frame."""
    rng = np.random.default_rng(seed)
    ev = [{"t": 0.15, "kind": "phrase", "who": 0}, {"t": 0.75, "kind": "phrase", "who": 1}]
    t0 = timeline[0][0]
    t = t0 + rng.uniform(1.0, 1.8)                   # sparse background clucking while they fight
    while t < t_end - 0.4:
        ev.append({"t": t, "kind": "cluck", "who": int(rng.integers(0, 2)), "gain": 0.4})
        t += rng.uniform(0.9, 2.2)
    ev.append({"t": max(0.0, t0 - 0.1), "kind": "flap", "who": 0})
    # collect hits, then thin them out so sounds never pile up
    hits = []
    prev = timeline[0][1]
    for sec, dmg in timeline[1:]:
        for p in range(2):
            d = dmg[p] - prev[p]
            if d > hit_threshold:
                hits.append((sec, p, float(np.clip(np.log10(d / hit_threshold) / 2.0, 0.1, 1.0))))
        prev = dmg
    last_thud, last_squawk_any, last_squawk = -9.0, -9.0, [-9.0, -9.0]
    for sec, p, strength in sorted(hits, key=lambda h: (round(h[0], 1), -h[2])):
        if sec - last_thud > 0.18:                   # one bump per moment, the strongest first
            ev.append({"t": sec, "kind": "thud", "who": p, "gain": strength}); last_thud = sec
        if strength >= 0.35 and sec - last_squawk[p] > 1.0 and sec - last_squawk_any > 0.3:
            ev.append({"t": sec + 0.04, "kind": "squawk", "who": p, "gain": strength})
            last_squawk[p] = sec; last_squawk_any = sec
    if winner is None:
        ev += [{"t": t_end + 0.2, "kind": "huh", "who": 0}, {"t": t_end + 0.7, "kind": "huh", "who": 1}]
    else:
        ev += [{"t": t_end + 0.2, "kind": "crow", "who": winner}, {"t": t_end + 1.5, "kind": "sad", "who": 1 - winner}]
    return ev


DEMO_KINDS = ["cluck", "phrase", "squawk", "thud", "crow", "sad", "huh"]


def demo_events(gap=2.0):
    """Each sound in turn, first for the red bird, then for the blue one, `gap` seconds apart."""
    return [{"t": 0.3 + gap * (len(DEMO_KINDS) * who + i), "kind": kind, "who": who, "gain": 1.0}
            for who in (0, 1) for i, kind in enumerate(DEMO_KINDS)]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Audition the chicken sounds without the game.")
    ap.add_argument("--demo", required=True, metavar="OUT.wav", help="write a clip with every sound in turn for both birds")
    a = ap.parse_args()
    ev = demo_events()
    build_soundtrack(ev, ev[-1]["t"] + 2.0, a.demo)
    for e in ev:
        print("%5.1f s  %-6s %s" % (e["t"], e["kind"], ["red", "blue"][e["who"]]))
    print("wrote", a.demo)
