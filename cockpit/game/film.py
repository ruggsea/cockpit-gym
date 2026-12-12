"""Film a fight from its record: the stored moves are played again and every second frame is drawn.

The picture comes from MuJoCo's own offscreen renderer (bare shapes), with the names, the health bars and
the clock drawn on top, and the synthesised chicken soundtrack (chicken_sounds.py) laid under it. On a
machine without a screen set MUJOCO_GL=egl before starting (software rendering through Mesa is enough).
"""
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import ImageDraw, ImageFont

from .. import OPENINGS
from ..moves import to_actions
from . import chicken_sounds
from .bout import verify
from .match import Match
from .mods import load_mod
from .render import Camera
from .ring import _events as ring_events
from .ring import fingerprint, score_bout

RED, BLUE, INK, PAPER = (217, 51, 38), (38, 102, 230), (30, 30, 30), (245, 243, 238)


def ffmpeg_exe():
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _overlay(img, match, names, fonts):
    d, (w, _) = ImageDraw.Draw(img), img.size
    big, small = fonts
    hp, full = match.health(), match.rules["health"]
    bar_w, bar_h, top = int(w * 0.38), 18, 44
    for p, (colour, name) in enumerate(zip((RED, BLUE), names)):
        x0 = 16 if p == 0 else w - 16 - bar_w
        d.rectangle([x0, top, x0 + bar_w, top + bar_h], fill=PAPER, outline=INK, width=2)
        if hp is not None:
            fill = int((bar_w - 4) * hp[p] / full)
            if fill > 0:                                    # red empties towards the left edge, blue towards the right
                a = x0 + 2 + (bar_w - 4 - fill if p == 0 else 0)
                d.rectangle([a, top + 2, a + fill, top + bar_h - 2], fill=colour)
            text = "%d" % round(hp[p])
            d.text((x0 if p == 0 else x0 + bar_w - d.textlength(text, font=small), top + bar_h + 4), text, fill=INK, font=small)
        d.text((x0 if p == 0 else x0 + bar_w - d.textlength(name, font=big), 10), name, fill=colour, font=big)
    clock = "%d" % (match.rules["matchframes"] - match.frame)
    d.text(((w - d.textlength(clock, font=big)) / 2, 10), clock, fill=INK, font=big)
    if match.over:
        msg = "DRAW" if match.winner is None else "%s WINS" % names[match.winner]
        msg += " (%s)" % {"KO": "knockout", "time": "on health"}.get(match.end_reason, match.end_reason)
        d.text(((w - d.textlength(msg, font=big)) / 2, 84), msg, fill=INK, font=big)


def film(record, out_path, names=("RED", "BLUE"), sound=True, width=800, height=600, every=2, hold_seconds=2.5):
    """Write `out_path` (mp4) for a fight record. Returns True when the filmed pass gave the record again
    (bout.verify: same damage, events and fingerprint after every turn)."""
    match = Match(load_mod(overrides={"engage_distance": OPENINGS[record["opening"]]}))
    match.keep_poses = False
    cam = Camera(match, width, height)
    fonts = (ImageFont.load_default(size=26), ImageFont.load_default(size=16))
    fps = int(round(1 / match.rules["frame_dt"] / every))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    silent = out_path + ".silent.mp4" if sound else out_path
    ff = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", "%dx%d" % (width, height), "-framerate", str(fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", silent],
                          stdin=subprocess.PIPE)
    timeline, turns = [], []                    # (video seconds, damage taken by red and blue) per drawn frame

    def shot(times=1):
        img = cam.picture()
        _overlay(img, match, names, fonts)
        for _ in range(times):
            timeline.append((len(timeline) / fps, [match.points[1], match.points[0]]))
            ff.stdin.write(img.tobytes())

    try:
        shot()
        for t in record["turns"]:
            if match.over:
                break
            frames = match.play_turn([to_actions(m) for m in t["moves"]],
                                     on_frame=lambda: shot() if (match.frame % every == 0 or match.over) else None)
            damage = [float(match.rules["health"] - h) for h in match.health()]
            turns.append({"moves": t["moves"], "damage_taken": damage, "events": ring_events(frames),
                          "fingerprint": fingerprint(match)})
        final = turns[-1]["damage_taken"]
        replayed = {"turns": turns, "damage_taken": final, "winner": score_bout(final), "passive": sum(final) == 0,
                    "end": {"KO": "knockout"}.get(match.end_reason, match.end_reason) if match.over else None}
        t_end = len(timeline) / fps
        shot(int(hold_seconds * fps))
    finally:
        cam.close()
        ff.stdin.close()
        code = ff.wait()
    if code != 0:
        raise RuntimeError("ffmpeg exited with code %s while writing %s" % (code, out_path))
    if sound:
        wav = out_path + ".wav"
        events = chicken_sounds.events_from_timeline(timeline, t_end, replayed["winner"],
                                                     seed=int(sum(replayed["damage_taken"])) % 100000)
        chicken_sounds.build_soundtrack(events, len(timeline) / fps, wav)
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", silent, "-i", wav, "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "128k", "-shortest", "-movflags", "+faststart", out_path], check=True)
        os.remove(silent)
        os.remove(wav)
    return verify(record, replayed)


def _film_job(job):
    return film(*job)


def films(jobs, workers=1):
    """Film several fights, `workers` at a time, each in a process of its own. jobs: (record, out_path, names).
    Returns, per job, whether the filmed pass gave the record again. On Linux without a screen the worker
    processes draw through EGL (MUJOCO_GL=egl) unless MUJOCO_GL says otherwise; that must be set before MuJoCo
    is loaded, which is why filming never happens in the calling process."""
    env = {}
    if sys.platform == "linux" and not os.environ.get("DISPLAY") and not os.environ.get("MUJOCO_GL"):
        env["MUJOCO_GL"] = "egl"
    os.environ.update(env)
    try:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            return list(pool.map(_film_job, jobs))
    finally:
        for k in env:
            del os.environ[k]
