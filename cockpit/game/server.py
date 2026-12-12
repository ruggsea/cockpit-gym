"""Local web server for playing bouts in a browser: hot-seat, against the computer, or two browsers
over the network (each takes a corner). Standard library only.

    cockpit play --port 8811
"""
import json
import os
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .cpu import make_fighter
from .match import Match
from .mods import CONTROLS, GRIP_HAND, JOINTS, PRESETS, load_mod

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def skeleton(preset="classic"):
    """One chicken at rest, for the joint lab: every body with its parent, its offset from the
    parent, its joint (axis in the body frame, range, labels) and its shapes."""
    import mujoco

    from .mods import PRESETS as _P
    m = Match(load_mod(None, _P.get(preset, {})))
    M = m.m
    bodies = []
    for name in m.body_names:
        b = m.body_id[0][name]
        parent = M.body_parentid[b]
        pname = next((n for n, i in m.body_id[0].items() if i == parent), None)
        joint = None
        if pname is not None:
            jid = M.body_jntadr[b]
            jn = mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_JOINT, jid)[3:]
            t = m.jt[jn]
            joint = {"name": jn, "axis": M.jnt_axis[jid].round(4).tolist(), "range": list(t["range"]),
                     "labels": list(t["labels"]), "strength": t["strength"], "speed": t["speed"],
                     "control": CONTROLS.index(jn)}
        pos = M.body_pos[b].round(4).tolist() if pname else [0.0, 0.0, float(M.body_pos[b][2])]
        bodies.append({"name": name, "parent": pname, "pos": pos, "joint": joint})
    geoms = [g for g in m.geoms() if g["fighter"] == 0]
    return {"bodies": bodies, "geoms": geoms, "controls": CONTROLS}
SESSIONS = {}


def _hex_rgba(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0]


# How the page draws a bout: breed and costume per corner, the arena, the shading style. The server
# only stores these and hands them back; the lists of valid ids live in web/look/. Nothing here
# reaches the physics or a fighter.
DEFAULT_LOOK = {"looks": [{"breed": "shamo", "costume": "none"}, {"breed": "leghorn", "costume": "none"}],
                "arena": "wantilan", "style": "toon"}
_ID = re.compile(r"^[a-z0-9_-]{1,32}$")


def _id(value, default):
    return value if isinstance(value, str) and _ID.match(value) else default


def clean_look(looks=None, arena=None, style=None):
    """Loose check of the look options: short lower-case ids in the known shape. Anything else
    falls back to the default for that field."""
    out = []
    for f in range(2):
        d = DEFAULT_LOOK["looks"][f]
        got = looks[f] if isinstance(looks, list) and len(looks) == 2 and isinstance(looks[f], dict) else {}
        out.append({"breed": _id(got.get("breed"), d["breed"]), "costume": _id(got.get("costume"), d["costume"])})
    return {"looks": out, "arena": _id(arena, DEFAULT_LOOK["arena"]), "style": _id(style, DEFAULT_LOOK["style"])}


class Session:
    def __init__(self, mode, preset="classic", rules=None, ai="cpu", mod_path=None, accent=None, fighters=None,
                 look=None):
        overrides = dict(PRESETS.get(preset, {}))
        overrides.update(rules or {})
        self.mod = load_mod(mod_path, overrides)
        if accent:
            self.mod["accent"] = [_hex_rgba(c) for c in accent]
        self.match = Match(self.mod)
        self.look = look or clean_look()      # {"looks", "arena", "style"}: drawing only
        self.mode = mode                      # watch | hotseat | cpu | online
        self.ai = make_fighter(ai, seed=secrets.randbelow(10 ** 6)) if mode == "cpu" else None
        self.fighter_specs = list(fighters or ["cpu", "cpu"]) if mode == "watch" else None
        self.fighters = ([make_fighter(f, seed=secrets.randbelow(10 ** 6)) for f in self.fighter_specs]
                         if mode == "watch" else None)
        self.pending = [None, None]
        self.pending_since = 0.0
        self.frames = [self._frame0()]
        self.undo = []
        self.seats = {}                       # online: token -> corner
        self.lock = threading.Lock()
        self.id = secrets.token_hex(4)

    def _frame0(self):
        m = self.match
        return {"frame": m.frame, "poses": m.poses(), "events": [], "points": [round(x, 1) for x in m.points]}

    def info(self):
        m = self.match
        jt = m.jt
        return {"id": self.id, "mode": self.mode, "rules": self.mod["rules"], "names": self.mod["player_names"],
                "accent": self.mod["accent"], "parts": m.body_names, "geoms": m.geoms(),
                "looks": self.look["looks"], "arena": self.look["arena"], "style": self.look["style"],
                "controls": CONTROLS,
                "joints": {j: {"part": jt[j]["body"], "labels": jt[j]["labels"]} for j in JOINTS},
                "grips": {g: GRIP_HAND[g] for g in GRIP_HAND},
                "fighters": self.fighter_specs or (["you", self.ai.name] if self.ai else ["player", "player"])}

    def state(self):
        m = self.match
        return {"turn": m.turn, "frame": m.frame, "states": m.states, "points": [round(x, 1) for x in m.points],
                "result": m.result(), "pending": [s is not None for s in self.pending],
                "fractured": [sorted(f) for f in m.fractured], "broken": [sorted(b) for b in m.broken],
                "grips": m.grips, "n_frames": len(self.frames),
                "clock": max(0, round(self.mod["rules"].get("turn_time", 0) - (time.time() - self.pending_since)))
                if self.mode == "online" and self.pending.count(None) == 1 and self.mod["rules"].get("turn_time") else None,
                "can_undo": bool(self.undo) and self.mode != "online"}

    def watch_turn(self):
        """Computer against computer: both fighters choose, then the turn runs."""
        moves = [self.fighters[p].move(self.match, p) or list(self.match.states[p]) for p in range(2)]
        self.undo.append((self.match.snapshot(), len(self.frames)))
        frames = self.match.play_turn(moves)
        self.frames.extend(frames)
        return frames

    def commit(self, p, states):
        if self.mode == "watch":
            return self.watch_turn()
        states = [int(s) for s in states]
        if len(states) != len(CONTROLS) or any(s not in (1, 2, 3, 4) for s in states):
            raise ValueError("a move is %d states, each 1-4" % len(CONTROLS))
        self.pending[p] = states
        self.pending_since = time.time()
        if self.mode == "cpu":
            self.pending[1] = self.ai.move(self.match, 1) or list(self.match.states[1])
        if None in self.pending:
            return []
        self.undo.append((self.match.snapshot(), len(self.frames)))
        frames = self.match.play_turn(self.pending)
        self.pending = [None, None]
        self.frames.extend(frames)
        return frames

    def take_back(self):
        if not self.undo:
            return
        snap, n = self.undo.pop()
        self.match.restore(snap)
        del self.frames[n:]
        self.pending = [None, None]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, default=float).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/skeleton":
            return self._send(200, skeleton())
        if path in ("/", "/index.html"):
            path = "/index.html"
        f = os.path.normpath(os.path.join(WEB, path.lstrip("/")))
        if f.startswith(WEB) and os.path.isfile(f):
            ctype = {"html": "text/html; charset=utf-8", "js": "text/javascript; charset=utf-8",
                     "css": "text/css; charset=utf-8", "json": "application/json; charset=utf-8",
                     "woff2": "font/woff2", "png": "image/png", "svg": "image/svg+xml"
                     }.get(f.rsplit(".", 1)[-1].lower(), "application/octet-stream")
            with open(f, "rb") as fh:
                return self._send(200, fh.read(), ctype)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
            out = self.api(self.path.split("?")[0], req)
            self._send(200, out)
        except Exception as e:      # report the error to the page rather than dropping the request
            self._send(400, {"error": "%s: %s" % (type(e).__name__, e)})

    def api(self, path, req):
        if path == "/api/new":
            s = Session(req.get("mode", "watch"), req.get("preset", "classic"), req.get("rules"), req.get("ai", "cpu"),
                        accent=req.get("accent"), fighters=req.get("fighters"),
                        look=clean_look(req.get("looks"), req.get("arena"), req.get("style")))
            SESSIONS[s.id] = s
            out = {"info": s.info(), "state": s.state(), "frames": s.frames}
            if s.mode == "online":
                tok = secrets.token_hex(8)
                s.seats[tok] = 0
                out["seat"], out["token"] = 0, tok
            return out
        if path == "/api/presets":
            return {"presets": PRESETS, "rules": load_mod()["rules"]}
        if path == "/api/load_replay":
            rep = req["replay"]
            old = rep.get("look") if isinstance(rep.get("look"), dict) else {}     # replays saved before the looks have none
            s = Session("hotseat", look=clean_look(old.get("looks"), old.get("arena"), old.get("style")))
            s.mod = rep["mod"]
            s.match = Match(s.mod)
            s.frames = [s._frame0()]
            for controls in rep["history"]:
                s.frames.extend(s.match.play_turn(controls))
            SESSIONS[s.id] = s
            return {"info": s.info(), "state": s.state(), "frames": s.frames}
        s = SESSIONS.get(req.get("game"))
        if s is None:
            raise KeyError("no such game")
        with s.lock:
            if path == "/api/join":
                if s.mode != "online" or 1 in s.seats.values():     # corners taken: watch as a spectator
                    return {"info": s.info(), "state": s.state(), "frames": s.frames, "seat": None, "token": None}
                tok = secrets.token_hex(8)
                s.seats[tok] = 1
                return {"info": s.info(), "state": s.state(), "frames": s.frames, "seat": 1, "token": tok}
            if path == "/api/branch":
                # play on from an earlier turn of this bout (or of a loaded replay) in a new bout
                turn = int(req["turn"])
                n = Session(req.get("mode", "hotseat"), ai=req.get("ai", "cpu"), fighters=s.fighter_specs, look=s.look)
                n.mod = s.mod
                n.match = Match(s.mod)
                n.frames = [n._frame0()]
                for controls in s.match.history[:turn]:
                    n.undo.append((n.match.snapshot(), len(n.frames)))
                    n.frames.extend(n.match.play_turn(controls))
                SESSIONS[n.id] = n
                return {"info": n.info(), "state": n.state(), "frames": n.frames}
            if path == "/api/state":
                limit = s.mod["rules"].get("turn_time", 0)
                if (s.mode == "online" and limit and not s.match.over and s.pending.count(None) == 1
                        and time.time() - s.pending_since > limit):
                    late = s.pending.index(None)          # the late corner keeps its controls
                    s.commit(late, s.match.states[late])
                since = int(req.get("since", 0))
                return {"state": s.state(), "frames": s.frames[since:]}
            p = int(req.get("player", 0))
            if s.mode == "online" and s.seats.get(req.get("token")) != p:
                raise PermissionError("that corner is not yours")
            if path == "/api/ghost":
                return {"ghost": s.match.ghost(p, req["states"])}
            if path == "/api/commit":
                if s.match.over:
                    raise ValueError("the bout is over")
                frames = s.commit(p, req.get("states"))
                return {"state": s.state(), "frames": frames}
            if path == "/api/undo":
                if s.mode == "online":
                    raise ValueError("no take-backs online")
                s.take_back()
                return {"state": s.state(), "frames": s.frames}
            if path == "/api/replay":
                return {"mod": s.mod, "history": s.match.history, "result": s.match.result(), "look": s.look}
        raise KeyError(path)


def serve(port=8811, host="127.0.0.1"):
    httpd = ThreadingHTTPServer((host, port), Handler)
    print("Cockpit is running at http://%s:%d" % ("localhost" if host in ("127.0.0.1", "0.0.0.0") else host, port),
          flush=True)
    httpd.serve_forever()
