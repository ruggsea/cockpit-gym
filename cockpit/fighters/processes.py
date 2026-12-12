"""Model fighters think in worker processes. This is the one way a model is asked for a move in a fight.

Why processes: a model call cannot be interrupted from inside its own process, and a fighter that hangs must
not stop the other fights. A worker that gives no reply within the limit is killed and started again (it loads its
fighters again), and the move counts as a fault. Several moves at once also run faster in separate processes
than in threads of one: threads of one process slow each other down beyond two.

Each worker loads every fighter once, with its own COCKPIT_THREADS torch threads. A move's clock is measured
inside the worker, around the model call only.

    workers = ModelProcesses(2)
    fighter = workers.wrap(HFTextFighter(...))      # same slug, revision, params; its moves now come from a worker
    ...
    workers.close()
"""
import importlib
import multiprocessing
import queue
import time


def _serve(conn):
    loaded = {}
    while True:
        what, key, arg = conn.recv()
        if what == "close":
            return
        if what == "load":
            try:
                module, _, name = arg[0].partition(":")
                loaded[key] = getattr(importlib.import_module(module), name)(*arg[1])
                conn.send(None)
            except Exception as e:           # noqa: BLE001  carried to the caller and raised there
                conn.send(e)
            continue
        t0 = time.perf_counter()
        try:
            reply, fault = loaded[key].move(arg), None
        except Exception as e:               # noqa: BLE001  a fault of this move; the worker lives on
            reply, fault = None, "raised %s: %s" % (type(e).__name__, str(e)[:200])
        conn.send((reply, time.perf_counter() - t0, fault))


class Worker:
    def __init__(self):
        self.fighters, self.proc, self.conn = [], None, None      # (key, factory, args) of everything loaded here

    def start(self):
        spawn = multiprocessing.get_context("spawn")        # a forked copy of a process that used torch can hang
        self.conn, child = spawn.Pipe()
        self.proc = spawn.Process(target=_serve, args=(child,), daemon=True)
        self.proc.start()
        child.close()
        for key, factory, args in self.fighters:
            self._load(key, factory, args)

    def _load(self, key, factory, args):
        self.conn.send(("load", key, (factory, args)))
        error = self.conn.recv()
        if error is not None:
            raise error

    def load(self, key, factory, args):
        if self.proc is None:                         # the process starts with its first fighter
            self.start()
        self._load(key, factory, args)                # a fighter that cannot load fails here, loudly
        self.fighters.append((key, factory, args))

    def move(self, key, obs, limit):
        """(reply, seconds, fault). No reply within `limit` seconds: the process is killed and started again."""
        self.conn.send(("move", key, obs))
        if self.conn.poll(limit):
            return self.conn.recv()
        self.proc.kill()
        self.proc.join()
        self.conn.close()
        self.start()
        return None, float(limit), "no reply within %g s" % limit

    def close(self):
        if self.proc is None:
            return
        if self.proc.is_alive():
            self.conn.send(("close", None, None))
            self.proc.join()
        self.conn.close()
        self.proc = None


class ProcessFighter:
    """Stands in for a fighter whose moves are computed in the worker processes."""
    timed = True

    def __init__(self, workers, key, slug, revision, params=None, dtype=None):
        self.workers, self.key, self.slug, self.revision, self.params, self.dtype = workers, key, slug, revision, params, dtype
        self.seconds = []

    def timed_move(self, obs, limit):
        reply, seconds, fault = self.workers.move(self.key, obs, limit)
        self.seconds.append(seconds)
        return reply, seconds, fault


class ModelProcesses:
    """`n` worker processes. A move goes to a worker that is free; a caller waits for one otherwise, and that
    wait is not on the fighter's clock."""

    def __init__(self, n=1):
        if n < 1:
            raise ValueError("at least one worker process is needed")
        self.workers, self._free = [Worker() for _ in range(n)], queue.Queue()
        for w in self.workers:
            self._free.put(w)

    def move(self, key, obs, limit):
        worker = self._free.get()
        try:
            return worker.move(key, obs, limit)
        finally:
            self._free.put(worker)

    def add(self, factory, args, slug, revision, params=None, dtype=None):
        """Load a fighter in every worker (`factory` is "module:Class", called with `args`) and return its stand-in."""
        key = "%s@%s" % (slug, revision)
        for w in self.workers:
            w.load(key, factory, args)
        return ProcessFighter(self, key, slug, revision, params, dtype)

    def wrap(self, fighter):
        """A model fighter loaded in this process -> its stand-in (the local copy of the weights is dropped).
        Anything else (house fighters, fighters made in tests) is returned as it is."""
        from .hf_text import HFTextFighter
        if not isinstance(fighter, HFTextFighter):
            return fighter
        revision = None if fighter.revision == "local" else fighter.revision
        out = self.add("cockpit.fighters.hf_text:HFTextFighter", (fighter.repo, revision, fighter.slug), fighter.slug,
                       fighter.revision, fighter.params, getattr(fighter, "dtype", None))
        fighter.model = None
        return out

    def close(self):
        for w in self.workers:
            w.close()
