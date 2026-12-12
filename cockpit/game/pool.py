"""A pool of rings that play fights side by side, each ring in a worker process of its own.

    pool = make_pool(rings=16)
    results = pool.map(play, jobs)                      # play(ring, job) for every job, results in job order
    states = pool.reset(["close", "far"])               # or turn by turn: fight i is played on ring i
    states, done = pool.step([(red0, blue0), (red1, blue1)])
    pool.close()

Every fight starts with `ring.reset`, and the game is exact, so a result depends only on its job: not on the
number of rings, not on which ring played it, not on what that ring played before (`cockpit game exact`).
One thread per ring; the threads only wait for their worker process, which does the work.
"""
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

from .ring import ProcessRing, Ring


class RingPool:
    def __init__(self, rings):
        """`rings`: ring objects; a worker process starts at its ring's first reset."""
        if not rings:
            raise ValueError("a pool needs at least one ring")
        self.rings = list(rings)
        self.threads, self.live = None, 0

    def __len__(self):
        return len(self.rings)

    def map(self, fn, jobs):
        """[fn(ring, job) for job in jobs], spread over the rings. The first error stops the pool and is raised."""
        jobs = list(jobs)
        results, todo, errors = [None] * len(jobs), queue.Queue(), []
        for item in enumerate(jobs):
            todo.put(item)

        def work(ring):
            while not errors:
                try:
                    i, job = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    results[i] = fn(ring, job)
                except BaseException as e:       # noqa: BLE001  carried to the caller's thread and raised there
                    errors.append(e)

        threads = [threading.Thread(target=work, args=(r,), daemon=True) for r in self.rings[:len(jobs)]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results

    # ---- turn by turn, for a trainer that computes the moves of all fights in one batch -----------------
    def reset(self, openings):
        """Start one fight per opening, fight i on ring i. Returns the first states."""
        if not 0 < len(openings) <= len(self):
            raise ValueError("%d fights asked for, this pool has %d rings" % (len(openings), len(self)))
        self.threads = self.threads or ThreadPoolExecutor(len(self))       # the threads only wait for their ring
        self.live = len(openings)
        return list(self.threads.map(lambda i, o: self.rings[i].reset(o), range(self.live), openings))

    def step(self, moves):
        """One turn in every fight. `moves[i]` is (red, blue), or None once fight i is over."""
        if len(moves) != self.live:
            raise ValueError("%d moves for %d fights" % (len(moves), self.live))

        def one(i, pair):
            ring = self.rings[i]
            if pair is None:
                if not ring.done:
                    raise ValueError("fight %d is not over: it needs a move" % i)
                return ring.state, True
            return ring.step(pair[0], pair[1])

        out = list(self.threads.map(one, range(self.live), moves))
        return [s for s, _ in out], [d for _, d in out]

    def close(self):
        """Close every ring. Every step is tried even if an earlier one failed; the first error is raised at
        the end, with the later ones as notes."""
        errors = []
        steps = ([self.threads.shutdown] if self.threads else []) + [r.close for r in self.rings]
        for step in steps:
            try:
                step()
            except Exception as e:               # noqa: BLE001  finish the other steps first, then raise
                errors.append(e)
        if errors:
            for later in errors[1:]:
                errors[0].add_note("also while closing the pool: %r" % (later,))
            raise errors[0]


def as_pool(ring):
    """A pool from one ring, or the pool itself: lets a function take either."""
    return ring if isinstance(ring, RingPool) else RingPool([ring])


def make_pool(rings=1):
    """One ring plays in this process; several are worker processes, one each."""
    if rings < 1:
        raise ValueError("a pool needs at least one ring")
    return RingPool([Ring()] if rings == 1 else [ProcessRing() for _ in range(rings)])
