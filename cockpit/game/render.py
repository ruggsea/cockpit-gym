"""Offscreen pictures of a fight, for the films (film.py)."""

import mujoco
import numpy as np
from PIL import Image


class Camera:
    def __init__(self, match, width=800, height=600):
        self.match = match
        self.w, self.h = width, height
        self._r = None
        self._model = None

    def _renderer(self):
        if self._r is None or self._model is not self.match.m:
            if self._r is not None:
                self._r.close()
            self._r = mujoco.Renderer(self.match.m, self.h, self.w)
            self._model = self.match.m
        return self._r

    def picture(self, view="ringside"):
        """view: 'ringside' (both fighters see the same camera) or 0 / 1 (behind that fighter)."""
        m = self.match
        r = self._renderer()
        cam = mujoco.MjvCamera()
        a, b = m.part_pos(0, "groin"), m.part_pos(1, "groin")
        mid = (a + b) / 2
        cam.lookat[:] = [mid[0], mid[1], 0.9]
        if view == "ringside":
            cam.distance, cam.azimuth, cam.elevation = 4.6, 90, -14
        else:
            f = m.facing(view)
            cam.lookat[:] = m.part_pos(view, "groin") + f * 1.0 + np.array([0, 0, 0.2])
            cam.distance, cam.elevation = 3.2, -18
            cam.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        opt = mujoco.MjvOption()
        r.update_scene(m.d, cam, opt)
        return Image.fromarray(r.render())

    def close(self):
        if self._r is not None:
            self._r.close()
            self._r = None
