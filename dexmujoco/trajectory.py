"""Sampling of timed waypoints received on the motion trajectory topic."""

import numpy as np

from dexmujoco.vega_control import vector


class JointTrajectory:
    def __init__(self, points, start):
        size = len(start)
        if not points:
            raise ValueError("Trajectory is empty")
        self.times = np.asarray([point.get("time_from_start") for point in points], dtype=float)
        positions = [vector(point.get("pos"), size) for point in points]
        velocities = [vector(point.get("vel"), size) for point in points]
        accelerations = [vector(point.get("accel"), size) for point in points]
        for key, vectors in (("vel", velocities), ("accel", accelerations)):
            if any(len(point.get(key) or []) and value is None for point, value in zip(points, vectors)):
                raise ValueError(f"Invalid trajectory waypoint {key}")
        if (not np.isfinite(self.times).all() or self.times[0] < 0.0
                or np.any(np.diff(self.times) <= 0.0) or any(q is None for q in positions)):
            raise ValueError("Trajectory requires finite joint positions and strictly increasing times")
        if self.times[0] > 0:
            self.times = np.r_[0., self.times]
            positions.insert(0, np.asarray(start))
            velocities.insert(0, np.zeros(size))
            accelerations.insert(0, np.zeros(size))
        self.positions = np.asarray(positions)
        self.velocities = velocities
        self.accelerations = accelerations

    def sample(self, elapsed):
        """Return position, velocity and whether the final waypoint is due."""
        if elapsed >= self.times[-1]:
            return self.positions[-1], np.zeros(self.positions.shape[1]), True
        i = max(0, np.searchsorted(self.times, elapsed, side="right") - 1)
        duration = self.times[i + 1] - self.times[i]
        t = (elapsed - self.times[i]) / duration
        q, target = self.positions[i:i + 2]
        delta = target - q
        start, end = self.velocities[i:i + 2]
        if start is None or end is None:
            return q + t * delta, delta / duration, False
        a, b = start * duration, end * duration
        a0, a1 = self.accelerations[i:i + 2]
        if a0 is None or a1 is None:
            c = 3 * delta - 2 * a - b
            d = a + b - 2 * delta
            return q + t * (a + t * (c + t * d)), (a + t * (2 * c + 3 * t * d)) / duration, False
        c = a0 * duration**2 / 2
        d1 = delta - a - c
        v1 = b - a - 2 * c
        acc1 = a1 * duration**2 - 2 * c
        d, e, f = 10*d1 - 4*v1 + acc1/2, -15*d1 + 7*v1 - acc1, 6*d1 - 3*v1 + acc1/2
        return (q + t*(a + t*(c + t*(d + t*(e + t*f)))),
                (a + t*(2*c + t*(3*d + t*(4*e + 5*t*f)))) / duration, False)
