"""Apply the Vega head command speed field to native position actuators."""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np


class HeadPositionResponse:
    def __init__(self, model, data, bindings):
        self._model = model
        self.actuators = np.array([b.act_id for b in bindings])
        self._qpos = np.array([b.qpos_adr for b in bindings])
        self._activation = model.actuator_actadr[self.actuators]
        self._delay = model.actuator_delay[self.actuators]
        self._lower, self._upper = model.actuator_ctrlrange[self.actuators].T
        model.actuator_actlimited[self.actuators] = True
        self._position = data.qpos[self._qpos].copy()
        self._speed = np.zeros(len(bindings))
        self._speed_queues: list[deque[tuple[float, float]]] = [deque() for _ in bindings]
        self._time = data.time
        self.active = False

    def _reset(self, data):
        model = self._model
        self._time = data.time
        self._position[:] = data.qpos[self._qpos]
        data.act[self._activation] = self._position
        self._speed.fill(0.)
        for actuator, position, queue in zip(
            self.actuators, self._position, self._speed_queues, strict=True,
        ):
            count = model.actuator_history[actuator, 0]
            times = data.time - model.opt.timestep * np.arange(count, 0, -1)
            mujoco.mj_initCtrlHistory(model, data, actuator, times, np.full(count, position))
            queue.clear()

    def submit(self, data, position, velocity, joint_limits):
        """Submit a target and synchronize its command-specific slew limit."""
        try:
            position = np.asarray(position, dtype=float)
            velocity = np.asarray(velocity if velocity is not None else [], dtype=float)
        except (TypeError, ValueError):
            return False
        if position.shape != self._position.shape or not np.isfinite(position).all():
            return False
        if velocity.size == 0:
            velocity = joint_limits
        if (velocity.shape != position.shape or not np.isfinite(velocity).all()
                or np.any(velocity < 0.)):
            return False

        if not self.active or data.time < self._time:
            self._reset(data)
        self.active = True
        self._position[:] = np.clip(position, self._lower, self._upper)
        speeds = np.minimum(velocity, joint_limits)
        for i, queue in enumerate(self._speed_queues):
            # Streaming positions at a constant speed cap needs only one delayed change.
            last_speed = queue[-1][1] if queue else self._speed[i]
            if speeds[i] == last_speed:
                continue
            due = data.time + self._delay[i]
            if queue and due == queue[-1][0]:
                queue[-1] = (due, speeds[i])
            else:
                queue.append((due, speeds[i]))
        return True

    def step(self, data):
        model = self._model
        if not self.active:
            # Managed motions already supply a slew-limited setpoint.
            position = np.clip(data.ctrl[self.actuators], self._lower, self._upper)
            data.act[self._activation] = position
            model.actuator_actrange[self.actuators] = position[:, None]
            model.actuator_biasprm[self.actuators, 0] = 0.
            return

        if data.time < self._time:
            self._reset(data)
        self._time = data.time
        for i, queue in enumerate(self._speed_queues):
            while queue and queue[0][0] <= data.time + 1e-9:
                _, self._speed[i] = queue.popleft()

        # MuJoCo delays and filters the target, then bounds the activation step.
        data.ctrl[self.actuators] = self._position
        reference = data.act[self._activation]
        limit = self._speed * model.opt.timestep
        low = np.maximum(reference - limit, np.minimum(reference, self._lower))
        high = np.minimum(reference + limit, np.maximum(reference, self._upper))
        model.actuator_actrange[self.actuators] = np.column_stack((low, high))
        # actearly uses the next activation for torque. Correct a reference
        # outside the joint range while it slews back from a handoff.
        gain = model.actuator_gainprm[self.actuators, 0]
        model.actuator_biasprm[self.actuators, 0] = np.clip(
            0.,
            gain * (self._lower - low),
            gain * (self._upper - high),
        )

    def hand_off(self, data, ctrl):
        """Seed a managed move from the shaped position."""
        if self.active:
            ctrl[self.actuators] = data.act[self._activation]
            self.active = False
