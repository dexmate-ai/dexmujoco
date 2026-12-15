"""Vega command field handling and measured arm position response."""

import numpy as np


def vector(value, size, *, default=None):
    """Read a finite joint vector, with a default for omitted wire fields."""
    try:
        array = np.asarray([] if value is None else value, dtype=float)
    except (ValueError, TypeError):
        return None
    if array.shape == (0,) and default is not None:
        return np.full(size, default)
    if array.shape == (size,) and np.isfinite(array).all():
        return array
    return None


class ArmPositionResponse:
    """Prepare arm commands for the native filtered position actuators."""

    def __init__(self, model, data, bindings, feedforward):
        self.actuators = np.array([b.act_id for b in bindings])
        self.qpos = np.array([b.qpos_adr for b in bindings])
        self.activation = model.actuator_actadr[self.actuators]
        self.velocity_actuators = np.array([model.actuator(f"{b.name}_velocity_ff").id for b in bindings])
        self.velocity_activation = model.actuator_actadr[self.velocity_actuators]
        self.feedforward = feedforward
        data.act[self.velocity_activation] = 0.
        data.act[self.activation] = data.qpos[self.qpos]

    def reset(self, data, index):
        data.act[self.activation[index]] = data.qpos[self.qpos[index]]
        data.act[self.velocity_activation[index]] = 0.

    def step(self, model, data, velocity, modes):
        active = np.asarray(modes) == 4
        position_actuators = self.actuators[active]
        bypass_actuators = self.actuators[~active]
        data.ctrl[self.velocity_actuators] = np.where(active, velocity[self.actuators], 0.)
        data.act[self.velocity_activation[~active]] = 0.
        # The two filters sum at the joint. Bound the combined reference
        # when a DexControl velocity command would drive it beyond a stop.
        reference = (data.act[self.activation[active]] +
                     self.feedforward[active] * data.act[self.velocity_activation[active]])
        gain = model.actuator_gainprm[position_actuators, 0]
        lower, upper = model.actuator_ctrlrange[position_actuators].T
        model.actuator_biasprm[position_actuators, 0] = gain * (np.clip(reference, lower, upper) - reference)
        # In velocity mode the same actuator tracks velocity without position filtering.
        model.actuator_biasprm[bypass_actuators, 0] = 0.0
        data.act[self.activation[~active]] = data.ctrl[bypass_actuators]
