"""MuJoCo-backed fake robot server for dexcontrol.

This package lets you drive a Dexmate robot inside MuJoCo using the *unmodified*
``dexcontrol`` client. It works by standing up a "fake robot server" that speaks
the exact same dexcomm/Zenoh protocol as the real robot-server firmware:

    dexcontrol.Robot()  <--Zenoh/dexcomm (loopback)-->  MujocoRobotServer  <-->  MuJoCo

The server subscribes to the same ``control/*`` / ``motion/target/*`` topics the
client publishes, applies them to MuJoCo actuators, and publishes ``state/*``
feedback plus the startup queryables (hand type, version, status, modes,
heartbeat, e-stop, battery) so that ``Robot()`` constructs and runs normally.

See ``dexmujoco/README.md`` for usage.
"""

from dexmujoco.sim_model import SimModel, load_sim_model, resolve_mjcf_path, resolve_scene_path
from dexmujoco.zenoh_config import write_peer_config

__all__ = [
    "SimModel",
    "load_sim_model",
    "resolve_mjcf_path",
    "resolve_scene_path",
    "write_peer_config",
]
