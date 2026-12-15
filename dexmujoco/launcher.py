"""Entry point: configure the loopback session, load MuJoCo, run the server.

Usage:
    python -m dexmujoco

Then, in another terminal (same machine), point an *unmodified* dexcontrol
client at the same session and run your code:

    export ROBOT_CONFIG=vega_1p_gripper
    export ROBOT_NAME=dm/vg0000000000-1p
    python examples/move_arms_demo.py
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
from pathlib import Path

from loguru import logger

DEFAULT_VARIANT = "vega_1p_gripper"
DEFAULT_CONFIG_PATH = Path.home() / ".dexmate" / "sim" / "sim_zenoh.json5"


def default_robot_name(profile: str) -> str:
    """Return the simulator's robot name, ``dm/vg0000000000-<version>``.

    ``ROBOT_NAME`` follows the robot serial-number format
    ``dm/vg<10-character serial>-<version>``; the simulator uses an all-zero
    serial and the version of the simulated model (``1p``, ``1u``). The exact
    model, end effector included, comes from ``ROBOT_CONFIG``.
    """
    match = re.match(r"vega_(1[pu])", profile)
    if not match:
        raise ValueError(f"No simulator identity for profile {profile!r}")
    return f"dm/vg0000000000-{match[1]}"


def _client_env_hint(profile: str, robot_name: str) -> str:
    exports = [
        f"  export ROBOT_CONFIG={shlex.quote(profile)}",
        f"  export ROBOT_NAME={shlex.quote(robot_name)}",
    ]
    return "\n".join(
        [
            "",
            "=" * 70,
            " Connect an (unmodified) dexcontrol client from another terminal:",
            "=" * 70,
            *exports,
            "  python examples/move_arms_demo.py",
            "=" * 70,
            "",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MuJoCo fake-robot server for dexcontrol.")
    parser.add_argument("--variant", default=DEFAULT_VARIANT, help="DexMuJoCo robot variant")
    parser.add_argument(
        "--robot-name",
        help="Robot serial-number name and Zenoh namespace, ROBOT_NAME (default: dm/vg0000000000-1p or dm/vg0000000000-1u)",
    )
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH), help="Shared Zenoh config (created if missing)")
    parser.add_argument("--headless", action="store_true", help="Run without the interactive viewer")
    parser.add_argument("--no-realtime", action="store_true", help="Step as fast as possible (no wall-clock pacing)")
    args = parser.parse_args(argv)

    from dexmujoco.server import MujocoRobotServer
    from dexmujoco.sim_model import config_variant, load_sim_model
    from dexmujoco.zenoh_config import write_peer_config

    # Map the simulator model name to the SDK profile used for component wiring.
    client_config = config_variant(args.variant)

    # The namespace must be set before the dexcomm Node reads it.
    robot_name = args.robot_name or default_robot_name(client_config)
    os.environ["ROBOT_NAME"] = robot_name

    config_path = write_peer_config(args.config_path)
    os.environ["ZENOH_CONFIG"] = str(config_path)

    logger.info(f"Loading MuJoCo model for variant '{args.variant}' ...")
    sim = load_sim_model(args.variant)

    server = MujocoRobotServer(sim, config_path=str(config_path))
    print(_client_env_hint(client_config, robot_name))

    try:
        server.run(viewer=not args.headless, realtime=not args.no_realtime)
    except KeyboardInterrupt:
        logger.info("Interrupted — shutting down.")


if __name__ == "__main__":
    main()
