"""Demo: drive the MuJoCo sim with the unmodified dexcontrol client.

Run the server first (in another terminal):

    python -m dexmujoco

Then set the env it prints and run this script:

    export ROBOT_CONFIG=vega_1p_gripper
    export ROBOT_NAME=dm/vg0000000000-1p
    python examples/move_arms_demo.py

This is ordinary dexcontrol code — nothing here knows it is talking to MuJoCo.
"""

import time

import numpy as np
from dexcontrol.robot import Robot
from loguru import logger

from dexmujoco.example_utils import wait_for_target


def main() -> None:
    with Robot() as robot:
        # Read current state (comes straight from MuJoCo qpos).
        logger.info(f"left_arm joints: {robot.left_arm.joint_name}")
        logger.info(f"left_arm pos:    {np.round(robot.left_arm.get_joint_pos(), 3)}")

        # 1) Streaming position control: wave the left arm with a sine on j2/j4.
        center = np.zeros(7)
        center[3] = -0.8
        wait_for_target(robot.left_arm.move_to_joint_pos(center), timeout=10.0)
        logger.info("Waving the left arm for 5 s (streaming control) ...")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            phase = np.sin(2 * np.pi * 0.2 * (time.monotonic() - t0))
            target = center.copy()
            target[1] += 0.3 * phase
            target[3] += 0.4 * phase
            robot.left_arm.set_joint_pos(target)
            time.sleep(0.01)           # 100 Hz

        # 2) Motion-plugin target with completion tracking (right arm).
        logger.info("Sending a tracked target to the right arm via the motion plugin ...")
        goal = np.array([0.0, -0.5, 0.0, -1.0, 0.0, 0.5, 0.0])
        handle = robot.right_arm.move_to_joint_pos(goal, velocity_scale=0.4)
        state = wait_for_target(handle, timeout=10.0)
        logger.info(f"right arm motion finished: {state}")
        logger.info(f"right_arm pos:   {np.round(robot.right_arm.get_joint_pos(), 3)}")

        # 3) Crouch the torso, then stand back up, and turn the head.
        #    The torso is a 3-joint linkage (j1 and j2 counter-rotate to keep
        #    the upper body level), so use the robot's coordinated predefined
        #    poses via go_to_pose() rather than raw joint values.
        wait_for_target(robot.head.move_to_joint_pos([0.4, 0.3, 0.0]), timeout=6.0)
        if not robot.has_component("torso"):
            return
        logger.info("Crouching the torso (predefined pose) ...")
        robot.torso.go_to_pose("crouch20_medium", timeout=10.0)
        logger.info(f"torso crouched:  {np.round(robot.torso.get_joint_pos(), 3)}")
        time.sleep(0.5)
        logger.info("Standing back up (home) ...")
        robot.torso.go_to_pose("home", timeout=10.0)
        logger.info(f"torso home:      {np.round(robot.torso.get_joint_pos(), 3)}")

        logger.info("Done. The robot holds its last commanded pose in the viewer.")
        time.sleep(2.0)


if __name__ == "__main__":
    main()
