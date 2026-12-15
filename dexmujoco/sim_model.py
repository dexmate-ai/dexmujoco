"""MJCF loading, drive-actuator injection, and joint<->MuJoCo address binding.

The MJCF joint names match dexcontrol's config joint names, so binding is a
direct name lookup. For older MJCFs that lack swerve drive-wheel actuators
(``*_wheel_j2``), the loader injects velocity actuators. The bundled mobile
models include tuned drive actuators in their MJCFs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np
from dexbot_utils import RobotInfo
from dexbot_utils.configs import get_robot_config

# Wheels carry the assets inside the package. Editable installs use the source tree.
_PACKAGE_DIR = Path(__file__).resolve().parent
_ROBOTS_DIR = _PACKAGE_DIR / "robots"
if not _ROBOTS_DIR.is_dir():
    _ROBOTS_DIR = _PACKAGE_DIR.parent / "robots"


def model_variant(variant: str) -> str:
    """Map the former fixed-stand aliases to their current Vega 1U variant."""
    if variant in ("vega_1u_fixed", "vega_1u_gripper_fixed"):
        return variant.removesuffix("_fixed")
    return variant


def config_variant(variant: str) -> str:
    """Return the DexControl profile for a variant.

    The ``_ft`` model only changes the wrist hardware, so it uses the profile of
    the same robot without it.
    """
    return model_variant(variant).removesuffix("_ft")


def resolve_mjcf_path(variant: str) -> Path:
    """Return the robot-only MJCF for a bundled Vega variant."""
    variant = model_variant(variant)
    # vega_1p_ft is Vega 1P with bare wrists and the wrist force/torque sensor.
    match = re.fullmatch(r"(vega_1[pu])(?:_gripper)?|(vega_1p)_ft", variant)
    if not match:
        raise FileNotFoundError(f"Invalid model variant {variant!r}")
    path = _ROBOTS_DIR / f"dexmate_{match[1] or match[2]}" / f"{variant}.xml"
    if not path.exists():
        available = sorted(p.name for p in _ROBOTS_DIR.glob("*/") if p.is_dir())
        raise FileNotFoundError(
            f"No MJCF for variant '{variant}' at {path}.\n"
            f"  Available models under {_ROBOTS_DIR}: {available}"
        )
    return path


def resolve_scene_path(variant: str) -> Path:
    """Return the runnable scene for a robot, its end effector, and its mount."""
    robot = resolve_mjcf_path(variant)
    if robot.stem.endswith("_gripper"):
        return robot.with_name("scene.xml")
    if robot.stem.endswith("_ft"):
        return robot.with_name("scene_ft.xml")
    return robot.with_name("scene_bare.xml")


@dataclass
class JointBinding:
    """Address binding for a single robot joint inside MuJoCo."""

    name: str
    qpos_adr: int  # index into data.qpos
    dof_adr: int  # index into data.qvel / actuator_force
    act_id: int  # actuator id, or -1 if the joint has no actuator
    act_is_velocity: bool = False  # True for injected drive (velocity) actuators


@dataclass
class SimModel:
    """A compiled MuJoCo model plus dexcontrol component<->address bindings."""

    variant: str
    mjcf_path: Path
    model: mujoco.MjModel
    data: mujoco.MjData
    robot_info: RobotInfo
    # component name -> ordered joint bindings (same order as the config joints)
    bindings: dict[str, list[JointBinding]] = field(default_factory=dict)
    # Rolling radius (m) for wheel feedback and legacy angular-speed inputs.
    wheel_radius: float = 0.0

    def actuated_ids(self) -> list[int]:
        """Return all actuator ids referenced by any bound component."""
        ids: list[int] = []
        for binds in self.bindings.values():
            ids.extend(b.act_id for b in binds if b.act_id >= 0)
        return ids


def _load_mjcf(path: Path, drive_joints: list[str]) -> mujoco.MjModel:
    if not drive_joints:
        return mujoco.MjModel.from_xml_path(str(path))

    # MjSpec resolves all include files and actuator blocks before we inspect
    # transmissions. Legacy models can be completed without writing to the install.
    spec = mujoco.MjSpec.from_file(str(path))
    actuated = {
        a.target for a in spec.actuators
        if a.trntype in (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT)
    }
    for name in drive_joints:
        if name not in actuated:
            gear = -1 if name == "R_wheel_j2" else 1
            actuator = spec.add_actuator(
                name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                gear=[gear, 0, 0, 0, 0, 0], ctrlrange=[-30, 30], ctrllimited=True,
            )
            actuator.set_to_velocity(8)
    return spec.compile()


def load_sim_model(variant: str) -> SimModel:
    """Load the MJCF for ``variant`` and build component address bindings.

    Args:
        variant: Simulator variant name (e.g. ``"vega_1p_gripper"``).

    Returns:
        A :class:`SimModel` ready to step and serve.
    """
    mjcf_path = resolve_scene_path(variant)
    # Use the SDK profile for component wiring, without its automatic URDF load.
    profile = get_robot_config(config_variant(variant))
    robot_info = RobotInfo(configs=replace(profile, urdf_path=""))

    drive_joints: list[str] = []
    if robot_info.has_component("chassis"):
        drive_joints = list(
            robot_info.get_component_parameter("chassis", "drive_joints")
        )

    model = _load_mjcf(mjcf_path, drive_joints)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    sim = SimModel(
        variant=variant,
        mjcf_path=mjcf_path,
        model=model,
        data=data,
        robot_info=robot_info,
    )
    sim.bindings = _build_bindings(sim, velocity_joints=set(drive_joints))
    sim.wheel_radius = _drive_wheel_radius(sim, set(drive_joints))
    return sim


def _drive_wheel_radius(sim: SimModel, drive_joints: set[str]) -> float:
    """Rolling radius of the drive wheels (m), from the axle height at rest.

    With the robot resting on the floor (z=0), a drive wheel's axle sits one
    rolling-radius above the ground.
    """
    if not drive_joints:
        return 0.0
    model, data = sim.model, sim.data
    heights = []
    for jname in drive_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            heights.append(float(data.xpos[model.jnt_bodyid[jid]][2]))
    return float(np.mean(heights)) if heights else 0.0


def _joint_names_for_component(robot_info: RobotInfo, comp: str) -> list[str]:
    """Joint names for a component, handling the chassis (steer + drive) split."""
    if comp == "chassis":
        steer = list(robot_info.get_component_parameter("chassis", "steer_joints"))
        drive = list(robot_info.get_component_parameter("chassis", "drive_joints"))
        return steer + drive
    return list(robot_info.get_component_joints(comp))


def _build_bindings(
    sim: SimModel, velocity_joints: set[str]
) -> dict[str, list[JointBinding]]:
    """Map each enabled, jointed component to MuJoCo qpos/dof/actuator addresses.

    Args:
        sim: The partially-built SimModel (model/data/robot_info populated).
        velocity_joints: Joint names whose actuator is velocity-controlled
            (the injected drive wheels). All other actuators are position.
    """
    model = sim.model
    robot_info = sim.robot_info
    bindings: dict[str, list[JointBinding]] = {}
    # Transmission IDs from sites, tendons, and bodies have their own ID spaces.
    joint_actuators: dict[int, list[int]] = {}
    for actuator, transmission in enumerate(model.actuator_trntype):
        if transmission in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
            joint_actuators.setdefault(int(model.actuator_trnid[actuator, 0]), []).append(actuator)

    for comp in robot_info.get_component_list():
        try:
            joint_names = _joint_names_for_component(robot_info, comp)
        except Exception:
            continue  # battery / estop / heartbeat have no joints
        if not joint_names:
            continue

        binds: list[JointBinding] = []
        for jname in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(
                    f"Component '{comp}' joint '{jname}' not found in MJCF "
                    f"{sim.mjcf_path.name}."
                )
            # Prefer an actuator named after the joint; otherwise find the
            # actuator that drives this joint. The bundled MJCFs name their
            # drive actuators `*_drive`.
            candidates = joint_actuators.get(jid, [])
            act_id = next((a for a in candidates if model.actuator(a).name == jname),
                          candidates[0] if candidates else -1)
            is_vel = jname in velocity_joints
            binds.append(
                JointBinding(
                    name=jname,
                    qpos_adr=int(model.jnt_qposadr[jid]),
                    dof_adr=int(model.jnt_dofadr[jid]),
                    act_id=int(act_id),
                    act_is_velocity=bool(is_vel),
                )
            )
        bindings[comp] = binds

    return bindings


def initial_ctrl(sim: SimModel) -> np.ndarray:
    """Build an initial ctrl vector that holds the model's rest pose.

    Position actuators are seeded with the joint's rest angle so the robot does
    not snap to zero on the first step; velocity actuators start at 0.
    """
    model = sim.model
    ctrl = np.zeros(model.nu, dtype=np.float64)
    for binds in sim.bindings.values():
        for b in binds:
            if b.act_id >= 0 and not b.act_is_velocity:
                ctrl[b.act_id] = sim.data.qpos[b.qpos_adr]
    return ctrl
