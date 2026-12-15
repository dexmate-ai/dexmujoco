"""MuJoCo-backed fake robot server speaking the dexcomm/Zenoh protocol.

This stands up the exact server-side contract that ``dexcontrol.Robot()``
expects from the real robot firmware, backed by a MuJoCo simulation:

* **state/**          published from MuJoCo qpos/qvel  (JointState)
* **control/**        subscribed, written to position/velocity actuators (JointCmd)
* **motion/target/**  subscribed, simple "drive actuator to target" plugin (JointMotion)
* **motion/status/**  published completion events (raw JSON)
* **services**        hand_type, versions, status, per-component mode, estop,
                      clear_error, reboot, ntp
* **heartbeat / bms / estop** published continuously so the client's safety
                      monitors stay happy

Threading model: dexcomm delivers control/motion messages on its own receiver
threads; those callbacks only stash targets into a lock-guarded buffer. The
physics loop (``run()``, main thread so it can own the viewer) copies that
buffer into ``data.ctrl``, steps MuJoCo, and publishes feedback.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import mujoco
import numpy as np
from dexcomm import Node, ZenohConfig
from dexcomm.codecs import (
    BasicDataCodec,
    BMSStateCodec,
    DictDataCodec,
    EStopStateCodec,
    JointCmdCodec,
    JointModeCodec,
    JointMotionCodec,
    JointStateCodec,
    JointTrajectoryCodec,
    RobotComponentStatesCodec,
)
from loguru import logger

from dexmujoco.head_position import HeadPositionResponse
from dexmujoco.sim_model import SimModel, initial_ctrl
from dexmujoco.trajectory import JointTrajectory
from dexmujoco.vega_control import ArmPositionResponse, vector

# Managed (motion-plugin) joint groups and plain control groups. Topics are
# read from the dexbot-utils config so they always match the client.
_MANAGED = ("left_arm", "right_arm", "torso", "head")
_ARMS = ("left_arm", "right_arm")
_GRIPPERS = ("left_hand", "right_hand")

# A tracked move finishes once both position and velocity have settled.
_POS_TOL = 0.025  # rad — fast-path "close enough" to target
_VEL_TOL = 0.05  # rad/s — joints have effectively stopped moving
_SETTLE_TIMEOUT = 12.0  # s after the reference reaches the final waypoint
_STEER_SPEED = 3.0  # rad/s when omitted on the wire
_DRIVE_SPEED = 1.5  # m/s, Vega robot server validation default
_DEXS_GRIPPER_SPEED = 0.9  # rad/s, simulated jaw speed cap for position commands

# Default velocity scale when a motion target carries no explicit `scale`
# (mirrors the real plugin's ~0.5 default). Multiplied by each joint's velocity
# ceiling to get the slew rate for move_to_joint_pos / go_to_pose.
_DEFAULT_SCALE = 0.5
# Fallback per-joint velocity ceiling (rad/s) if the config has no limit.
_FALLBACK_VEL = 1.5
_VEGA_1P_TORSO_JOINTS = ("torso_j1", "torso_j2", "torso_j3")


class MujocoRobotServer:
    """Serves a MuJoCo sim over the dexcomm protocol for dexcontrol clients."""

    def __init__(
        self,
        sim: SimModel,
        config_path: str,
        firmware_version: str = "0.8.0",
        state_rate_hz: float = 100.0,
    ) -> None:
        """Initialise the server (does not start stepping; call :meth:`run`).

        Args:
            sim: Loaded :class:`SimModel`.
            config_path: Path to the shared Zenoh peer config file.
            firmware_version: Version string reported to the client's version
                check (kept >= the client's minimum to avoid warnings).
            state_rate_hz: Rate at which joint state is published.
        """
        self.sim = sim
        self.model = sim.model
        self.data = sim.data
        self.cfg = sim.robot_info.config
        self._fw_version = firmware_version
        if not np.isfinite(state_rate_hz) or state_rate_hz <= 0:
            raise ValueError("state_rate_hz must be finite and positive")
        self._state_decim = max(1, int(round((1.0 / self.model.opt.timestep) / state_rate_hz)))

        # --- shared state written by callbacks, read by the physics loop ------
        self._ctrl = initial_ctrl(sim)
        self._ctrl_lock = threading.Lock()
        self._software_estop = False
        self._modes: dict[str, list[int]] = {}
        # Motion IDs wait for the final position and velocity to settle.
        self._motions: dict[str, dict[str, Any]] = {}
        self._trajectories: dict[str, tuple[float, JointTrajectory, np.ndarray]] = {}
        # Active velocity-limited position ramps:
        # comp -> {"goal": np.ndarray, "vmax": np.ndarray (rad/s per joint)}
        self._ramp: dict[str, dict[str, Any]] = {}
        self._arm_velocity = np.zeros(self.model.nu)
        self._gain = self.model.actuator_gainprm[:, 0].copy()
        self._bias = self.model.actuator_biasprm[:, 1:3].copy()
        self._bias0 = self.model.actuator_biasprm[:, 0].copy()
        self._limited = self.model.actuator_ctrllimited.copy()
        self._actlimited = self.model.actuator_actlimited.copy()
        self._actrange = self.model.actuator_actrange.copy()
        self._joint_effort = self.model.jnt_actfrcrange.copy()
        self._gripper_vel_limits = {
            comp: self._resolve_vel_limit(comp, fallback=_DEXS_GRIPPER_SPEED)
            for comp in _GRIPPERS
            if (bindings := sim.bindings.get(comp))
            and len(bindings) == 1 and bindings[0].act_id >= 0
            and self.model.actuator_dyntype[bindings[0].act_id] == mujoco.mjtDyn.mjDYN_FILTEREXACT
        }
        self._gripper_speed = {}
        for comp, limits in self._gripper_vel_limits.items():
            bind = sim.bindings[comp][0]
            a = bind.act_id
            self._gripper_speed[a] = limits[0]
            self.data.act[self.model.actuator_actadr[a]] = self.data.qpos[bind.qpos_adr]
            self.model.actuator_actlimited[a] = True
        head = sim.bindings.get("head", [])
        self._head_response = (
            HeadPositionResponse(self.model, self.data, head)
            if [b.name for b in head] == ["head_j1", "head_j2", "head_j3"]
            and all(
                b.act_id >= 0 and self.model.actuator_dyntype[b.act_id] == mujoco.mjtDyn.mjDYN_FILTEREXACT
                for b in head
            )
            else None
        )
        torso = sim.bindings.get("torso", ())
        self._torso_actuators = np.empty(0, dtype=int)
        if tuple(b.name for b in torso) == _VEGA_1P_TORSO_JOINTS and all(
            b.act_id >= 0 and not b.act_is_velocity for b in torso
        ):
            self._torso_actuators = np.array([b.act_id for b in torso])
            self._seed_torso_control_history()
        self._arm_response = {}
        feedforward_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "arm_velocity_feedforward_s",
        )
        if feedforward_id >= 0:
            feedforward = self.model.numeric(feedforward_id).data
            for comp in _ARMS:
                bindings = sim.bindings.get(comp, [])
                if len(bindings) == len(feedforward) and all(b.act_id >= 0 for b in bindings):
                    self._arm_response[comp] = ArmPositionResponse(
                        self.model, self.data, bindings, feedforward
                    )
        # Per managed component: joint velocity ceilings (rad/s) used to convert
        # a motion `scale` into a slew rate.
        self._vel_limit: dict[str, np.ndarray] = {}

        self._stop = threading.Event()
        self._node_closed = False
        self._running = False
        self._t_start = time.monotonic()

        # publishers/subscribers/services kept alive for the process lifetime
        self._keep: list[Any] = []
        self._state_pubs: dict[str, tuple[Any, list]] = {}
        self._status_pubs: dict[str, Any] = {}

        self.node = None
        try:
            self.node = Node(name="mujoco_robot_server", config=ZenohConfig.from_file(config_path))
            self._setup_joint_groups()
            self._setup_special_publishers()
            self._setup_services()
        except BaseException:
            self.shutdown()
            raise
        logger.info(
            f"MuJoCo robot server ready for '{sim.variant}' "
            f"(ROBOT_NAME namespace -> {self.node.namespace or '<env>'})"
        )

    # ------------------------------------------------------------------ setup
    def _comp_cfg(self, comp: str):
        return self.cfg.components[comp]

    def _resolve_vel_limit(self, comp: str, *, fallback: float = _FALLBACK_VEL) -> np.ndarray:
        """Read SDK joint speed limits (rad/s) from the MJCF joint user[0] field."""
        bindings = self.sim.bindings[comp]
        if self.model.nuser_jnt:
            joints = self.model.dof_jntid[[bind.dof_adr for bind in bindings]]
            limits = self.model.jnt_user[joints, 0]
            if np.isfinite(limits).all() and np.all(limits > 0):
                return limits
        return np.full(len(bindings), fallback)

    def _setup_joint_groups(self) -> None:
        """Create state publishers + control/motion subscribers per component."""
        # Managed groups: control/ + motion/target/ in, state/ + motion/status/ out.
        for comp in _MANAGED:
            if comp not in self.sim.bindings:
                continue
            c = self._comp_cfg(comp)
            binds = self.sim.bindings[comp]
            self._modes[comp] = [2 if comp == "head" else 4] * len(binds)
            self._vel_limit[comp] = self._resolve_vel_limit(comp)

            self._state_pubs[comp] = (
                self.node.create_publisher(topic=c.state_sub_topic, encoder=JointStateCodec.encode),
                binds,
            )
            ctrl_topic = c.control_pub_topic
            self._keep.append(
                self.node.create_subscriber(
                    topic=ctrl_topic,
                    callback=self._make_pos_cb(comp, binds),
                    decoder=JointCmdCodec.decode,
                )
            )
            target_topic = ctrl_topic.replace("control/", "motion/target/", 1)
            status_topic = ctrl_topic.replace("control/", "motion/status/", 1)
            self._status_pubs[comp] = self.node.create_publisher(topic=status_topic, encoder=None)
            self._keep.append(
                self.node.create_subscriber(
                    topic=target_topic,
                    callback=self._make_motion_cb(comp, binds),
                    decoder=JointMotionCodec.decode,
                )
            )
            trajectory_topic = ctrl_topic.replace("control/", "motion/trajectory/", 1)
            self._keep.append(
                self.node.create_subscriber(
                    topic=trajectory_topic,
                    callback=self._make_motion_cb(comp, binds, trajectory=True),
                    decoder=JointTrajectoryCodec.decode,
                )
            )

        # Grippers: control/ in, state/ out (no motion plugin).
        for comp in _GRIPPERS:
            if comp not in self.sim.bindings:
                continue
            c = self._comp_cfg(comp)
            binds = self.sim.bindings[comp]
            self._modes[comp] = [4] * len(binds)
            self._state_pubs[comp] = (
                self.node.create_publisher(topic=c.state_sub_topic, encoder=JointStateCodec.encode),
                binds,
            )
            self._keep.append(
                self.node.create_subscriber(
                    topic=c.control_pub_topic,
                    callback=self._make_pos_cb(comp, binds),
                    decoder=JointCmdCodec.decode,
                )
            )

        # Chassis: steer (position) + drive (velocity) on separate topics.
        if "chassis" in self.sim.bindings:
            c = self._comp_cfg("chassis")
            all_binds = self.sim.bindings["chassis"]
            steer = all_binds[:2]
            drive = all_binds[2:]
            self._state_pubs["chassis_steer"] = (
                self.node.create_publisher(topic=c.steer_state_sub_topic, encoder=JointStateCodec.encode),
                steer,
            )
            self._state_pubs["chassis_drive"] = (
                self.node.create_publisher(topic=c.drive_state_sub_topic, encoder=JointStateCodec.encode),
                drive,
            )
            self._keep.append(
                self.node.create_subscriber(
                    topic=c.steer_control_pub_topic,
                    callback=self._make_steer_cb(steer),
                    decoder=JointCmdCodec.decode,
                )
            )
            self._keep.append(
                self.node.create_subscriber(
                    topic=c.drive_control_pub_topic,
                    callback=self._make_drive_cb(drive),
                    decoder=JointCmdCodec.decode,
                )
            )

    def _setup_special_publishers(self) -> None:
        """Publishers for heartbeat / battery / e-stop safety streams.

        Each is optional — variants differ (e.g. the fixed-base vega_1u has no
        battery and no chassis), so only create the publisher if the component
        exists in the config.
        """
        comps = self.cfg.components
        self._hb_pub = None
        if "heartbeat" in comps:
            hb_topic = getattr(comps["heartbeat"], "heartbeat_topic", "heartbeat")
            self._hb_pub = self.node.create_publisher(topic=hb_topic, encoder=BasicDataCodec.encode)
        self._bms_pub = None
        if "battery" in comps:
            self._bms_pub = self.node.create_publisher(
                topic=comps["battery"].state_sub_topic, encoder=BMSStateCodec.encode
            )
        self._estop_pub = None
        if "estop" in comps:
            self._estop_pub = self.node.create_publisher(
                topic=comps["estop"].state_sub_topic, encoder=EStopStateCodec.encode
            )

    def _setup_services(self) -> None:
        """Register all sync queryables the client uses at startup / on demand."""
        q = self.cfg.querables

        self._keep.append(
            self.node.create_service(
                service_name=q["hand_info"], handler=self._svc_hand,
                request_decoder=None, response_encoder=DictDataCodec.encode,
            )
        )
        self._keep.append(
            self.node.create_service(
                service_name=q["version_info"], handler=self._svc_version,
                request_decoder=None, response_encoder=DictDataCodec.encode,
            )
        )
        self._keep.append(
            self.node.create_service(
                service_name=q["status_info"], handler=self._svc_status,
                request_decoder=None, response_encoder=RobotComponentStatesCodec.encode,
            )
        )
        self._keep.append(
            self.node.create_service(
                service_name=q["clear_error"], handler=lambda r: b"",
                request_decoder=None, response_encoder=None,
            )
        )
        self._keep.append(
            self.node.create_service(
                service_name=q["reboot"], handler=lambda r: b"",
                request_decoder=None, response_encoder=None,
            )
        )
        self._keep.append(
            self.node.create_service(
                service_name=q["soc_ntp"], handler=self._svc_ntp,
                request_decoder=DictDataCodec.decode, response_encoder=DictDataCodec.encode,
            )
        )

        # Per-component mode services (arms, head, grippers expose set_mode_query).
        for comp in (*_MANAGED, *_GRIPPERS):
            if comp not in self.sim.bindings:
                continue
            mode_topic = getattr(self._comp_cfg(comp), "set_mode_query", None)
            if not mode_topic:
                continue
            self._keep.append(
                self.node.create_service(
                    service_name=mode_topic,
                    handler=self._gripper_mode if comp in _GRIPPERS else self._make_mode_handler(comp),
                    request_decoder=None, response_encoder=DictDataCodec.encode,
                )
            )

        # Software e-stop set service (only if the variant has an e-stop).
        estop_cfg = self.cfg.components.get("estop")
        estop_q = getattr(estop_cfg, "estop_query_name", None) if estop_cfg else None
        if estop_q:
            self._keep.append(
                self.node.create_service(
                    service_name=estop_q, handler=self._svc_set_estop,
                    request_decoder=DictDataCodec.decode, response_encoder=DictDataCodec.encode,
                )
            )

    # ------------------------------------------------------------- callbacks
    def _valid_position(self, binds, values):
        return all(b.act_id < 0 or not self._limited[b.act_id]
                   or self.model.actuator_ctrlrange[b.act_id, 0] - .001 <= q
                   <= self.model.actuator_ctrlrange[b.act_id, 1] + .001
                   for b, q in zip(binds, values))

    def _write_position(self, comp, binds, position, velocity):
        for i, b in enumerate(binds):
            if b.act_id < 0:
                continue
            mode = self._modes.get(comp)
            if comp in _ARMS:
                if mode[i] not in (4, 5):
                    continue
                self._arm_velocity[b.act_id] = velocity[i]
                self._ctrl[b.act_id] = position[i]
            elif comp != "head" or mode[i] == 2:
                self._ctrl[b.act_id] = position[i]

    def _make_pos_cb(self, comp: str, binds):
        def cb(msg) -> None:
            data = msg.data if hasattr(msg, "data") else msg
            pos = vector(data.get("pos"), len(binds))
            if pos is None or (comp in _MANAGED and not self._valid_position(binds, pos)):
                return
            gripper_limit = self._gripper_vel_limits.get(comp)
            vel = vector(data.get("vel"), len(binds), default=0.0 if gripper_limit is None else gripper_limit[0])
            if (comp in (*_ARMS, "head") or gripper_limit is not None) and vel is None:
                return
            if comp in _ARMS and np.any(abs(vel) > self._vel_limit[comp] + .001):
                return
            with self._ctrl_lock:
                if (self._software_estop or comp in self._motions
                        or comp in self._trajectories or self._ramp.get(comp, {}).get("managed", False)):
                    return
                if comp == "head":
                    self._set_direct_head(pos, vel)
                elif gripper_limit is not None:
                    a = binds[0].act_id
                    self._ctrl[a] = np.clip(pos[0], *self.model.actuator_ctrlrange[a])
                    self._gripper_speed[a] = min(abs(vel[0]), gripper_limit[0])
                else:
                    self._write_position(comp, binds, pos, vel)
        return cb

    def _set_direct_head(self, position, velocity):
        if self._head_response is not None:
            self._head_response.submit(self.data, position, abs(velocity), self._vel_limit["head"])
            return
        self._ramp["head"] = {
            "goal": position, "vmax": np.minimum(abs(velocity), self._vel_limit["head"]),
        }

    def _make_steer_cb(self, binds):
        def cb(msg) -> None:
            data = msg.data if hasattr(msg, "data") else msg
            pos = list(data.get("pos") or [])[:len(binds)]
            pos = vector(pos + [0.] * (len(binds) - len(pos)), len(binds))
            speeds = list(data.get("vel") or [])
            vel = vector(speeds[:len(binds)] if len(speeds) >= len(binds) else [],
                         len(binds), default=_STEER_SPEED)
            if pos is None or vel is None or not self._valid_position(binds, pos):
                return
            with self._ctrl_lock:
                if not self._software_estop:
                    self._ramp["chassis_steer"] = {"goal": pos, "vmax": abs(vel)}
        return cb

    def _make_drive_cb(self, binds):
        group = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TUPLE, "wheel_tread_speed_inputs")
        linear_inputs = set(self.model.tuple(group).objid) if group >= 0 else set()
        radius = self.sim.wheel_radius or 1.0

        def cb(msg) -> None:
            data = msg.data if hasattr(msg, "data") else msg
            speeds = list(data.get("vel") or [])[:len(binds)]
            vel = vector(speeds + [0.] * (len(binds) - len(speeds)), len(binds))
            if vel is None or np.any(abs(vel) > _DRIVE_SPEED + .001):
                return
            with self._ctrl_lock:
                if not self._software_estop:
                    for b, value in zip(binds, vel, strict=True):
                        if b.act_id < 0:
                            continue
                        if b.act_id not in linear_inputs:
                            # Older wheel servos take transmission speed in rad/s.
                            value *= abs(self.model.actuator_gear[b.act_id, 0]) / radius
                        self._ctrl[b.act_id] = value
        return cb

    def _seed_torso_control_history(self):
        actuators = self._torso_actuators
        if not actuators.size:
            return
        data, model = self.data, self.model
        for actuator in actuators:
            count = model.actuator_history[actuator, 0]
            if count:
                times = data.time - model.opt.timestep * np.arange(count, 0, -1)
                mujoco.mj_initCtrlHistory(model, data, actuator, times, np.full(count, self._ctrl[actuator]))

    def _hold(self, comp, bindings):
        if comp == "head" and self._head_response is not None:
            self._head_response.hand_off(self.data, self._ctrl)
        self._ramp.pop(comp, None)
        self._trajectories.pop(comp, None)
        for i, b in enumerate(bindings):
            if b.act_id >= 0:
                self._ctrl[b.act_id] = self.data.qpos[b.qpos_adr]
                self._arm_velocity[b.act_id] = 0.0
                if comp in self._arm_response:
                    self._arm_response[comp].reset(self.data, i)
                if b.act_id in self._gripper_speed:
                    self.data.act[self.model.actuator_actadr[b.act_id]] = self._ctrl[b.act_id]
        if comp == "torso":
            self._seed_torso_control_history()

    def _end_motion(self, comp, state, message=""):
        previous = self._motions.pop(comp, None)
        if previous:
            self._emit_status(self._status_pubs[comp], previous["id"], state, message)

    def _make_motion_cb(self, comp: str, binds, *, trajectory=False):
        status_pub = self._status_pubs[comp]
        size = len(binds)

        def cb(msg) -> None:
            data = msg.data if hasattr(msg, "data") else msg
            cancel_id = data.get("cancel_motion_id")
            motion_id = data.get("motion_id")
            with self._ctrl_lock:
                if cancel_id:
                    if self._motions.get(comp, {}).get("id") == cancel_id:
                        self._hold(comp, binds)
                        self._end_motion(comp, "cancelled", "cancelled by client")
                    return
                if self._software_estop or (comp == "head" and 1 in self._modes[comp]) or (
                    comp in _ARMS and any(mode != 4 for mode in self._modes[comp])
                ):
                    if motion_id:
                        self._emit_status(status_pub, motion_id, "failed", "position control is unavailable")
                    return
                try:
                    scale = vector(data.get("scale"), size, default=_DEFAULT_SCALE)
                    if scale is None or np.any((scale <= 0.) | (scale > 1.)):
                        raise ValueError("Invalid velocity scale")
                    vmax = scale * self._vel_limit[comp]
                    if trajectory:
                        start = [self.data.qpos[b.qpos_adr] for b in binds]
                        path = JointTrajectory(data.get("points"), start)
                        target = path.positions[-1]
                        if not all(self._valid_position(binds, q) for q in path.positions):
                            raise ValueError("Trajectory waypoint exceeds position limits")
                    else:
                        path = None
                        target = vector(data.get("pos"), size)
                        if target is None or not self._valid_position(binds, target):
                            raise ValueError("Invalid position target")
                        duration = float(data.get("duration_ms") or 0) / 1000.
                        if not np.isfinite(duration) or duration < 0:
                            raise ValueError("Invalid motion duration")
                except (TypeError, ValueError) as error:
                    if motion_id:
                        self._emit_status(status_pub, motion_id, "failed", str(error))
                    return
                self._end_motion(comp, "superseded", "superseded by a new motion")
                if comp == "head" and self._head_response is not None:
                    self._head_response.hand_off(self.data, self._ctrl)
                self._ramp.pop(comp, None)
                self._trajectories.pop(comp, None)
                if path is None:
                    if duration > 0:
                        commanded = [self._ctrl[b.act_id] for b in binds]
                        vmax = np.minimum(vmax, abs(target - commanded) / duration)
                    self._ramp[comp] = {"goal": target, "vmax": vmax, "managed": True}
                else:
                    self._trajectories[comp] = (self.data.time, path, vmax)
                if motion_id:
                    self._motions[comp] = {"id": motion_id, "target": target, "settle_start": None}
                    self._emit_status(status_pub, motion_id, "working")
        return cb


    # -------------------------------------------------------------- services
    # Map the end-effector config class to the HandType string dexcontrol expects.
    _HAND_TYPE_BY_CFG = {
        "DexDGripperConfig": "DexGripper",
        "DexSGripperConfig": "DexGripper",
    }

    def _svc_hand(self, _req) -> dict[str, str]:
        def kind(side: str) -> str:
            comp = f"{side}_hand"
            cfg = self.cfg.components.get(comp)
            if cfg is None or comp not in self.sim.bindings:
                return "UNKNOWN"
            return self._HAND_TYPE_BY_CFG.get(type(cfg).__name__, "UNKNOWN")
        return {"left": kind("left"), "right": kind("right")}

    def _svc_version(self, _req) -> dict[str, Any]:
        # software_version is an int the client compares against its minimum;
        # report a high value so the sim never trips the "firmware too old" path.
        return {
            "version": self._fw_version,
            "min_client_version": "0.8.0",
            "firmware_version": {
                "soc": {
                    "hardware_version": 1,
                    "software_version": 999999,
                    "compile_time": "sim",
                    "main_hash": "simulate",
                    "sub_hash": "simulate",
                }
            },
        }

    def _svc_status(self, _req) -> dict[str, Any]:
        with self._ctrl_lock:
            states = {}
            for name in self._state_pubs:
                modes = self._modes.get(name)
                operation = 0
                if name in (*_ARMS, "head") and modes is not None:
                    operation = 1 if 1 in modes else 2
                states[name] = {"connection": 2, "operation": operation}
            return {"states": states}

    def _svc_ntp(self, req) -> dict[str, Any]:
        now = time.time_ns()
        request = req.data if hasattr(req, "data") else req
        if not isinstance(request, dict):
            return {"success": False, "message": "Expected a clock request object"}
        return {"client_send_time_ns": request.get("client_send_time_ns", 0),
                "server_receive_time_ns": now, "server_send_time_ns": time.time_ns(),
                "sample_index": request.get("sample_index", 0),
                "total_samples": request.get("sample_count", 1)}

    def _make_mode_handler(self, comp: str):
        def handler(request) -> dict[str, Any]:
            raw = request.data if hasattr(request, "data") else request
            with self._ctrl_lock:
                modes = self._modes[comp]
                if not raw:
                    return {"success": True, "mode": modes.copy()}
                try:
                    goal = list(JointModeCodec.decode(bytes(raw)).get("mode", []))
                except (TypeError, ValueError, RuntimeError):
                    return {"success": False, "message": "Invalid joint mode request"}
                if len(goal) != len(modes):
                    return {"success": False, "message": "Wrong number of joint modes"}
                if comp == "head":
                    goal = [2 if mode == 2 else 1 for mode in goal]
                elif comp in _ARMS and any(mode not in (1, 2, 4, 5) for mode in goal):
                    return {"success": False, "message": "Arm mode is unavailable in simulation"}
                if goal != modes:
                    self._hold(comp, self.sim.bindings[comp])
                    self._end_motion(comp, "cancelled", "motor mode changed")
                    self._modes[comp] = goal
                return {"success": True, "mode": goal.copy()}
        return handler

    @staticmethod
    def _gripper_mode(request):
        """The DexS mode service uses JSON. This model implements PVT position commands."""
        raw = request.data if hasattr(request, "data") else request
        if raw:
            try:
                command = json.loads(bytes(raw))
            except (UnicodeDecodeError, ValueError, TypeError):
                command = None
            if not isinstance(command, dict) or command.get("mode") != "pvt":
                return {"success": False, "message": "The simulated gripper supports pvt"}
        return {"success": True, "mode": "pvt"}

    def _svc_set_estop(self, req) -> dict[str, Any]:
        data = req.data if hasattr(req, "data") else req
        if not isinstance(data, dict) or not isinstance(data.get("enabled"), bool):
            return {"success": False, "message": "Expected a boolean enabled field"}
        with self._ctrl_lock:
            self._software_estop = data["enabled"]
            if self._software_estop:
                for comp in (*_MANAGED, *_GRIPPERS):
                    if comp in self.sim.bindings:
                        self._hold(comp, self.sim.bindings[comp])
                        self._end_motion(comp, "cancelled", "software e-stop")
                chassis = self.sim.bindings.get("chassis", [])
                self._hold("chassis_steer", chassis[:2])
                for b in chassis[2:]:
                    if b.act_id >= 0:
                        self._ctrl[b.act_id] = 0.0
        logger.info(f"Software e-stop -> {self._software_estop}")
        return {"success": True, "message": "ok (sim)"}

    # ---------------------------------------------------------------- publish
    def _now_ns(self) -> int:
        return time.time_ns()

    def _emit_status(self, pub, motion_id: int, state: str, message: str = "") -> None:
        pub.publish(json.dumps({"motion_id": int(motion_id), "state": state, "message": message}).encode())

    def _publish_states(self) -> None:
        ts = self._now_ns()
        radius = self.sim.wheel_radius or 1.0
        for name, (pub, binds) in self._state_pubs.items():
            position = np.array([self.data.qpos[b.qpos_adr] for b in binds])
            velocity = np.array([self.data.qvel[b.dof_adr] for b in binds])
            if name == "chassis_drive":
                # Gear direction maps mirrored hinge coordinates to SDK wheel coordinates.
                direction = np.sign([self.model.actuator_gear[b.act_id, 0] for b in binds])
                position *= direction
                velocity *= direction * radius
            payload = {"pos": position.tolist(), "vel": velocity.tolist(), "timestamp_ns": ts}
            if name in ("head", "torso", *_GRIPPERS):
                payload["torque"] = [float(self.data.qfrc_actuator[b.dof_adr]) for b in binds]
            pub.publish(payload)

    def _publish_safety(self) -> None:
        # The heartbeat monitor treats the payload as a clock reading (epoch
        # milliseconds) and times out on the skew vs its own clock, not just on
        # receipt. On one machine both clocks match, so publish epoch-ms.
        if self._hb_pub is not None:
            self._hb_pub.publish(float(self.node.get_time_ns() / 1e6))
        if self._estop_pub is not None:
            self._estop_pub.publish(
                {
                    "software_estop_enabled": self._software_estop,
                    "left_base_estop_enabled": False,
                    "right_base_estop_enabled": False,
                    "torso_estop_enabled": False,
                    "remote_estop_enabled": False,
                }
            )

    def _publish_battery(self) -> None:
        if self._bms_pub is not None:
            self._bms_pub.publish(
                {"percentage": 100, "temperature": 30.0, "current": 1.0, "voltage": 48.0}
            )

    def _advance_ramps(self, dt: float) -> None:
        for comp, ramp in list(self._ramp.items()):
            binds = self.sim.bindings["chassis"][:2] if comp == "chassis_steer" else self.sim.bindings[comp]
            acts = [b.act_id for b in binds]
            current = self._ctrl[acts]
            limit = ramp["vmax"] * dt
            delta = ramp["goal"] - current
            step = np.clip(delta, -limit, limit)
            reached = np.all(abs(delta) <= limit)
            rates = np.zeros(len(binds)) if reached else step / dt
            self._write_position(comp, binds, current + step, rates)
            if reached:
                del self._ramp[comp]
        for comp, (start, path, vmax) in list(self._trajectories.items()):
            bind = self.sim.bindings[comp]
            current = self._ctrl[[b.act_id for b in bind]]
            position, velocity, done = path.sample(self.data.time - start)
            # Cubic and quintic interpolation can exceed limits between two
            # valid waypoints. Stop before passing that reference to the servo.
            if not self._valid_position(bind, position) or not np.isfinite(velocity).all():
                self._hold(comp, bind)
                self._end_motion(comp, "failed", "Interpolated trajectory exceeds joint limits")
                continue
            delta = position - current
            step = np.clip(delta, -vmax * dt, vmax * dt)
            slew_limited = abs(delta - step) > 1e-9
            rates = np.where(slew_limited, step / dt, np.clip(velocity, -vmax, vmax))
            self._write_position(comp, bind, current + step, rates)
            if done and not np.any(slew_limited):
                del self._trajectories[comp]

    def _apply_control(self, data):
        data.ctrl[:] = self._ctrl
        # MuJoCo integrates the jaw filter. The wire speed bounds this tick's
        # activation change, including a zero-speed hold and the final snap.
        for a, speed in self._gripper_speed.items():
            ref = data.act[self.model.actuator_actadr[a]]
            delta = speed * self.model.opt.timestep
            lo, hi = ref - delta, ref + delta
            if abs(self._ctrl[a] - ref) <= 1e-6:
                lo = hi = np.clip(self._ctrl[a], lo, hi)
            self.model.actuator_actrange[a] = [lo, hi]
        for comp in (*_ARMS, "head"):
            filtered_arm = comp in self._arm_response
            for i, b in enumerate(self.sim.bindings.get(comp, [])):
                a = b.act_id
                if a < 0:
                    continue
                mode = self._modes[comp][i]
                gain = self._gain[a]
                joint = self.model.dof_jntid[b.dof_adr]
                if self.model.jnt_actgravcomp[joint]:
                    # A disabled motor must also stop supplying gravity torque.
                    enabled = mode in (4, 5) or (comp == "head" and mode == 2)
                    self.model.jnt_actfrcrange[joint] = self._joint_effort[joint] if enabled else 0.
                damping_bias = self._bias[a, 1]
                if (comp == "head" and mode == 2) or mode == 4:
                    self.model.actuator_gainprm[a, 0] = gain
                    self.model.actuator_biasprm[a, 1:3] = self._bias[a]
                    self.model.actuator_ctrllimited[a] = self._limited[a] and not filtered_arm
                    if comp in _ARMS and not filtered_arm and gain:
                        data.ctrl[a] -= damping_bias / gain * self._arm_velocity[a]
                elif mode == 5:
                    self.model.actuator_gainprm[a, 0] = -damping_bias
                    self.model.actuator_biasprm[a, 1:3] = [0., damping_bias]
                    self.model.actuator_ctrllimited[a] = False
                    data.ctrl[a] = self._arm_velocity[a]
                else:
                    self.model.actuator_gainprm[a, 0] = 0.0
                    self.model.actuator_biasprm[a, 1:3] = 0.0
        for comp, response in self._arm_response.items():
            response.step(self.model, data, self._arm_velocity, self._modes[comp])
        if self._head_response is not None:
            self._head_response.step(data)

    def _check_motions(self) -> None:
        with self._ctrl_lock:
            for comp, motion in list(self._motions.items()):
                if comp in self._ramp or comp in self._trajectories:
                    continue
                binds = self.sim.bindings[comp]
                pos = np.array([self.data.qpos[b.qpos_adr] for b in binds])
                vel = np.array([self.data.qvel[b.dof_adr] for b in binds])
                if np.all(abs(pos - motion["target"]) < _POS_TOL) and np.all(abs(vel) < _VEL_TOL):
                    self._end_motion(comp, "finished")
                    continue
                if motion["settle_start"] is None:
                    motion["settle_start"] = self.data.time
                elif self.data.time - motion["settle_start"] > _SETTLE_TIMEOUT:
                    self._hold(comp, binds)
                    self._end_motion(comp, "failed", "target did not settle")

    def _aux_loop(self) -> None:
        """Dedicated thread for safety streams (heartbeat / e-stop / battery).

        Kept off the physics loop so the client's heartbeat monitor never
        starves if a frame is slow — mirrors how real firmware publishes its
        heartbeat on an independent timer.
        """
        hb_period = 1.0 / 50.0  # 50 Hz heartbeat (client timeout is ~1 s)
        k = 0
        while not self._stop.wait(hb_period):
            try:
                self._publish_safety()  # heartbeat + e-stop, every tick
                if k % 50 == 0:  # ~1 Hz battery
                    self._publish_battery()
                k += 1
            except Exception as e:  # pragma: no cover - keep the thread alive
                logger.debug(f"aux publish note: {e}")

    # -------------------------------------------------------------------- run
    def run(self, viewer: bool = True, realtime: bool = True) -> None:
        """Step the simulation and serve until interrupted.

        Uses frame-based stepping (~60 Hz frames, N physics substeps each) which
        paces far more reliably than a per-step sleep at the 500 Hz physics rate.

        Args:
            viewer: Launch the interactive MuJoCo passive viewer.
            realtime: Pace stepping to wall-clock (1x). If False, run as fast
                as possible (useful for headless batch).
        """
        dt = self.model.opt.timestep
        substeps = max(1, round(1.0 / (60.0 * dt)))
        frame_dt = substeps * dt
        steps = 0

        aux = threading.Thread(target=self._aux_loop, name="sim-aux", daemon=True)
        ctx = None
        with self._ctrl_lock:
            if self._running or self._stop.is_set():
                raise RuntimeError("This server is already running or has been stopped")
            self._running = True
        try:
            if viewer:
                from mujoco import viewer as mj_viewer
                ctx = mj_viewer.launch_passive(self.model, self.data)
            aux.start()
            while not self._stop.is_set():
                if ctx is not None and not ctx.is_running():
                    break
                t0 = time.perf_counter()
                for _ in range(substeps):
                    with self._ctrl_lock:
                        self._advance_ramps(dt)
                        self._apply_control(self.data)
                        mujoco.mj_step(self.model, self.data)
                    steps += 1
                    if steps % self._state_decim == 0:
                        self._publish_states()
                self._check_motions()
                if ctx is not None:
                    ctx.sync()

                if realtime:
                    lag = frame_dt - (time.perf_counter() - t0)
                    if lag > 0:
                        time.sleep(lag)
        finally:
            self._stop.set()
            if aux.ident is not None:
                aux.join()
            try:
                if ctx is not None:
                    ctx.close()
            finally:
                with self._ctrl_lock:
                    self._running = False
                self.shutdown()

    def shutdown(self) -> None:
        """Stop the loop and tear down the dexcomm node."""
        self._stop.set()
        with self._ctrl_lock:
            if self._node_closed or self._running:
                return
            self._node_closed = True
            # The caller owns SimModel and may reuse it for another session.
            self.model.actuator_gainprm[:, 0] = self._gain
            self.model.actuator_biasprm[:, 1:3] = self._bias
            self.model.actuator_biasprm[:, 0] = self._bias0
            self.model.actuator_ctrllimited[:] = self._limited
            self.model.actuator_actlimited[:] = self._actlimited
            self.model.actuator_actrange[:] = self._actrange
            self.model.jnt_actfrcrange[:] = self._joint_effort
        try:
            if self.node is not None:
                self.node.shutdown()
        except Exception as e:  # pragma: no cover - best effort
            logger.debug(f"node shutdown note: {e}")
