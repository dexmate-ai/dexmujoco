<div align="center">
  <h1>🦾 DexMuJoCo</h1>
  <p>
    <strong>MuJoCo Simulation of Dexmate Robots, Controlled with DexControl</strong>
  </p>
  <p>
    <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB">
    <img alt="MuJoCo 3.5+" src="https://img.shields.io/badge/MuJoCo-3.5%2B-99521C">
    <img alt="DexControl 0.8.1+" src="https://img.shields.io/badge/DexControl-0.8.1%2B-246B60">
    <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-green">
  </p>
</div>

## 🎯 Overview

DexMuJoCo is the MuJoCo companion to [dexmate-urdf](https://github.com/dexmate-ai/dexmate-urdf), which hosts the URDF descriptions of Dexmate’s robots. It turns those descriptions into MJCF models with effective actuator parameters identified from hardware responses recorded with each robot’s default controller gains. Use it to:

- 🎮 Test robot commands through the same DexControl API used on hardware
- 🧩 Load the MJCF models directly into your own MuJoCo project

The [`robots/`](robots) directory follows dexmate-urdf: each model corresponds to a dexmate-urdf robot and keeps its robot name. More dexmate-urdf robots will be added over time.

## 📦 Installation

Run this command from the repository root:

```shell
pip install .
```

## 🚀 Quick Start

Start the simulator and viewer in one terminal.

```bash
python -m dexmujoco
```

Add `--headless` to run without the viewer.

In a second terminal, use the settings printed by the server to run the arm demo.

```bash
export ROBOT_CONFIG=vega_1p_gripper
export ROBOT_NAME=dm/vg0000000000-1p
python examples/move_arms_demo.py
```

`ROBOT_CONFIG` selects the robot model, here the DexS gripper Vega 1P. `ROBOT_NAME` follows the robot serial-number format, `dm/vg<serial>-<version>`; the simulator uses an all-zero serial.

For other SDK examples, see [Run DexControl examples with DexMuJoCo](examples/README.md).

## 🤖 Available Models

| Robot (`--variant`) | Bare wrists | DexS grippers |
| :---: | :---: | :---: |
| [**vega_1p**](robots/dexmate_vega_1p/README.md)<br> | <img src="robots/dexmate_vega_1p/readme/vega_1p_bare.png" alt="Vega 1P with bare wrists" width="160"><br>`vega_1p` | <img src="robots/dexmate_vega_1p/readme/vega_1p.png" alt="Vega 1P with DexGripper S grippers" width="160"><br>`vega_1p_gripper` **(default)** |
| [**vega_1u**](robots/dexmate_vega_1u/README.md)<br>(fixed stand) | <img src="robots/dexmate_vega_1u/readme/vega_1u_bare.png" alt="Vega 1U with bare wrists" width="160"><br>`vega_1u` | <img src="robots/dexmate_vega_1u/readme/vega_1u.png" alt="Vega 1U with DexGripper S grippers" width="160"><br>`vega_1u_gripper` |

### Wrist without the force/torque sensor

The models above use the wrist **without** the force/torque (FT) sensor, as fitted to later Vega hardware. Its flange is 30.2 mm shorter than the FT sensor, so the tool frame sits 30.2 mm closer to the shoulder than in an FT model. Each variant matches dexmate-urdf’s `_no_ft` model:

| DexMuJoCo variant | dexmate-urdf model | `dexmate_urdf.vega.get_model(...)` |
| :--- | :--- | :--- |
| `vega_1p` | `vega_1p_no_ft` | `"vega_1p", end_effector=None, wrist_ft=False` |
| `vega_1p_gripper` | `vega_1p_no_ft_gripper` | `"vega_1p", end_effector="gripper", wrist_ft=False` |
| `vega_1u` | `vega_1u_no_ft` | `"vega_1u", end_effector=None, wrist_ft=False` |
| `vega_1u_gripper` | `vega_1u_no_ft_gripper` | `"vega_1u", end_effector="gripper", wrist_ft=False` |

## 🔗 Compatibility

DexMuJoCo has its own version numbers. Each release builds its models from one dexmate-urdf release and supports a range of DexControl, MuJoCo, and Python versions.

| DexMuJoCo | dexmate-urdf | DexControl | MuJoCo | Python |
| :--- | :--- | :--- | :--- | :--- |
| `0.2.0` | `0.9.1` | `>=0.8.1` | `>=3.5` (validated `3.10.0`) | `>=3.10` |

- **dexmate-urdf** is the release the MJCF models are built from. Each robot’s README in
  [`robots/`](robots) records it as well.
- **DexControl** lists the oldest supported release. CI tests that release and the latest one.
- **MuJoCo** lists the oldest release that loads the models. The validated release was used to
  compare the models with hardware recordings and is pinned in CI.

## 🧩 Use the MJCF Outside DexMuJoCo

To export a single variant, such as the [Vega 1P DexS scene](robots/dexmate_vega_1p/scene.xml), run

```shell
python -m dexmujoco.export_model vega_1p_gripper vega_1p_gripper.zip
```

Extract the ZIP and keep its directory layout. Open `dexmate_vega_1p/scene.xml` for the default floor and lighting, or open [`vega_1p_gripper.xml`](robots/dexmate_vega_1p/vega_1p_gripper.xml) as the starting point for your own scene. The scene includes the robot XML, which loads its meshes from `assets/`. The models need MuJoCo 3.5 or later.

### Control inputs and DexControl commands

Write each input to `data.ctrl[model.actuator(name).id]`. The calls use the robot’s default motor modes and these component handles.

```python
head, arm, torso = robot.head, robot.left_arm, robot.torso
chassis, hand = robot.chassis, robot.left_hand
```

The table maps accepted SDK commands to actuator inputs. The MJCF stores joint speed limits in `model.jnt_user[joint_id, 0]` (rad/s). When writing to `data.ctrl` directly, the caller handles the SDK’s command and feedback checks. Here `dt = model.opt.timestep` in seconds.

| MJCF actuator input | DexControl 0.8+ (Python) | Standalone control logic |
|:---|:---|:---|
| **Head** · rad<br>`head_j1`–`head_j3` | <pre>head.set_joint_pos(q, joint_vel=[3.2] * 3)</pre> | None for targets ramped at ≤3.2 rad/s per joint. <details><summary>Abrupt targets</summary>Before each <code>mj_step</code>, enable <code>actuator_actlimited</code> and set <code>actuator_actrange</code> to the current activation ± <code>3.2 * dt</code>. MuJoCo filters the target.</details> |
| **Arms · position** · rad<br>`L_arm_j1`–`L_arm_j7` | <pre>arm.set_joint_pos(q)</pre> | Keep all seven `_velocity_ff` inputs at zero. When switching from feedforward, write zeros once and let the filters decay. |
| **Arms · feedforward**<br>`L_arm_j1_velocity_ff` through `L_arm_j7_velocity_ff` (rad/s), alongside position | <pre>arm.set_joint_pos(q, joint_vel=dq)</pre> | None while the combined reference is in range. <details><summary>Joint-limit clipping</summary>Each step, compute <code>r = filtered_q + k * filtered_dq</code> using the joint’s <code>arm_velocity_<wbr>feedforward_s</code> coefficient for <code>k</code>. Set the position actuator’s <code>biasprm[0]</code> to <code>Kp * (clip(r, lo, hi) - r)</code> using its control limits for <code>lo</code> and <code>hi</code>.</details> |
| **Torso** · rad<br>`torso_j1`–`torso_j3` | <pre>torso.set_joint_pos(q)</pre> | None. |
| **Wheel base**<br>Steering (rad)<br>`L_wheel_j1`, `R_wheel_j1`<br>Tread speed (m/s)<br>`L_wheel_j2_drive`, `R_wheel_j2_drive` | <pre>chassis.set_motion_state(angles, speeds)</pre> | Ramp steering at ≤3.0 rad/s. If either tread speed exceeds 0.8 m/s in magnitude, multiply both by 0.8 divided by the larger absolute speed. |
| **DexS gripper**<br>`L_gripper_j1` (0–0.96 rad) | <pre>hand.set_joint_pos([q])</pre> | DexMuJoCo defaults to 0.9 rad/s for a position-only jaw command. None for targets already ramped within that rate. <details><summary>Abrupt targets</summary>Before each <code>mj_step</code>, enable <code>actuator_actlimited</code> and set <code>actuator_actrange</code> to the current activation ± <code>0.9 * dt</code>.</details> |

## 📚 Package Structure

```text
robots/
├── dexmate_vega_1p/            # Mobile base, two arms, head, torso
│   ├── vega_1p.xml             # Bare wrists
│   ├── vega_1p_gripper.xml     # DexS grippers
│   ├── scene.xml               # vega_1p_gripper with floor and lighting
│   ├── scene_bare.xml          # vega_1p with floor and lighting
│   └── assets/                 # Meshes
└── dexmate_vega_1u/            # Fixed stand, same layout
```

## 📝 Changelog

Each robot folder has its own changelog, for example [robots/dexmate_vega_1p/CHANGELOG.md](robots/dexmate_vega_1p/CHANGELOG.md).

## 📄 Licensing

### 🔓 Apache License 2.0
DexMuJoCo and the Vega models are licensed under the **Apache License 2.0**. This permissive license allows you to:

- ✅ Use the software commercially
- ✅ Modify the software and create derivatives
- ✅ Distribute copies and modifications
- ✅ Use patent claims (if applicable)

See the [LICENSE](./LICENSE) file for the complete license text.

---

<div align="center">
  <h3>🤝 Need help with robot simulation?</h3>
  <p>
    <a href="https://www.dexmate.com">🌐 Visit Website</a> •
    <a href="mailto:contact@dexmate.ai">📧 Contact Us</a> •
    <a href="./robots/">📚 View Robots</a>
  </p>
</div>
