# Run DexControl examples with DexMuJoCo

Start DexMuJoCo with `python -m dexmujoco`. In a second terminal, paste the
environment settings printed by the simulator. From the DexMuJoCo repository
root, run the [arm demo](move_arms_demo.py):

```bash
python examples/move_arms_demo.py
```

To run other examples, keep those environment settings and switch to the
DexControl source or SDK directory for your installed version (0.8.1 or later).
For example, read the simulated joint state with:

```bash
./run python read_joint_states
```

Use the SDK’s normal client connection. Its `--simulated` flag selects
DexControl’s separate in-process simulator. Choose examples for components on
your model. Chassis and torso motion require a Vega 1P. Camera, IMU, lidar, and
motor-current streams are unavailable in DexMuJoCo. [DexControl SDK releases](https://github.com/dexmate-ai/dexcontrol/releases)
