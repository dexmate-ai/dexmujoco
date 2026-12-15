# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco==4.1.0", "numpy", "Pillow"]
# ///
"""Regenerate the README preview PNGs of every robot.

Run `uv run --script scripts/render_readme.py` from the repository root.
The renderer uses MuJoCo Filament over Vulkan and needs no display.

Each robot keeps its preview files in robots/<robot>/readme/:

- <name>.xml: a render scene that includes a robot XML and studio.xml.
  Each one renders to <name>.png beside it.
- studio.xml: the sky, floor, lights and Filament quality settings, after
  MuJoCo Menagerie's scenes.
- render.json: the camera azimuth in degrees and joint positions that
  override the home keyframe for the picture, for example
  {"azimuth": 150, "qpos": {"L_arm_j1": 1.19, "R_arm_j1": -1.21}}.

Images are rendered at twice their size with 8x MSAA and downsampled.
--output-dir writes the PNGs elsewhere, keeping robots/<robot>/readme/.
"""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco as mj
import numpy as np
from mujoco import mjrf
from PIL import Image

ROBOTS_DIR = Path(__file__).resolve().parents[1] / "robots"
WIDTH, HEIGHT = 1440, 1760
SUPERSAMPLE = 2
RENDER_WIDTH, RENDER_HEIGHT = WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE
DEFAULT_AZIMUTH, ELEVATION = 150.0, -20.0
FRAME_FILL = 0.72  # fraction of the frame the robot's silhouette may span
MSAA = 8


def image_jobs(robots_dir, output_dir):
    jobs = {}
    for robot in sorted(path for path in robots_dir.iterdir() if path.is_dir()):
        readme = robot / "readme"
        for scene in sorted(readme.glob("*.xml")):
            if scene.name == "studio.xml":
                continue
            target = output_dir / robot.name / "readme" if output_dir else readme
            jobs[target / f"{scene.stem}.png"] = scene
    return jobs


def robot_config(scene_path):
    path = scene_path.with_name("render.json")
    if not path.is_file():
        return DEFAULT_AZIMUTH, {}
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object")
    azimuth = config.get("azimuth", DEFAULT_AZIMUTH)
    if type(azimuth) not in (int, float) or not math.isfinite(azimuth):
        raise ValueError(f"{path} must define a finite numeric azimuth in degrees")
    qpos = config.get("qpos", {})
    if not isinstance(qpos, dict) or not all(
            isinstance(name, str) and type(value) in (int, float) and math.isfinite(value)
            for name, value in qpos.items()):
        raise ValueError(f"{path}: qpos must map joint names to finite numbers")
    return azimuth, qpos


def load_model(scene_path):
    spec = mj.MjSpec.from_file(str(scene_path))
    spec.visual.global_.offwidth = RENDER_WIDTH
    spec.visual.global_.offheight = RENDER_HEIGHT
    return spec.compile()


def posed_data(model, scene_path, qpos):
    key_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, "home")
    if key_id < 0:
        raise ValueError(f"{scene_path}: missing required MJCF keyframe 'home'")
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, key_id)
    for joint, value in qpos.items():
        joint_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, joint)
        if joint_id < 0:
            raise ValueError(f"{scene_path}: render.json names unknown joint {joint!r}")
        data.qpos[model.jnt_qposadr[joint_id]] = value
    mj.mj_forward(model, data)
    return data


def fitted_camera(model, data, options, azimuth):
    # Use the posed renderable geoms, including world-attached stands.
    corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    points = []
    for geom in range(model.ngeom):
        group = min(max(model.geom_group[geom], 0), len(options.geomgroup) - 1)
        if (model.geom_type[geom] == mj.mjtGeom.mjGEOM_PLANE
                or not options.geomgroup[group]
                or model.geom_rgba[geom, 3] <= 0):
            continue
        rotation = data.geom_xmat[geom].reshape(3, 3)
        if model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[start:start+count]
        else:
            center, half_size = model.geom_aabb[geom].reshape(2, 3)
            local = center + corners * half_size
        points.append(local @ rotation.T + data.geom_xpos[geom])
    if not points:
        raise ValueError("The model has no visible robot geometry")

    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = azimuth, ELEVATION, 1.0
    direction = mj.mjv_camera2GLCamera(model, data, camera)
    basis = np.array([np.cross(direction.forward, direction.up), direction.up, direction.forward])
    projected = np.concatenate(points) @ basis.T
    center = (projected.min(axis=0) + projected.max(axis=0)) / 2
    right, up, depth = (projected - center).T
    slope = np.tan(np.deg2rad(model.vis.global_.fovy / 2))
    # Leave space around the projected silhouette even at the closest depth.
    camera.lookat[:] = center @ basis
    camera.distance = np.max(np.maximum(abs(right) / (slope * WIDTH / HEIGHT * FRAME_FILL),
                                        abs(up) / (slope * FRAME_FILL)) - depth)
    view = mj.mjv_camera2GLCamera(model, data, camera)
    return mjrf.Camera(
        pos=view.pos, forward=view.forward, up=view.up,
        frustum_bottom=view.frustum_bottom, frustum_top=view.frustum_top,
        frustum_near=view.frustum_near, frustum_far=view.frustum_far,
        frustum_center=view.frustum_center, frustum_width=view.frustum_width,
        orthographic=view.orthographic, projection=view.projection, distortion=view.distortion,
    )


def render(context, scene_path):
    azimuth, qpos = robot_config(scene_path)
    model = load_model(scene_path)
    data = posed_data(model, scene_path, qpos)
    options = mj.MjvOption()
    options.geomgroup[[3, 5]] = 0
    options.sitegroup[:] = 0
    camera = fitted_camera(model, data, options, azimuth)

    scene = context.create_scene(mjrf.SceneParams())
    scene.configure_from_model(model)
    scene.set_msaa(MSAA)
    resources = mjrf.ModelResources(context, model)
    lights = mjrf.ModelLights(scene, resources)
    renderables = mjrf.ModelRenderables(scene, resources)
    for actor in (lights, renderables):
        actor.set_options(options)
        actor.update(data)
    target = context.create_render_target(mjrf.RenderTargetConfig(
        width=RENDER_WIDTH, height=RENDER_HEIGHT, color_format=mjrf.PixelFormat.PIXEL_FORMAT_RGB8,
    ))
    pixels = np.empty((RENDER_HEIGHT, RENDER_WIDTH, 3), dtype=np.uint8)
    read = mjrf.ReadRequest(target=target)
    read.set_buffer(pixels)
    request = mjrf.RenderRequest(
        scene=scene, camera=camera, target=target, headlight=False,
        viewport=mjrf.Rect(left=0, bottom=0, width=RENDER_WIDTH, height=RENDER_HEIGHT),
    )
    context.wait_for_frame(context.render([request], [read]))
    return np.asarray(Image.fromarray(pixels).resize((WIDTH, HEIGHT), Image.LANCZOS))


def save_png(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        Image.fromarray(pixels).save(staged, optimize=True)
        staged.chmod(0o644)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--robots-dir", type=Path, default=ROBOTS_DIR,
                        help="directory containing the robot subdirectories")
    parser.add_argument("--output-dir", type=Path, help="write PNGs under this directory")
    parser.add_argument("--list", action="store_true", help="list scenes and output paths")
    args = parser.parse_args()
    try:
        jobs = image_jobs(args.robots_dir, args.output_dir)
    except OSError as error:
        parser.error(str(error))
    if not jobs:
        parser.error(f"No robots/<robot>/readme/*.xml render scenes under {args.robots_dir}")
    if args.list:
        for output, scene in jobs.items():
            print(f"{scene} -> {output}")
        return
    context = mjrf.Context(mjrf.ContextConfig(
        graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN, software_rendering=True,
    ))
    try:
        rendered = {output: render(context, scene) for output, scene in jobs.items()}
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")
    for output, pixels in rendered.items():
        save_png(output, pixels)
        print(f"{jobs[output]} -> {output}", flush=True)


if __name__ == "__main__":
    main()
