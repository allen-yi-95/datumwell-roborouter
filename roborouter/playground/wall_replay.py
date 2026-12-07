"""Re-execute the filmed WALL / Panda actions from the original initial conditions."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .franka import FrankaControl
from .install_assets import install_replay_panda


def model_for_replay():
    assets = install_replay_panda()
    root = ET.parse(assets / "panda.xml").getroot()
    root.find("compiler").set("meshdir", str(assets / "assets"))
    root.remove(root.find("keyframe"))
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="1 -.6 1.8", dir="-.3 .2 -1", diffuse=".8 .8 .8")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 .01", rgba=".58 .52 .44 1", friction="1 .005 .0001")
    ET.SubElement(world, "geom", name="work_surface", type="box", pos=".53 0 .07", size=".245 .28 .07", rgba=".67 .59 .44 1", friction="1 .005 .0001")
    block = ET.SubElement(world, "body", name="red_block", quat=".92387953 0 0 .38268343", pos=".452 0 .17")
    ET.SubElement(block, "freejoint", name="block_joint")
    ET.SubElement(block, "geom", name="cube", type="box", size=".023 .023 .026", mass=".04", rgba=".8 .025 .02 1", friction="1 .005 .0001")
    ET.SubElement(root.find(".//body[@name='link7']"), "site", name="wall_flange", pos="0 0 .107", size=".001", rgba="0 0 0 0")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def replay(on_step=None):
    model = model_for_replay()
    data = mujoco.MjData(model)
    ctrl = FrankaControl(model, data, "wall_flange", range(7), ("left_finger", "right_finger"), "actuator8", "link0")
    data.qpos[:7] = data.ctrl[:7] = [0, -.35, 0, -2.2, 0, 1.85, .78]
    data.qpos[7:9] = .04
    data.ctrl[7] = 255
    mujoco.mj_forward(model, data)
    data.qpos[:7] = data.ctrl[:7] = ctrl.joint_target(np.array([.45, 0, .279]), Rotation.from_euler("x", np.pi).as_matrix())
    for _ in range(120):
        ctrl.step()
    block = model.body("red_block").id
    start = data.xpos[block, 2]
    peak = 0.
    streak = best = 0
    rows = json.loads(Path(__file__).with_name("wall-panda-actions.json").read_text())
    rate = 1 / (15 * model.opt.timestep)
    for i, row in enumerate(rows):
        closure = float(np.clip(1 - data.qpos[7:9].mean() / .04, 0, 1))
        ctrl.command(row["position"], Rotation.from_euler("xyz", row["rotation_rpy"]).as_matrix(), row["gripper"], closure)
        for _ in range(round((i + 1) * rate) - round(i * rate)):
            ctrl.step()
        mujoco.mj_forward(model, data)
        lift = float(data.xpos[block, 2] - start)
        peak = max(peak, lift)
        streak = streak + 1 if lift >= .05 and block in ctrl.contacts() else 0
        best = max(best, streak)
        if on_step:
            on_step(model, data)
    return dict(steps=len(rows), peak_lift_m=peak, bilateral_hold_s=best / 15, success=best >= 8)


def animated_replay():
    import base64
    import io
    from PIL import Image

    frames = []
    renderer = None
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.455, .007, .229]
    camera.distance, camera.azimuth, camera.elevation = .56, 100, -14

    def capture(model, data):
        nonlocal renderer
        if renderer is None:
            renderer = mujoco.Renderer(model, height=270, width=480)
        renderer.update_scene(data, camera=camera)
        frames.append(Image.fromarray(renderer.render()))

    try:
        result = replay(capture)
    finally:
        if renderer:
            renderer.close()
    stream = io.BytesIO()
    frames[0].save(stream, format="WEBP", save_all=True, append_images=frames[1:], duration=67, loop=0)
    result["animation"] = "data:image/webp;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
    return result
