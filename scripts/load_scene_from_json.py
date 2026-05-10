from isaacsim import SimulationApp

# 先用 GUI 模式，因为我们现在依赖 viewport 截图。
# 后面真正批量采集时再改 headless。
simulation_app = SimulationApp({"headless": False})

import os
import json
import time
import numpy as np

from pxr import UsdGeom, Gf
import omni.usd
import omni.kit.viewport.utility
from omni.kit.viewport.utility import capture_viewport_to_file

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid


PROJECT_DIR = "/home/ubuntu/fruit/projects/robot_taskgen"
CONFIG_PATH = os.path.join(PROJECT_DIR, "configs", "generated_scene_config.json")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")


COLOR_MAP = {
    "red": np.array([1.0, 0.0, 0.0]),
    "blue": np.array([0.0, 0.0, 1.0]),
    "green": np.array([0.0, 1.0, 0.0]),
    "yellow": np.array([1.0, 1.0, 0.0]),
    "white": np.array([1.0, 1.0, 1.0]),
    "black": np.array([0.0, 0.0, 0.0]),
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pose_to_dict(obj):
    pos, quat = obj.get_world_pose()
    return {
        "position": np.asarray(pos).tolist(),
        "orientation_wxyz": np.asarray(quat).tolist(),
    }


def create_top_down_usd_camera(stage, prim_path="/World/TopDownCamera"):
    """
    创建一个俯视 USD Camera。
    USD Camera 默认沿 local -Z 方向看。
    这里放到桌面上方，用 identity rotation，即向下看。
    """
    cam = UsdGeom.Camera.Define(stage, prim_path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateFocusDistanceAttr(1.0)

    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()

    translate_op = xform.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(0.5, 0.0, 1.5))

    return prim_path


def add_table(world, table_cfg):
    center = np.array(table_cfg["center"], dtype=np.float32)
    size = np.array(table_cfg["size"], dtype=np.float32)

    table = world.scene.add(
        FixedCuboid(
            prim_path="/World/table",
            name="table",
            position=center,
            scale=size,
            color=np.array([0.45, 0.30, 0.18]),
        )
    )

    return table


def add_object(world, obj_cfg):
    name = obj_cfg["name"]
    color_name = obj_cfg.get("color", "white")

    if obj_cfg["type"] != "cube":
        raise ValueError(f"Unsupported object type: {obj_cfg['type']}")

    color = COLOR_MAP.get(color_name)
    if color is None:
        raise ValueError(f"Unsupported color: {color_name}")

    obj = world.scene.add(
        DynamicCuboid(
            prim_path=f"/World/{name}",
            name=name,
            position=np.array(obj_cfg["position"], dtype=np.float32),
            scale=np.array(obj_cfg["size"], dtype=np.float32),
            color=color,
        )
    )

    return obj


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    scene_cfg = load_json(CONFIG_PATH)

    print("Loaded scene config:")
    print(json.dumps(scene_cfg, indent=2))

    output_image = scene_cfg.get("camera", {}).get("output_image", "outputs/viewport_tabletop.png")
    output_image = os.path.join(PROJECT_DIR, output_image)

    print("Creating Isaac Sim world...")
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    print("Adding table from JSON...")
    table = add_table(world, scene_cfg["table"])

    print("Adding objects from JSON...")
    objects = {}
    for obj_cfg in scene_cfg["objects"]:
        obj = add_object(world, obj_cfg)
        objects[obj_cfg["name"]] = obj

    print("Resetting world...")
    world.reset()

    print("Stepping simulation...")
    for _ in range(120):
        world.step(render=True)

    print("Scene object poses:")
    print("table:", pose_to_dict(table))
    for name, obj in objects.items():
        print(f"{name}:", pose_to_dict(obj))

    print("Goal:")
    print(json.dumps(scene_cfg["goal"], indent=2))

    print("Setting viewport camera...")
    stage = omni.usd.get_context().get_stage()
    camera_path = create_top_down_usd_camera(stage)

    viewport = omni.kit.viewport.utility.get_active_viewport()
    viewport.camera_path = camera_path

    for _ in range(120):
        world.step(render=True)

    print(f"Capturing viewport to: {output_image}")
    capture_viewport_to_file(viewport, output_image)

    # 等待截图写入磁盘
    for _ in range(120):
        world.step(render=True)
        time.sleep(0.01)

    if os.path.exists(output_image):
        print(f"Saved viewport image to: {output_image}")
    else:
        print(f"Warning: output image not found: {output_image}")

    print("Closing Isaac Sim...")
    simulation_app.close()


if __name__ == "__main__":
    main()
