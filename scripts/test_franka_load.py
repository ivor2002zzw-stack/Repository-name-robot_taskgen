from isaacsim import SimulationApp

# 先用 GUI，方便你确认 Franka 是否真的加载出来。
simulation_app = SimulationApp({"headless": False})

import json
import time
from pathlib import Path

import numpy as np
from pxr import UsdGeom, Gf

import omni.usd
import omni.kit.viewport.utility
from omni.kit.viewport.utility import capture_viewport_to_file

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid


# Isaac Sim 5.1 推荐路径；如果版本差异导致失败，下面有 fallback。
try:
    from isaacsim.robot.manipulators.examples.franka import Franka
except Exception:
    from omni.isaac.franka import Franka


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
SCENE_CONFIG_PATH = PROJECT_DIR / "configs" / "generated_scene_config.json"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_IMAGE = OUTPUT_DIR / "franka_scene.png"


COLOR_MAP = {
    "red": np.array([1.0, 0.0, 0.0]),
    "blue": np.array([0.0, 0.0, 1.0]),
    "green": np.array([0.0, 1.0, 0.0]),
    "yellow": np.array([1.0, 1.0, 0.0]),
    "white": np.array([1.0, 1.0, 1.0]),
    "black": np.array([0.0, 0.0, 0.0]),
}


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def add_table(world: World, table_cfg: dict):
    return world.scene.add(
        FixedCuboid(
            prim_path="/World/table",
            name="table",
            position=np.array(table_cfg["center"], dtype=np.float32),
            scale=np.array(table_cfg["size"], dtype=np.float32),
            color=np.array([0.45, 0.30, 0.18]),
        )
    )


def add_cube(world: World, obj_cfg: dict):
    color = COLOR_MAP[obj_cfg["color"]]

    # 这里先用 FixedCuboid，避免方块因为物理抖动影响我们测试 Franka 加载。
    # 后面做 pick_place 时再改 DynamicCuboid。
    return world.scene.add(
        FixedCuboid(
            prim_path=f"/World/{obj_cfg['name']}",
            name=obj_cfg["name"],
            position=np.array(obj_cfg["position"], dtype=np.float32),
            scale=np.array(obj_cfg["size"], dtype=np.float32),
            color=color,
        )
    )


def pose_to_dict(obj):
    pos, quat = obj.get_world_pose()
    return {
        "position": np.asarray(pos).tolist(),
        "orientation_wxyz": np.asarray(quat).tolist(),
    }


def create_overview_camera(stage, prim_path="/World/OverviewCamera"):
    """
    创建一个俯视/斜视相机，用于截图看 Franka + table + cubes。
    USD Camera 默认看 local -Z。
    """
    cam = UsdGeom.Camera.Define(stage, prim_path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateFocusDistanceAttr(1.5)

    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()

    # 先用俯视相机，能看到桌面和机械臂位置关系。
    translate_op = xform.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(0.35, -0.35, 1.8))

    return prim_path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scene_cfg = load_json(SCENE_CONFIG_PATH)

    print("Loaded scene config:")
    print(json.dumps(scene_cfg, indent=2))

    print("Creating world...")
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    print("Adding table...")
    table = add_table(world, scene_cfg["table"])

    print("Adding cubes...")
    objects = {}
    for obj_cfg in scene_cfg["objects"]:
        obj = add_cube(world, obj_cfg)
        objects[obj_cfg["name"]] = obj

    print("Adding Franka...")
    # Franka 放在桌子前方，避免和桌子重叠。
    # 桌子中心在 [0.5, 0.0, 0.35]，Franka 放在 y=-0.65 附近。
    franka = world.scene.add(
        Franka(
            prim_path="/World/Franka",
            name="franka",
            position=np.array([0.0, -0.65, 0.0]),
        )
    )

    print("Resetting world...")
    world.reset()

    print("Stepping simulation...")
    for _ in range(120):
        world.step(render=True)

    print()
    print("Scene poses:")
    print("table:", pose_to_dict(table))
    for name, obj in objects.items():
        print(f"{name}:", pose_to_dict(obj))

    print()
    print("Franka loaded.")
    print("Franka world pose:", pose_to_dict(franka))

    try:
        joint_positions = franka.get_joint_positions()
        print("Franka joint positions:")
        print(joint_positions)
        print("Number of joints:", len(joint_positions))
    except Exception as exc:
        print("Warning: failed to read Franka joint positions.")
        print(exc)

    try:
        joint_velocities = franka.get_joint_velocities()
        print("Franka joint velocities:")
        print(joint_velocities)
    except Exception as exc:
        print("Warning: failed to read Franka joint velocities.")
        print(exc)

    print()
    print("Goal:")
    print(json.dumps(scene_cfg["goal"], indent=2))

    print("Capturing overview image...")
    stage = omni.usd.get_context().get_stage()
    camera_path = create_overview_camera(stage)

    viewport = omni.kit.viewport.utility.get_active_viewport()
    viewport.camera_path = camera_path

    for _ in range(120):
        world.step(render=True)

    capture_viewport_to_file(viewport, str(OUTPUT_IMAGE))

    for _ in range(120):
        world.step(render=True)
        time.sleep(0.01)

    if OUTPUT_IMAGE.exists():
        print(f"Saved overview image to: {OUTPUT_IMAGE}")
    else:
        print(f"Warning: image not found: {OUTPUT_IMAGE}")

    print("Closing Isaac Sim...")
    simulation_app.close()


if __name__ == "__main__":
    main()
