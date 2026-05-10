from isaacsim import SimulationApp

# 先用 GUI，方便看 Franka 是否动起来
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


try:
    from isaacsim.robot.manipulators.examples.franka import Franka
except Exception:
    from omni.isaac.franka import Franka


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
SCENE_CONFIG_PATH = PROJECT_DIR / "configs" / "generated_scene_config.json"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_IMAGE_BEFORE = OUTPUT_DIR / "franka_joint_before.png"
OUTPUT_IMAGE_AFTER = OUTPUT_DIR / "franka_joint_after.png"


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

    return world.scene.add(
        FixedCuboid(
            prim_path=f"/World/{obj_cfg['name']}",
            name=obj_cfg["name"],
            position=np.array(obj_cfg["position"], dtype=np.float32),
            scale=np.array(obj_cfg["size"], dtype=np.float32),
            color=color,
        )
    )


def create_overview_camera(stage, prim_path="/World/OverviewCamera"):
    """
    俯视相机，用于保存预览图。
    """
    cam = UsdGeom.Camera.Define(stage, prim_path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateFocusDistanceAttr(1.5)

    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()

    translate_op = xform.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(0.35, -0.35, 1.8))

    return prim_path


def capture_image(world: World, output_path: Path):
    stage = omni.usd.get_context().get_stage()

    camera_path = "/World/OverviewCamera"
    if not stage.GetPrimAtPath(camera_path).IsValid():
        create_overview_camera(stage, camera_path)

    viewport = omni.kit.viewport.utility.get_active_viewport()
    viewport.camera_path = camera_path

    for _ in range(60):
        world.step(render=True)

    capture_viewport_to_file(viewport, str(output_path))

    for _ in range(90):
        world.step(render=True)
        time.sleep(0.01)

    if output_path.exists():
        print(f"Saved image: {output_path}")
    else:
        print(f"Warning: image not found: {output_path}")


def print_joint_state(franka, title: str):
    print()
    print("=" * 80)
    print(title)

    joint_positions = franka.get_joint_positions()
    joint_velocities = franka.get_joint_velocities()

    print("joint_positions:")
    print(joint_positions)
    print("joint_velocities:")
    print(joint_velocities)
    print("num_joints:", len(joint_positions))

    return joint_positions, joint_velocities


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scene_cfg = load_json(SCENE_CONFIG_PATH)

    print("Creating world...")
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    print("Adding table...")
    table = add_table(world, scene_cfg["table"])

    print("Adding cubes...")
    for obj_cfg in scene_cfg["objects"]:
        add_cube(world, obj_cfg)

    print("Adding Franka...")
    franka = world.scene.add(
        Franka(
            prim_path="/World/Franka",
            name="franka",
            position=np.array([0.0, -0.65, 0.0]),
        )
    )

    print("Resetting world...")
    world.reset()

    for _ in range(120):
        world.step(render=True)

    before_pos, _ = print_joint_state(franka, "Before joint control")
    capture_image(world, OUTPUT_IMAGE_BEFORE)

    # ------------------------------------------------------------------
    # Ready pose
    # ------------------------------------------------------------------
    # Franka 通常有 9 个 joint:
    # 0-6: arm joints
    # 7-8: gripper finger joints
    #
    # 这里先设置一个比较常见的准备姿态：
    # - 机械臂抬起
    # - 夹爪打开
    #
    # 注意：这不是抓取姿态，只是验证 joint control。
    # ------------------------------------------------------------------
    target_joint_positions = np.array([
        0.0,     # panda_joint1
        -0.6,    # panda_joint2
        0.0,     # panda_joint3
        -2.2,    # panda_joint4
        0.0,     # panda_joint5
        2.0,     # panda_joint6
        0.8,     # panda_joint7
        0.04,    # left finger
        0.04,    # right finger
    ], dtype=np.float32)

    print()
    print("=" * 80)
    print("Target joint positions:")
    print(target_joint_positions)

    print("Applying joint targets...")

    # 直接设置 articulation 的 joint positions。
    # 这不是最终 low-level action 方式，但适合第一步验证控制链路。
    franka.set_joint_positions(target_joint_positions)

    for _ in range(180):
        world.step(render=True)

    after_pos, _ = print_joint_state(franka, "After joint control")
    capture_image(world, OUTPUT_IMAGE_AFTER)

    print()
    print("=" * 80)
    print("Joint delta:")
    print(after_pos - before_pos)

    print()
    print("Done: Franka joint control test finished.")
    print("Closing Isaac Sim...")
    simulation_app.close()


if __name__ == "__main__":
    main()
