from isaacsim import SimulationApp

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


try:
    from isaacsim.robot.manipulators.examples.franka.controllers.rmpflow_controller import RMPFlowController
except Exception:
    from omni.isaac.franka.controllers.rmpflow_controller import RMPFlowController


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
SCENE_CONFIG_PATH = PROJECT_DIR / "configs" / "generated_scene_config.json"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_INIT = OUTPUT_DIR / "reach_init.png"
OUTPUT_ABOVE = OUTPUT_DIR / "reach_above_red_cube.png"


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

    print(f"Saved image: {output_path}")


def get_ee_pose(franka):
    """
    读取 Franka 末端执行器位姿。
    不同 Isaac Sim 版本 Franka API 略有差异，所以这里做一层兼容。
    """
    if hasattr(franka, "end_effector"):
        return franka.end_effector.get_world_pose()

    if hasattr(franka, "gripper") and hasattr(franka.gripper, "get_world_pose"):
        return franka.gripper.get_world_pose()

    raise RuntimeError("Cannot find Franka end effector pose API.")


def print_ee_pose(franka, label: str):
    try:
        pos, quat = get_ee_pose(franka)
        print()
        print("=" * 80)
        print(label)
        print("end_effector_position:", np.asarray(pos))
        print("end_effector_orientation_wxyz:", np.asarray(quat))
        return np.asarray(pos), np.asarray(quat)
    except Exception as exc:
        print()
        print("=" * 80)
        print(label)
        print("Warning: failed to read end-effector pose.")
        print(exc)
        return None, None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scene_cfg = load_json(SCENE_CONFIG_PATH)

    print("Creating world...")
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    print("Adding table and cubes...")
    add_table(world, scene_cfg["table"])

    objects = {}
    for obj_cfg in scene_cfg["objects"]:
        obj = add_cube(world, obj_cfg)
        objects[obj_cfg["name"]] = obj

    target_object_name = scene_cfg["goal"]["target_object"]
    target_obj_cfg = None
    for obj_cfg in scene_cfg["objects"]:
        if obj_cfg["name"] == target_object_name:
            target_obj_cfg = obj_cfg
            break

    if target_obj_cfg is None:
        raise RuntimeError(f"Target object not found: {target_object_name}")

    target_cube_pos = np.array(target_obj_cfg["position"], dtype=np.float32)

    # 目标：红色 cube 上方 25cm
    above_cube_pos = target_cube_pos.copy()
    above_cube_pos[2] += 0.25

    print("Target object:", target_object_name)
    print("Target cube position:", target_cube_pos)
    print("Above-cube target position:", above_cube_pos)

    print("Adding Franka...")
    franka = world.scene.add(
        Franka(
            prim_path="/World/Franka",
            name="franka",
            position=np.array([0.35, -0.65, 0.0]),
        )
    )

    print("Creating RMPFlow controller...")
    controller = RMPFlowController(
        name="rmpflow_controller",
        robot_articulation=franka,
    )

    print("Resetting world...")
    world.reset()
    controller.reset()

    for _ in range(120):
        world.step(render=True)

    print("Initial Franka joint positions:")
    print(franka.get_joint_positions())

    print_ee_pose(franka, "Initial end-effector pose")
    capture_image(world, OUTPUT_INIT)

    # 打开夹爪，避免末端靠近时夹爪闭合
    joints = franka.get_joint_positions().copy()
    joints[-2] = 0.04
    joints[-1] = 0.04
    franka.set_joint_positions(joints)

    for _ in range(60):
        world.step(render=True)

    # Franka 常见 top-down grasp orientation。
    # 这一步只是 reach-above，不接触物体。
    target_orientation = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    print()
    print("=" * 80)
    print("Moving end-effector above target cube...")
    print("target_position:", above_cube_pos)
    print("target_orientation_wxyz:", target_orientation)

    for step in range(600):
        actions = controller.forward(
            target_end_effector_position=above_cube_pos,
            target_end_effector_orientation=target_orientation,
        )
        franka.apply_action(actions)
        world.step(render=True)

        if step % 50 == 0:
            ee_pos, _ = print_ee_pose(franka, f"Step {step} EE pose")
            if ee_pos is not None:
                dist = np.linalg.norm(ee_pos - above_cube_pos)
                print("distance_to_target:", dist)

    print()
    print("Final Franka joint positions:")
    print(franka.get_joint_positions())

    final_ee_pos, _ = print_ee_pose(franka, "Final end-effector pose")
    if final_ee_pos is not None:
        dist = np.linalg.norm(final_ee_pos - above_cube_pos)
        print("Final distance to above-cube target:", dist)

    capture_image(world, OUTPUT_ABOVE)

    print()
    print("Done: reach above cube test finished.")
    print("Closing Isaac Sim...")
    simulation_app.close()


if __name__ == "__main__":
    main()
