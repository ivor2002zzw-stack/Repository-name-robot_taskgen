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


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
SCENE_CONFIG_PATH = PROJECT_DIR / "configs" / "generated_scene_config.json"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_INIT = OUTPUT_DIR / "gripper_init.png"
OUTPUT_OPEN = OUTPUT_DIR / "gripper_open.png"
OUTPUT_CLOSE = OUTPUT_DIR / "gripper_close.png"
OUTPUT_REOPEN = OUTPUT_DIR / "gripper_reopen.png"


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


def print_gripper_state(franka, label: str):
    joint_positions = franka.get_joint_positions()
    print()
    print("=" * 80)
    print(label)
    print("all joint positions:")
    print(joint_positions)
    print("gripper finger joints:", joint_positions[-2:])
    return joint_positions


def set_gripper(franka, left: float, right: float):
    joints = franka.get_joint_positions().copy()
    joints[-2] = left
    joints[-1] = right
    franka.set_joint_positions(joints)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scene_cfg = load_json(SCENE_CONFIG_PATH)

    print("Creating world...")
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    print("Adding table and cubes...")
    add_table(world, scene_cfg["table"])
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

    print_gripper_state(franka, "Initial gripper state")
    capture_image(world, OUTPUT_INIT)

    print("Opening gripper...")
    set_gripper(franka, 0.04, 0.04)
    for _ in range(120):
        world.step(render=True)
    print_gripper_state(franka, "After opening gripper")
    capture_image(world, OUTPUT_OPEN)

    print("Closing gripper...")
    set_gripper(franka, 0.0, 0.0)
    for _ in range(120):
        world.step(render=True)
    print_gripper_state(franka, "After closing gripper")
    capture_image(world, OUTPUT_CLOSE)

    print("Re-opening gripper...")
    set_gripper(franka, 0.04, 0.04)
    for _ in range(120):
        world.step(render=True)
    print_gripper_state(franka, "After re-opening gripper")
    capture_image(world, OUTPUT_REOPEN)

    print()
    print("Done: gripper open/close test finished.")
    print("Closing Isaac Sim...")
    simulation_app.close()


if __name__ == "__main__":
    main()
