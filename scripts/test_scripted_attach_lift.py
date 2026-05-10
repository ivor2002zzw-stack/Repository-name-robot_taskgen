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
from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid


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

OUTPUT_INIT = OUTPUT_DIR / "attach_lift_init.png"
OUTPUT_PREGRASP = OUTPUT_DIR / "attach_lift_pregrasp.png"
OUTPUT_ATTACHED = OUTPUT_DIR / "attach_lift_attached.png"
OUTPUT_LIFTED = OUTPUT_DIR / "attach_lift_result.png"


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


def add_object(world: World, obj_cfg: dict, dynamic: bool):
    color = COLOR_MAP[obj_cfg["color"]]
    cls = DynamicCuboid if dynamic else FixedCuboid

    return world.scene.add(
        cls(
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
    if hasattr(franka, "end_effector"):
        return franka.end_effector.get_world_pose()

    if hasattr(franka, "gripper") and hasattr(franka.gripper, "get_world_pose"):
        return franka.gripper.get_world_pose()

    raise RuntimeError("Cannot find Franka end effector pose API.")


def get_position(obj):
    pos, _ = obj.get_world_pose()
    return np.asarray(pos, dtype=np.float32)


def set_object_position(obj, position):
    # 保留原 orientation
    _, quat = obj.get_world_pose()
    obj.set_world_pose(
        position=np.asarray(position, dtype=np.float32),
        orientation=quat,
    )


def print_pose(obj, label: str):
    pos, quat = obj.get_world_pose()
    print()
    print("=" * 80)
    print(label)
    print("position:", np.asarray(pos))
    print("orientation_wxyz:", np.asarray(quat))
    return np.asarray(pos), np.asarray(quat)


def set_gripper(franka, value: float):
    joints = franka.get_joint_positions().copy()
    joints[-2] = value
    joints[-1] = value
    franka.set_joint_positions(joints)


def move_ee_to(world, franka, controller, target_pos, target_orientation, steps=300, label="move"):
    print()
    print("=" * 80)
    print(label)
    print("target_pos:", np.asarray(target_pos))
    print("target_orientation:", np.asarray(target_orientation))

    for step in range(steps):
        actions = controller.forward(
            target_end_effector_position=np.asarray(target_pos, dtype=np.float32),
            target_end_effector_orientation=np.asarray(target_orientation, dtype=np.float32),
        )
        franka.apply_action(actions)
        world.step(render=True)

        if step % 100 == 0:
            ee_pos, _ = get_ee_pose(franka)
            dist = np.linalg.norm(np.asarray(ee_pos) - np.asarray(target_pos))
            print(f"step={step}, ee_pos={np.asarray(ee_pos)}, dist={dist:.4f}")

    ee_pos, ee_quat = get_ee_pose(franka)
    dist = np.linalg.norm(np.asarray(ee_pos) - np.asarray(target_pos))
    print("final_ee_pos:", np.asarray(ee_pos))
    print("final_distance:", dist)
    return np.asarray(ee_pos), np.asarray(ee_quat), dist


def step_with_attachment(world, franka, attached_obj, ee_to_obj_offset, steps=1):
    """
    scripted attachment:
    每个仿真 step 后，把物体位置更新为 EE 位置 + 固定 offset。
    这样模拟“物体被夹爪抓住并跟随运动”。
    """
    for _ in range(steps):
        world.step(render=True)
        ee_pos, _ = get_ee_pose(franka)
        new_obj_pos = np.asarray(ee_pos, dtype=np.float32) + ee_to_obj_offset
        set_object_position(attached_obj, new_obj_pos)


def move_ee_to_with_attachment(
    world,
    franka,
    controller,
    target_pos,
    target_orientation,
    attached_obj,
    ee_to_obj_offset,
    steps=300,
    label="move_with_attachment",
):
    print()
    print("=" * 80)
    print(label)
    print("target_pos:", np.asarray(target_pos))
    print("target_orientation:", np.asarray(target_orientation))

    for step in range(steps):
        actions = controller.forward(
            target_end_effector_position=np.asarray(target_pos, dtype=np.float32),
            target_end_effector_orientation=np.asarray(target_orientation, dtype=np.float32),
        )
        franka.apply_action(actions)
        step_with_attachment(world, franka, attached_obj, ee_to_obj_offset, steps=1)

        if step % 100 == 0:
            ee_pos, _ = get_ee_pose(franka)
            obj_pos = get_position(attached_obj)
            dist = np.linalg.norm(np.asarray(ee_pos) - np.asarray(target_pos))
            print(f"step={step}, ee_pos={np.asarray(ee_pos)}, obj_pos={obj_pos}, dist={dist:.4f}")

    ee_pos, ee_quat = get_ee_pose(franka)
    dist = np.linalg.norm(np.asarray(ee_pos) - np.asarray(target_pos))
    print("final_ee_pos:", np.asarray(ee_pos))
    print("final_distance:", dist)
    return np.asarray(ee_pos), np.asarray(ee_quat), dist


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scene_cfg = load_json(SCENE_CONFIG_PATH)

    target_object_name = scene_cfg["goal"]["target_object"]
    target_obj_cfg = None

    for obj_cfg in scene_cfg["objects"]:
        if obj_cfg["name"] == target_object_name:
            target_obj_cfg = obj_cfg
            break

    if target_obj_cfg is None:
        raise RuntimeError(f"Target object not found: {target_object_name}")

    print("Target object:", target_object_name)
    print("Target object config:", json.dumps(target_obj_cfg, indent=2))

    print("Creating world...")
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    print("Adding table...")
    add_table(world, scene_cfg["table"])

    print("Adding objects...")
    objects = {}
    for obj_cfg in scene_cfg["objects"]:
        is_target = obj_cfg["name"] == target_object_name
        obj = add_object(world, obj_cfg, dynamic=is_target)
        objects[obj_cfg["name"]] = obj
        print(f"Added {obj_cfg['name']} dynamic={is_target}")

    target_cube = objects[target_object_name]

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

    for _ in range(180):
        world.step(render=True)

    print("Opening gripper...")
    set_gripper(franka, 0.04)
    for _ in range(60):
        world.step(render=True)

    cube_start_pos, _ = print_pose(target_cube, "Target cube pose at start")
    ee_start_pos, _ = get_ee_pose(franka)
    print("Initial EE position:", np.asarray(ee_start_pos))
    print("Initial Franka joints:", franka.get_joint_positions())
    capture_image(world, OUTPUT_INIT)

    cube_pos = get_position(target_cube)

    # 根据前面 reach / lift 测试得到的经验：
    # RMPFlow 对这个场景有一点系统偏差，所以保留 y 方向 offset。
    grasp_xy_offset = np.array([0.0, -0.04, 0.0], dtype=np.float32)

    above_pick = np.array([
        cube_pos[0],
        cube_pos[1],
        cube_pos[2] + 0.25,
    ], dtype=np.float32) + grasp_xy_offset

    pregrasp = np.array([
        cube_pos[0],
        cube_pos[1],
        cube_pos[2] + 0.06,
    ], dtype=np.float32) + grasp_xy_offset

    lifted = np.array([
        cube_pos[0],
        cube_pos[1],
        cube_pos[2] + 0.32,
    ], dtype=np.float32) + grasp_xy_offset

    target_orientation = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    # 1. Move above pick
    move_ee_to(
        world,
        franka,
        controller,
        above_pick,
        target_orientation,
        steps=600,
        label="Move to above_pick",
    )

    # 2. Move to pregrasp
    ee_pos, _, pregrasp_dist = move_ee_to(
        world,
        franka,
        controller,
        pregrasp,
        target_orientation,
        steps=600,
        label="Move to pregrasp",
    )
    capture_image(world, OUTPUT_PREGRASP)

    # 3. Close gripper
    print()
    print("=" * 80)
    print("Closing gripper...")
    set_gripper(franka, 0.0)

    for _ in range(120):
        world.step(render=True)

    print("Gripper joints after closing:", franka.get_joint_positions()[-2:])

    cube_after_close_pos, _ = print_pose(target_cube, "Target cube pose after close_gripper")
    ee_after_close_pos, _ = get_ee_pose(franka)

    ee_cube_dist = np.linalg.norm(np.asarray(ee_after_close_pos) - np.asarray(cube_after_close_pos))
    print("EE to cube distance after close:", ee_cube_dist)

    # 4. Scripted attach decision
    attach_threshold = 0.09
    attached = ee_cube_dist < attach_threshold

    print()
    print("=" * 80)
    print("Scripted attach decision")
    print("attach_threshold:", attach_threshold)
    print("ee_cube_dist:", ee_cube_dist)
    print("attached:", attached)

    if not attached:
        print("FAILURE: EE is not close enough to cube. Not attaching.")
        capture_image(world, OUTPUT_ATTACHED)

        print("Closing Isaac Sim...")
        simulation_app.close()
        return

    # 保存 EE 到物体的相对偏移。后续物体跟随 EE。
    ee_to_obj_offset = np.asarray(cube_after_close_pos, dtype=np.float32) - np.asarray(ee_after_close_pos, dtype=np.float32)
    print("ee_to_obj_offset:", ee_to_obj_offset)

    capture_image(world, OUTPUT_ATTACHED)

    # 5. Lift with attachment
    move_ee_to_with_attachment(
        world,
        franka,
        controller,
        lifted,
        target_orientation,
        target_cube,
        ee_to_obj_offset,
        steps=500,
        label="Lift with scripted attachment",
    )

    # 额外稳定几步，保持 attachment
    step_with_attachment(world, franka, target_cube, ee_to_obj_offset, steps=120)

    cube_final_pos, _ = print_pose(target_cube, "Target cube pose after scripted lift")
    capture_image(world, OUTPUT_LIFTED)

    z_delta = float(cube_final_pos[2] - cube_start_pos[2])

    print()
    print("=" * 80)
    print("Scripted attach lift result")
    print("cube_start_z:", float(cube_start_pos[2]))
    print("cube_final_z:", float(cube_final_pos[2]))
    print("z_delta:", z_delta)

    if z_delta > 0.05:
        print("SUCCESS: scripted attach lift worked.")
    else:
        print("FAILURE: cube was not lifted enough.")

    print()
    print("Done: scripted attach lift test finished.")
    print("Closing Isaac Sim...")
    simulation_app.close()


if __name__ == "__main__":
    main()
