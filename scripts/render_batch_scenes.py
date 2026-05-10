from isaacsim import SimulationApp

# 先用 GUI 模式配合 viewport capture。
simulation_app = SimulationApp({"headless": False})

import argparse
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


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
DEFAULT_SCENE_DIR = PROJECT_DIR / "configs" / "generated_scenes"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "rendered_scenes"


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


def create_top_down_usd_camera(stage, prim_path="/World/TopDownCamera"):
    """
    创建一个俯视 USD Camera。
    USD Camera 默认沿 local -Z 看，放在桌面上方即可俯视。
    """
    cam = UsdGeom.Camera.Define(stage, prim_path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateFocusDistanceAttr(1.0)

    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()

    translate_op = xform.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(0.5, 0.0, 1.5))

    return prim_path


def pose_to_dict(obj):
    pos, quat = obj.get_world_pose()
    return {
        "position": np.asarray(pos).tolist(),
        "orientation_wxyz": np.asarray(quat).tolist(),
    }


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


def set_cube_pose(cube, obj_cfg: dict):
    cube.set_world_pose(position=np.array(obj_cfg["position"], dtype=np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=str, default=str(DEFAULT_SCENE_DIR))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--max_scenes", type=int, default=None)
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_paths = sorted(scene_dir.glob("scene_*.json"))
    if not scene_paths:
        raise FileNotFoundError(f"No scene_*.json files found in {scene_dir}")

    if args.max_scenes is not None:
        scene_paths = scene_paths[: args.max_scenes]

    print(f"Found {len(scene_paths)} scene configs.")
    print(f"Scene dir: {scene_dir}")
    print(f"Output dir: {output_dir}")

    # 用第一张 scene 初始化对象。后续只改位置，不重复 add。
    first_scene = load_json(scene_paths[0])

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    table = add_table(world, first_scene["table"])

    objects = {}
    for obj_cfg in first_scene["objects"]:
        objects[obj_cfg["name"]] = add_cube(world, obj_cfg)

    world.reset()

    stage = omni.usd.get_context().get_stage()
    camera_path = create_top_down_usd_camera(stage)

    viewport = omni.kit.viewport.utility.get_active_viewport()
    viewport.camera_path = camera_path

    for _ in range(120):
        world.step(render=True)

    for i, scene_path in enumerate(scene_paths):
        scene_cfg = load_json(scene_path)
        output_path = output_dir / f"{scene_path.stem}.png"

        print()
        print("=" * 80)
        print(f"[{i}] Rendering scene: {scene_path}")
        print(f"Output image: {output_path}")

        # 更新 cube 位置
        for obj_cfg in scene_cfg["objects"]:
            name = obj_cfg["name"]
            if name not in objects:
                raise KeyError(f"Object {name} not found in initialized objects.")
            set_cube_pose(objects[name], obj_cfg)

        # 跑几步刷新画面
        for _ in range(60):
            world.step(render=True)

        print("Object poses:")
        print("table:", pose_to_dict(table))
        for name, obj in objects.items():
            print(f"{name}:", pose_to_dict(obj))

        print("Goal:")
        print(json.dumps(scene_cfg["goal"], indent=2))

        print("Capturing viewport...")
        capture_viewport_to_file(viewport, str(output_path))

        # 等待写盘
        for _ in range(90):
            world.step(render=True)
            time.sleep(0.01)

        if output_path.exists():
            print(f"[OK] Saved: {output_path}")
        else:
            raise RuntimeError(f"Failed to save output image: {output_path}")

    print()
    print("Batch render finished.")
    print(f"Rendered {len(scene_paths)} scenes.")
    print(f"Output directory: {output_dir}")

    simulation_app.close()


if __name__ == "__main__":
    main()
