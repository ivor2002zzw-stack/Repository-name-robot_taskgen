from isaacsim import SimulationApp

print("Starting Isaac Sim app...")
simulation_app = SimulationApp({"headless": False})
print("Isaac Sim app started.")

import os
import json
import numpy as np
from PIL import Image

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid
from isaacsim.sensors.camera import Camera


PROJECT_DIR = "/home/ubuntu/fruit/projects/robot_taskgen"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
OUTPUT_IMAGE = os.path.join(OUTPUT_DIR, "tabletop_rgb.png")
OUTPUT_SCENE = os.path.join(OUTPUT_DIR, "tabletop_scene_config.json")


def save_rgb(camera, path):
    rgb = camera.get_rgb()
    if rgb is None:
        raise RuntimeError("camera.get_rgb() returned None")

    rgb = np.asarray(rgb)
    if rgb.shape[-1] == 4:
        rgb = rgb[:, :, :3]

    Image.fromarray(rgb.astype(np.uint8)).save(path)


def pose_to_dict(obj):
    pos, quat = obj.get_world_pose()
    return {
        "position": np.asarray(pos).tolist(),
        "orientation_wxyz": np.asarray(quat).tolist(),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    table_center = np.array([0.5, 0.0, 0.35])
    table_size = np.array([0.8, 0.6, 0.05])
    table_height = table_center[2] + table_size[2] / 2.0

    cube_size = 0.08
    cube_z = table_height + cube_size / 2.0

    red_cube_pos = np.array([0.40, -0.10, cube_z])
    blue_cube_pos = np.array([0.60, 0.12, cube_z])
    target_position = np.array([0.68, 0.20, cube_z])

    # 俯视相机：放在桌子正上方，默认朝 -Z 看
    camera_pos = np.array([0.5, 0.0, 1.25])
    camera_quat = np.array([0.7071068, 0.0, 0.7071068, 0.0])

    print("Creating world...")
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    print("Adding table...")
    table = world.scene.add(
        FixedCuboid(
            prim_path="/World/table",
            name="table",
            position=table_center,
            scale=table_size,
            color=np.array([0.45, 0.30, 0.18]),
        )
    )

    print("Adding cubes...")
    red_cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/red_cube",
            name="red_cube",
            position=red_cube_pos,
            scale=np.array([cube_size, cube_size, cube_size]),
            color=np.array([1.0, 0.0, 0.0]),
        )
    )

    blue_cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/blue_cube",
            name="blue_cube",
            position=blue_cube_pos,
            scale=np.array([cube_size, cube_size, cube_size]),
            color=np.array([0.0, 0.0, 1.0]),
        )
    )

    print("Adding top-down camera...")
    camera = Camera(
        prim_path="/World/top_down_camera",
        name="top_down_camera",
        position=camera_pos,
        orientation=camera_quat,
        frequency=20,
        resolution=(640, 480),
    )

    scene_config = {
        "task_id": "debug_tabletop_0001",
        "instruction": "pick the red cube and place it on the right side of the table",
        "seed": 0,
        "table": {
            "center": table_center.tolist(),
            "size": table_size.tolist(),
            "height": float(table_height),
        },
        "objects": [
            {
                "name": "red_cube",
                "type": "cube",
                "color": "red",
                "size": [cube_size, cube_size, cube_size],
                "position": red_cube_pos.tolist(),
            },
            {
                "name": "blue_cube",
                "type": "cube",
                "color": "blue",
                "size": [cube_size, cube_size, cube_size],
                "position": blue_cube_pos.tolist(),
            },
        ],
        "goal": {
            "target_object": "red_cube",
            "target_region": "right_side",
            "target_position": target_position.tolist(),
        },
        "camera": {
            "name": "top_down_camera",
            "position": camera_pos.tolist(),
            "orientation_wxyz": camera_quat.tolist(),
            "resolution": [640, 480],
        },
    }

    with open(OUTPUT_SCENE, "w", encoding="utf-8") as f:
        json.dump(scene_config, f, indent=2)

    print(f"Saved scene config to: {OUTPUT_SCENE}")

    print("Resetting world...")
    world.reset()
    camera.initialize()

    print("Stepping simulation...")
    for _ in range(180):
        world.step(render=True)

    print("Table pose:", pose_to_dict(table))
    print("Red cube pose:", pose_to_dict(red_cube))
    print("Blue cube pose:", pose_to_dict(blue_cube))

    print("Capturing RGB...")
    save_rgb(camera, OUTPUT_IMAGE)
    print(f"Saved RGB image to: {OUTPUT_IMAGE}")

    print("Waiting 2 seconds before closing...")
    for _ in range(40):
        world.step(render=True)

    print("Closing Isaac Sim...")
    simulation_app.close()


if __name__ == "__main__":
    main()
