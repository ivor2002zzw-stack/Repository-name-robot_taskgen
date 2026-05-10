from isaacsim import SimulationApp

print("Starting Isaac Sim app...")
simulation_app = SimulationApp({"headless": False})
print("Isaac Sim app started.")

import os
import numpy as np
from PIL import Image

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.sensors.camera import Camera


OUTPUT_DIR = "/home/ubuntu/fruit/projects/robot_taskgen/outputs"
OUTPUT_IMAGE = os.path.join(OUTPUT_DIR, "test_rgb.png")


def rotation_matrix_to_quat_wxyz(R):
    """Convert 3x3 rotation matrix to quaternion in wxyz format."""
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def look_at_quat(camera_pos, target_pos):
    """
    Make Isaac camera look at target.
    Camera local forward direction is -Z, local up is +Y.
    """
    camera_pos = np.asarray(camera_pos, dtype=np.float64)
    target_pos = np.asarray(target_pos, dtype=np.float64)

    forward = target_pos - camera_pos
    forward = forward / np.linalg.norm(forward)

    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)

    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)

    # columns are local X, local Y, local Z in world frame
    # local Z points backward, so use -forward
    R = np.column_stack([right, up, -forward])
    return rotation_matrix_to_quat_wxyz(R)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Creating world...")
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    cube_pos = np.array([0.5, 0.0, 0.05])

    print("Adding red cube...")
    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/red_cube",
            name="red_cube",
            position=cube_pos,
            scale=np.array([0.08, 0.08, 0.08]),
            color=np.array([1.0, 0.0, 0.0]),
        )
    )

    print("Adding camera...")
    camera_pos = np.array([0.9, -0.8, 0.55])
    target_pos = np.array([0.5, 0.0, 0.03])
    camera_quat = look_at_quat(camera_pos, target_pos)

    camera = Camera(
        prim_path="/World/front_camera",
        name="front_camera",
        position=camera_pos,
        orientation=camera_quat,
        frequency=20,
        resolution=(640, 480),
    )

    print("Resetting world...")
    world.reset()
    camera.initialize()

    print("Stepping simulation...")
    for _ in range(120):
        world.step(render=True)

    position, orientation = cube.get_world_pose()
    print("Cube position:", position)
    print("Cube orientation:", orientation)

    print("Capturing RGB...")
    rgb = camera.get_rgb()

    if rgb is None:
        raise RuntimeError("camera.get_rgb() returned None")

    rgb = np.asarray(rgb)
    if rgb.shape[-1] == 4:
        rgb = rgb[:, :, :3]

    image = Image.fromarray(rgb.astype(np.uint8))
    image.save(OUTPUT_IMAGE)

    print(f"Saved RGB image to: {OUTPUT_IMAGE}")

    input("Press Enter to close Isaac Sim...")

    print("Closing Isaac Sim...")
    simulation_app.close()


if __name__ == "__main__":
    main()
