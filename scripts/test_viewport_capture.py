from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import os
import time
import numpy as np

from pxr import UsdGeom, Gf
import omni.usd
import omni.kit.viewport.utility
from omni.kit.viewport.utility import capture_viewport_to_file

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid


PROJECT_DIR = "/home/ubuntu/fruit/projects/robot_taskgen"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
OUTPUT_IMAGE = os.path.join(OUTPUT_DIR, "viewport_tabletop.png")


def create_top_down_usd_camera(stage, prim_path="/World/TopDownCamera"):
    """
    Create a USD camera above the table.
    USD Camera looks along local -Z by default.
    With identity rotation and z > table height, it looks downward.
    """
    cam = UsdGeom.Camera.Define(stage, prim_path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateFocusDistanceAttr(1.0)

    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()

    translate_op = xform.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(0.5, 0.0, 1.5))

    return prim_path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    table_center = np.array([0.5, 0.0, 0.35])
    table_size = np.array([0.8, 0.6, 0.05])
    table_height = table_center[2] + table_size[2] / 2.0

    cube_size = 0.08
    cube_z = table_height + cube_size / 2.0

    table = world.scene.add(
        FixedCuboid(
            prim_path="/World/table",
            name="table",
            position=table_center,
            scale=table_size,
            color=np.array([0.45, 0.30, 0.18]),
        )
    )

    red_cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/red_cube",
            name="red_cube",
            position=np.array([0.40, -0.10, cube_z]),
            scale=np.array([cube_size, cube_size, cube_size]),
            color=np.array([1.0, 0.0, 0.0]),
        )
    )

    blue_cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/blue_cube",
            name="blue_cube",
            position=np.array([0.60, 0.12, cube_z]),
            scale=np.array([cube_size, cube_size, cube_size]),
            color=np.array([0.0, 0.0, 1.0]),
        )
    )

    world.reset()

    for _ in range(120):
        world.step(render=True)

    print("Table pose:", table.get_world_pose())
    print("Red cube pose:", red_cube.get_world_pose())
    print("Blue cube pose:", blue_cube.get_world_pose())

    stage = omni.usd.get_context().get_stage()
    camera_path = create_top_down_usd_camera(stage)

    viewport = omni.kit.viewport.utility.get_active_viewport()
    viewport.camera_path = camera_path

    for _ in range(120):
        world.step(render=True)

    print(f"Capturing viewport to: {OUTPUT_IMAGE}")
    capture_viewport_to_file(viewport, OUTPUT_IMAGE)

    # wait for capture to flush to disk
    for _ in range(120):
        world.step(render=True)
        time.sleep(0.01)

    print(f"Saved viewport image to: {OUTPUT_IMAGE}")

    simulation_app.close()


if __name__ == "__main__":
    main()
