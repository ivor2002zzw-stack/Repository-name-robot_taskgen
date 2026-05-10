from isaacsim import SimulationApp

print("Starting Isaac Sim app...")

simulation_app = SimulationApp({"headless": False})

print("Isaac Sim app started.")

import numpy as np

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid


def main():
    print("Creating world...")
    world = World(stage_units_in_meters=1.0)

    print("Adding ground plane...")
    world.scene.add_default_ground_plane()

    print("Adding red cube...")
    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/red_cube",
            name="red_cube",
            position=np.array([0.5, 0.0, 0.05]),
            scale=np.array([0.05, 0.05, 0.05]),
            color=np.array([1.0, 0.0, 0.0]),
        )
    )

    print("Resetting world...")
    world.reset()

    print("Stepping simulation...")
    for _ in range(120):
        world.step(render=True)

    position, orientation = cube.get_world_pose()

    print("Cube position:", position)
    print("Cube orientation:", orientation)

    print("Closing Isaac Sim...")
    simulation_app.close()


if __name__ == "__main__":
    main()
