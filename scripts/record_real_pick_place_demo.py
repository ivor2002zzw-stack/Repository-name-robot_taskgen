import os
import sys

from isaacsim import SimulationApp

CAPTURE_DEBUG_IMAGES_BOOT = os.environ.get("REAL_GRASP_CAPTURE_IMAGES", "0") == "1"
simulation_app = SimulationApp({"headless": not CAPTURE_DEBUG_IMAGES_BOOT})

import json
import time
import traceback
from pathlib import Path

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

import numpy as np
from pxr import UsdGeom, UsdShade, Gf

import omni.usd
import omni.kit.viewport.utility
from omni.kit.viewport.utility import capture_viewport_to_file

from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid

try:
    from isaacsim.core.api.materials import PhysicsMaterial
except Exception:
    PhysicsMaterial = None


try:
    from isaacsim.robot.manipulators.examples.franka import Franka
except Exception:
    from omni.isaac.franka import Franka


try:
    from isaacsim.robot.manipulators.examples.franka.controllers.rmpflow_controller import RMPFlowController
except Exception:
    from omni.isaac.franka.controllers.rmpflow_controller import RMPFlowController


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
SCENE_CONFIG_PATH = Path(os.environ.get("SCENE_CONFIG_PATH", str(PROJECT_DIR / "configs" / "generated_scene_config.json")))
if not SCENE_CONFIG_PATH.is_absolute():
    SCENE_CONFIG_PATH = PROJECT_DIR / SCENE_CONFIG_PATH
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_INIT = OUTPUT_DIR / "pick_place_init.png"
OUTPUT_ABOVE = OUTPUT_DIR / "pick_place_above_pick.png"
OUTPUT_GRASP = OUTPUT_DIR / "pick_place_grasp_pose.png"
OUTPUT_CLOSED = OUTPUT_DIR / "pick_place_grasp_closed.png"
OUTPUT_LIFTED = OUTPUT_DIR / "pick_place_grasped.png"
OUTPUT_ABOVE_TARGET = OUTPUT_DIR / "pick_place_above_target.png"
OUTPUT_PLACE_POSE = OUTPUT_DIR / "pick_place_pose.png"
OUTPUT_RELEASED = OUTPUT_DIR / "pick_place_released.png"
OUTPUT_RESULT = OUTPUT_DIR / "pick_place_result.png"
OUTPUT_CANDIDATE_SUMMARY = OUTPUT_DIR / "real_pick_place_candidate_summary.json"
OUTPUT_SUMMARY = OUTPUT_DIR / "real_pick_place_summary.json"

SUCCESS_Z_DELTA = 0.05
DEFAULT_MAX_CANDIDATES = 8
PLACE_XY_THRESHOLD = float(os.environ.get("REAL_PICK_PLACE_THRESHOLD", "0.06"))
CAPTURE_DEBUG_IMAGES = os.environ.get("REAL_GRASP_CAPTURE_IMAGES", "0") == "1"


# -----------------------------------------------------------------------------
# Demo recorder additions.
# This file is generated from test_real_pick_place.py and keeps the real physical
# grasp / pick-place primitive unchanged.
# -----------------------------------------------------------------------------
DEMO_OUTPUT_ROOT = PROJECT_DIR / os.environ.get("DEMO_OUTPUT_ROOT", "outputs/demos")
DEMO_ID_ENV = os.environ.get("DEMO_ID")
DEMO_RECORD_EVERY_N_STEPS = max(1, int(os.environ.get("DEMO_RECORD_EVERY_N_STEPS", "1")))
OUTPUT_DEMO_SUMMARY = OUTPUT_DIR / "real_pick_place_demo_summary.json"

RECORDER = None
CURRENT_PHASE = "reset"
CURRENT_TARGET_EE_POSITION = None
CURRENT_TARGET_EE_ORIENTATION = None
CURRENT_GRIPPER_TARGET = None
CURRENT_CANDIDATE_ID = None


def _jsonable(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _next_demo_dir(root: Path, demo_id=None):
    root.mkdir(parents=True, exist_ok=True)
    if demo_id is None:
        nums = []
        for p in root.glob("demo_*"):
            try:
                nums.append(int(p.name.split("_")[-1]))
            except Exception:
                pass
        demo_id = f"demo_{(max(nums) + 1) if nums else 0:06d}"
    out_dir = root / demo_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "frames").mkdir(exist_ok=True)
    return demo_id, out_dir


def _phase_from_label(label: str):
    s = str(label).lower()
    if "above_pick" in s:
        return "above_pick"
    if "grasp_pose" in s:
        return "grasp"
    if "lift" in s:
        return "lift"
    if "transport" in s or "above target" in s or "carry" in s or "stabilize" in s:
        return "move_to_place"
    if "place pose" in s or "grasped cube to place" in s:
        return "place_down"
    if "retreat" in s:
        return "retreat"
    return s.replace(" ", "_")[:64]


def set_record_context(phase=None, target_pos=None, target_orientation=None, gripper_target=None, candidate_id=None):
    global CURRENT_PHASE
    global CURRENT_TARGET_EE_POSITION
    global CURRENT_TARGET_EE_ORIENTATION
    global CURRENT_GRIPPER_TARGET
    global CURRENT_CANDIDATE_ID

    if phase is not None:
        CURRENT_PHASE = phase
    CURRENT_TARGET_EE_POSITION = None if target_pos is None else np.asarray(target_pos, dtype=np.float32).copy()
    CURRENT_TARGET_EE_ORIENTATION = None if target_orientation is None else np.asarray(target_orientation, dtype=np.float32).copy()
    CURRENT_GRIPPER_TARGET = None if gripper_target is None else float(gripper_target)
    if candidate_id is not None:
        CURRENT_CANDIDATE_ID = int(candidate_id)


class DemoRecorder:
    def __init__(self, demo_id, out_dir, scene_path, scene_cfg, franka, objects):
        self.demo_id = demo_id
        self.out_dir = Path(out_dir)
        self.scene_path = str(scene_path)
        self.scene_cfg = scene_cfg
        self.franka = franka
        self.objects = objects
        self.frame = 0
        self.sim_step = 0
        self.states_fp = (self.out_dir / "states.jsonl").open("w", encoding="utf-8")
        self.actions_fp = (self.out_dir / "actions.jsonl").open("w", encoding="utf-8")

    def close(self):
        try:
            self.states_fp.close()
            self.actions_fp.close()
        except Exception:
            pass

    def record(self, force=False):
        if (not force) and (self.sim_step % DEMO_RECORD_EVERY_N_STEPS != 0):
            self.sim_step += 1
            return

        try:
            joint_positions = self.franka.get_joint_positions()
        except Exception:
            joint_positions = None

        try:
            joint_velocities = self.franka.get_joint_velocities()
        except Exception:
            joint_velocities = None

        try:
            ee_pos, ee_quat = get_ee_pose(self.franka)
        except Exception:
            ee_pos, ee_quat = None, None

        obj_states = {}
        for name, obj in self.objects.items():
            try:
                pos, quat = obj.get_world_pose()
                obj_states[name] = {
                    "position": _jsonable(pos),
                    "orientation_wxyz": _jsonable(quat),
                }
            except Exception:
                obj_states[name] = {
                    "position": None,
                    "orientation_wxyz": None,
                }

        state_row = {
            "frame": self.frame,
            "sim_step": self.sim_step,
            "phase": CURRENT_PHASE,
            "joint_positions": _jsonable(joint_positions),
            "joint_velocities": _jsonable(joint_velocities),
            "gripper_joints": _jsonable(joint_positions[-2:]) if joint_positions is not None else None,
            "end_effector_position": _jsonable(ee_pos),
            "end_effector_orientation_wxyz": _jsonable(ee_quat),
            "objects": obj_states,
        }

        action_row = {
            "frame": self.frame,
            "sim_step": self.sim_step,
            "phase": CURRENT_PHASE,
            "target_end_effector_position": _jsonable(CURRENT_TARGET_EE_POSITION),
            "target_end_effector_orientation": _jsonable(CURRENT_TARGET_EE_ORIENTATION),
            "gripper_target": CURRENT_GRIPPER_TARGET,
            "candidate_id": CURRENT_CANDIDATE_ID,
        }

        self.states_fp.write(json.dumps(state_row) + "\n")
        self.actions_fp.write(json.dumps(action_row) + "\n")
        self.frame += 1
        self.sim_step += 1

    def write_metadata(self, summary_payload=None):
        if summary_payload is None:
            summary_payload = {}

        goal = self.scene_cfg.get("goal", {})
        metadata = {
            "demo_id": self.demo_id,
            "scene_path": self.scene_path,
            "seed": self.scene_cfg.get("seed"),
            "instruction": self.scene_cfg.get("instruction"),
            "target_object": goal.get("target_object"),
            "target_position": goal.get("target_position"),
            "success": bool(summary_payload.get("place_success", False)),
            "grasp_status": summary_payload.get("grasp_status"),
            "best_grasp_candidate_id": summary_payload.get("best_grasp_candidate_id"),
            "grasp_final_z_delta": summary_payload.get("grasp_final_z_delta"),
            "place_success": bool(summary_payload.get("place_success", False)),
            "place_xy_error": summary_payload.get("place_xy_error"),
            "num_frames": self.frame,
            "created_by_script": "scripts/record_real_pick_place_demo.py",
            "demo_record_every_n_steps": DEMO_RECORD_EVERY_N_STEPS,
            "source_script": "scripts/test_real_pick_place.py",
            "status": summary_payload.get("status"),
            "final_object_position": summary_payload.get("final_object_position"),
        }

        (self.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        demo_summary = dict(metadata)
        demo_summary["demo_dir"] = str(
            self.out_dir.relative_to(PROJECT_DIR) if self.out_dir.is_absolute() else self.out_dir
        )
        OUTPUT_DEMO_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_DEMO_SUMMARY.write_text(json.dumps(demo_summary, indent=2), encoding="utf-8")

        print(f"Saved demo metadata: {self.out_dir / 'metadata.json'}")
        print(f"Saved demo summary: {OUTPUT_DEMO_SUMMARY}")


def record_current_step(world=None, force=False):
    if RECORDER is not None:
        RECORDER.record(force=force)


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



def create_high_friction_material():
    """
    High-friction material for real grasp debugging.
    Helps when the gripper contacts the cube but the cube slips.
    """
    return PhysicsMaterial(
        prim_path="/World/PhysicsMaterials/high_friction",
        static_friction=3.0,
        dynamic_friction=3.0,
        restitution=0.0,
    )


def apply_high_friction_to_object(obj, material, label="object"):
    try:
        obj.apply_physics_material(material)
        print(f"Applied high friction material to {label}.")
    except Exception as exc:
        print(f"Warning: failed to apply high friction material to {label}: {exc}")



def create_high_friction_material():
    """
    High-friction material for physical grasp debugging.
    Apply to target cube and Franka finger prims.
    """
    return PhysicsMaterial(
        prim_path="/World/PhysicsMaterials/high_friction",
        static_friction=5.0,
        dynamic_friction=5.0,
        restitution=0.0,
    )


def apply_high_friction_to_object(obj, material, label="object"):
    try:
        obj.apply_physics_material(material)
        print(f"[FRICTION] Applied high friction material to {label}.")
    except Exception as exc:
        print(f"[FRICTION][WARN] Failed to apply high friction to {label}: {exc}")


def apply_high_friction_to_finger_prims(stage, material):
    """
    Try to bind high-friction material to Franka finger-related prims.
    This is best-effort because exact collision prim paths vary by Isaac Sim version.
    """
    keywords = [
        "finger",
        "leftfinger",
        "rightfinger",
        "panda_leftfinger",
        "panda_rightfinger",
        "hand",
    ]

    bound = []
    failed = []

    for prim in stage.Traverse():
        prim_path = str(prim.GetPath())
        lower_path = prim_path.lower()

        if not any(k in lower_path for k in keywords):
            continue

        try:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material.material)
            bound.append(prim_path)
        except Exception as exc:
            failed.append((prim_path, str(exc)))

    print(f"[FRICTION] Finger/hand material binding count: {len(bound)}")
    for p in bound[:30]:
        print(f"[FRICTION] bound: {p}")

    if len(bound) > 30:
        print(f"[FRICTION] ... {len(bound) - 30} more bound prims")

    for p, e in failed[:10]:
        print(f"[FRICTION][WARN] failed: {p} reason={e}")

    if not bound:
        print("[FRICTION][WARN] No finger/hand prims were bound. Check Franka prim paths.")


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
        world.step(render=True); record_current_step(world)

    capture_viewport_to_file(viewport, str(output_path))

    for _ in range(90):
        world.step(render=True); record_current_step(world)
        time.sleep(0.01)

    print(f"Saved image: {output_path}")


def get_ee_pose(franka):
    if hasattr(franka, "end_effector"):
        return franka.end_effector.get_world_pose()

    if hasattr(franka, "gripper") and hasattr(franka.gripper, "get_world_pose"):
        return franka.gripper.get_world_pose()

    raise RuntimeError("Cannot find Franka end effector pose API.")


def get_pos(obj):
    pos, _ = obj.get_world_pose()
    return np.asarray(pos, dtype=np.float32)


def quat_wxyz_to_rotmat(quat):
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def print_orientation_debug(label: str, quat):
    rot = quat_wxyz_to_rotmat(quat)
    print()
    print("=" * 80)
    print(label)
    print("orientation_wxyz:", np.asarray(quat, dtype=np.float32))
    print("ee_local_x_in_world:", rot[:, 0])
    print("ee_local_y_in_world:", rot[:, 1])
    print("ee_local_z_in_world:", rot[:, 2])
    print("NOTE: local axes are printed to compare candidate gripper directions in Isaac Sim.")


def apply_high_friction_materials(target_cube, franka):
    if PhysicsMaterial is None:
        print("WARNING: PhysicsMaterial import failed; cannot set high friction material.")
        return None

    try:
        material = PhysicsMaterial(
            prim_path="/World/PhysicsMaterials/high_friction_grasp",
            name="high_friction_grasp",
            static_friction=4.0,
            dynamic_friction=4.0,
            restitution=0.0,
        )
    except Exception as exc:
        print(f"WARNING: could not create high friction material: {exc}")
        return None

    try:
        target_cube.apply_physics_material(material)
        print("Applied high friction material to target cube.")
    except Exception as exc:
        print(f"WARNING: could not apply high friction material to target cube: {exc}")

    try:
        stage = omni.usd.get_context().get_stage()
        bound_count = 0
        sample_franka_paths = []
        for prim in stage.Traverse():
            prim_path = str(prim.GetPath())
            if not prim_path.startswith("/World/Franka"):
                continue
            if len(sample_franka_paths) < 12:
                sample_franka_paths.append(prim_path)
            if not prim_path.endswith("/geometry"):
                continue
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material.material,
                bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                materialPurpose="physics",
            )
            bound_count += 1
        if bound_count > 0:
            print(f"Applied high friction material to {bound_count} Franka geoms.")
        else:
            print("WARNING: no Franka geom prims found for friction material binding.")
            print("Franka prim sample:", sample_franka_paths)
    except Exception as exc:
        print(f"WARNING: could not apply high friction material to Franka fingers: {exc}")

    return material


def make_candidate_configs(cube_pos, cube_top_z):
    y_offsets = [-0.055, -0.05, -0.045, -0.04, -0.035, -0.03, -0.025, -0.02, -0.015, -0.01, 0.0]
    close_targets = [0.018, 0.015, 0.012, 0.010]
    grasp_z_values = [
        ("center+0.000", float(cube_pos[2] + 0.000)),
        ("center+0.005", float(cube_pos[2] + 0.005)),
        ("center+0.010", float(cube_pos[2] + 0.010)),
        ("center+0.015", float(cube_pos[2] + 0.015)),
        ("center+0.020", float(cube_pos[2] + 0.020)),
        ("top-0.015", float(cube_top_z - 0.015)),
        ("top-0.010", float(cube_top_z - 0.010)),
        ("top-0.005", float(cube_top_z - 0.005)),
        ("top+0.000", float(cube_top_z + 0.000)),
        ("top+0.005", float(cube_top_z + 0.005)),
    ]
    orientations = [
        ("current_y180", np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)),
        ("x180", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)),
        ("x90", np.array([0.70710678, 0.70710678, 0.0, 0.0], dtype=np.float32)),
    ]

    candidates = []
    seen = set()

    # Fast first pass: compensate the observed RMPFlow +y miss so the fingers close
    # around the cube instead of pushing it from one side.
    priority_configs = [
        (-0.026, "center+0.010", 0.018, "current_y180", "target"),
        (-0.03, "center+0.010", 0.018, "current_y180", "target"),
        (-0.026, "center+0.010", 0.015, "current_y180", "target"),
        (-0.026, "center+0.010", 0.018, "current_y180", "actual"),
        (-0.035, "center+0.010", 0.018, "current_y180", "target"),
        (-0.04, "center+0.010", 0.018, "current_y180", "target"),
        (-0.035, "center+0.005", 0.018, "current_y180", "target"),
        (-0.03, "center+0.005", 0.018, "current_y180", "target"),
        (-0.026, "center+0.005", 0.018, "current_y180", "target"),
        (-0.03, "top-0.010", 0.010, "current_y180", "target"),
        (-0.025, "top-0.010", 0.010, "current_y180", "target"),
        (-0.03, "top-0.005", 0.012, "current_y180", "target"),
        (-0.025, "top-0.005", 0.012, "current_y180", "target"),
        (-0.026, "center+0.010", 0.015, "x180", "target"),
    ]
    z_lookup = dict(grasp_z_values)
    orientation_lookup = {label: quat for label, quat in orientations}

    def add_candidate(y_offset, z_label, close_target, orientation_label, orientation, lift_hold_mode="target"):
        key = (
            round(float(y_offset), 4),
            z_label,
            round(float(close_target), 4),
            orientation_label,
            lift_hold_mode,
        )
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "candidate_id": len(candidates),
                "y_offset": float(y_offset),
                "grasp_z_label": z_label,
                "grasp_z": float(z_lookup[z_label]),
                "close_target": float(close_target),
                "orientation_label": orientation_label,
                "orientation": np.asarray(orientation, dtype=np.float32),
                "lift_hold_mode": lift_hold_mode,
            }
        )

    for y_offset, z_label, close_target, orientation_label, lift_hold_mode in priority_configs:
        add_candidate(
            y_offset,
            z_label,
            close_target,
            orientation_label,
            orientation_lookup[orientation_label],
            lift_hold_mode=lift_hold_mode,
        )

    for orientation_label, orientation in orientations:
        for close_target in close_targets:
            for z_label, _ in grasp_z_values:
                for y_offset in y_offsets:
                    add_candidate(y_offset, z_label, close_target, orientation_label, orientation, lift_hold_mode="target")

    return candidates


def reset_for_candidate(world, controller, franka, objects, scene_cfg):
    set_record_context(phase="reset", target_pos=None, target_orientation=None, gripper_target=0.04)
    print("Resetting world for candidate...")
    world.reset()
    controller.reset()

    for obj_cfg in scene_cfg["objects"]:
        obj = objects[obj_cfg["name"]]
        try:
            obj.set_world_pose(position=np.asarray(obj_cfg["position"], dtype=np.float32))
        except Exception as exc:
            print(f"WARNING: could not reset object pose for {obj_cfg['name']}: {exc}")

    for _ in range(120):
        world.step(render=True); record_current_step(world)

    print("Opening gripper...")
    set_gripper(franka, 0.04)
    for _ in range(70):
        world.step(render=True); record_current_step(world)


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


def print_grasp_error(franka, cube, label: str):
    ee_pos, ee_quat = get_ee_pose(franka)
    cube_pos, cube_quat = cube.get_world_pose()

    ee_pos = np.asarray(ee_pos, dtype=np.float32)
    cube_pos = np.asarray(cube_pos, dtype=np.float32)

    diff = ee_pos - cube_pos
    xy_error = np.linalg.norm(diff[:2])
    z_error = diff[2]
    dist_3d = np.linalg.norm(diff)

    print()
    print("=" * 80)
    print(label)
    print("ee_pos:", ee_pos)
    print("cube_pos:", cube_pos)
    print("ee_minus_cube:", diff)
    print("xy_error:", float(xy_error))
    print("z_error:", float(z_error))
    print("dist_3d:", float(dist_3d))
    print("gripper_joints:", franka.get_joint_positions()[-2:])

    return {
        "ee_pos": ee_pos,
        "cube_pos": cube_pos,
        "xy_error": float(xy_error),
        "z_error": float(z_error),
        "dist_3d": float(dist_3d),
    }



def close_gripper_slowly(world, franka, cube, start=0.04, end=0.015, steps=160):
    """
    Diagnostic close: freeze the 7 arm joints and print EE/cube drift.
    """
    arm_joints_fixed = franka.get_joint_positions().copy()[:7]
    ee_start, _ = get_ee_pose(franka)
    cube_start, _ = cube.get_world_pose()
    ee_start = np.asarray(ee_start, dtype=np.float32)
    cube_start = np.asarray(cube_start, dtype=np.float32)

    print("close_start_ee:", ee_start)
    print("close_start_cube:", cube_start)
    print("close_start_fingers:", franka.get_joint_positions()[-2:])

    set_record_context(phase="close_gripper", target_pos=None, target_orientation=None, gripper_target=end)

    for i, value in enumerate(np.linspace(start, end, steps)):
        joints = franka.get_joint_positions().copy()
        joints[:7] = arm_joints_fixed
        joints[-2:] = float(value)
        franka.set_joint_positions(joints)

        world.step(render=True); record_current_step(world)

        if i % 20 == 0 or i == steps - 1:
            now = franka.get_joint_positions()
            ee_now, _ = get_ee_pose(franka)
            cube_now, _ = cube.get_world_pose()
            ee_now = np.asarray(ee_now, dtype=np.float32)
            cube_now = np.asarray(cube_now, dtype=np.float32)
            print(
                f"closing step={i}, "
                f"arm_delta={np.linalg.norm(now[:7] - arm_joints_fixed):.6f}, "
                f"finger_joints={now[-2:]}, "
                f"ee_delta={ee_now - ee_start}, "
                f"cube_delta={cube_now - cube_start}, "
                f"ee_minus_cube={ee_now - cube_now}"
            )

    for h in range(80):
        joints = franka.get_joint_positions().copy()
        joints[:7] = arm_joints_fixed
        joints[-2:] = float(end)
        franka.set_joint_positions(joints)
        world.step(render=True); record_current_step(world)

        if h in (0, 20, 40, 79):
            now = franka.get_joint_positions()
            ee_now, _ = get_ee_pose(franka)
            cube_now, _ = cube.get_world_pose()
            ee_now = np.asarray(ee_now, dtype=np.float32)
            cube_now = np.asarray(cube_now, dtype=np.float32)
            print(
                f"hold step={h}, "
                f"arm_delta={np.linalg.norm(now[:7] - arm_joints_fixed):.6f}, "
                f"finger_joints={now[-2:]}, "
                f"ee_delta={ee_now - ee_start}, "
                f"cube_delta={cube_now - cube_start}, "
                f"ee_minus_cube={ee_now - cube_now}"
            )

    final_ee, _ = get_ee_pose(franka)
    final_cube, _ = cube.get_world_pose()
    final_fingers = franka.get_joint_positions().copy()[-2:]
    final_ee = np.asarray(final_ee, dtype=np.float32)
    final_cube = np.asarray(final_cube, dtype=np.float32)

    print("Final gripper joints after slow close:", final_fingers)
    return {
        "ee_start": ee_start,
        "cube_start": cube_start,
        "ee_final": final_ee,
        "cube_final": final_cube,
        "cube_delta": final_cube - cube_start,
        "ee_minus_cube": final_ee - final_cube,
        "final_fingers": final_fingers,
        "close_target": float(end),
    }


def move_ee_to_hold_gripper(
    world,
    franka,
    controller,
    target_pos,
    target_orientation,
    hold_fingers,
    steps=400,
    label="move_hold_gripper",
    observed_obj=None,
):
    print()
    print("=" * 80)
    print(label)
    print("target_pos:", np.asarray(target_pos))
    print("target_orientation:", np.asarray(target_orientation))
    print("hold_fingers:", np.asarray(hold_fingers))

    hold_fingers = np.asarray(hold_fingers, dtype=np.float32)
    observed_start_pos = None
    if observed_obj is not None:
        observed_start_pos = get_pos(observed_obj)
        print("observed_start_pos:", observed_start_pos)

    set_record_context(phase=_phase_from_label(label), target_pos=target_pos, target_orientation=target_orientation, gripper_target=float(np.mean(hold_fingers)))

    for step in range(steps):
        actions = controller.forward(
            target_end_effector_position=np.asarray(target_pos, dtype=np.float32),
            target_end_effector_orientation=np.asarray(target_orientation, dtype=np.float32),
        )
        franka.apply_action(actions)

        # Important: keep the gripper at the actual contact width after closing.
        # Otherwise the previous 0.015 target keeps squeezing the cube during lift.
        joints = franka.get_joint_positions().copy()
        joints[-2:] = hold_fingers
        franka.set_joint_positions(joints)

        world.step(render=True); record_current_step(world)

        if step % 10 == 0 or step == steps - 1:
            ee_pos, _ = get_ee_pose(franka)
            dist = np.linalg.norm(np.asarray(ee_pos) - np.asarray(target_pos))
            if observed_obj is None:
                print(
                    f"step={step}, "
                    f"ee_pos={np.asarray(ee_pos)}, "
                    f"dist_to_target={dist:.4f}, "
                    f"gripper_joints={franka.get_joint_positions()[-2:]}"
                )
            else:
                cube_pos = get_pos(observed_obj)
                print(
                    f"step={step}, "
                    f"ee_pos={np.asarray(ee_pos)}, "
                    f"dist_to_target={dist:.4f}, "
                    f"cube_pos={cube_pos}, "
                    f"cube_delta={cube_pos - observed_start_pos}, "
                    f"ee_minus_cube={np.asarray(ee_pos, dtype=np.float32) - cube_pos}, "
                    f"gripper_joints={franka.get_joint_positions()[-2:]}"
                )

    ee_pos, ee_quat = get_ee_pose(franka)
    dist = np.linalg.norm(np.asarray(ee_pos) - np.asarray(target_pos))
    print("final_ee_pos:", np.asarray(ee_pos))
    print("final_distance_to_target:", float(dist))
    print("final_gripper_joints:", franka.get_joint_positions()[-2:])
    if observed_obj is not None:
        cube_pos = get_pos(observed_obj)
        print("final_observed_pos:", cube_pos)
        print("final_observed_delta:", cube_pos - observed_start_pos)
    return np.asarray(ee_pos), np.asarray(ee_quat), float(dist)



def hold_gripper_close(franka, close_target: float):
    """
    Keep commanding the gripper to the same close target.
    This helps prevent the fingers from relaxing during lift.
    """
    joints = franka.get_joint_positions().copy()
    joints[-2] = close_target
    joints[-1] = close_target
    franka.set_joint_positions(joints)


def open_gripper_slowly(world, franka, start=None, end=0.04, steps=140):
    if start is None:
        start = float(np.mean(franka.get_joint_positions().copy()[-2:]))
    print()
    print("=" * 80)
    print("Opening gripper slowly...")
    print("open_start:", start)
    print("open_end:", end)

    set_record_context(phase="open_gripper", target_pos=None, target_orientation=None, gripper_target=end)

    for i, value in enumerate(np.linspace(start, end, steps)):
        joints = franka.get_joint_positions().copy()
        joints[-2:] = float(value)
        franka.set_joint_positions(joints)
        world.step(render=True); record_current_step(world)

        if i % 40 == 0 or i == steps - 1:
            print(f"open step={i}, gripper_joints={franka.get_joint_positions()[-2:]}")


def settle_world(world, steps=160):
    set_record_context(phase="settle", target_pos=None, target_orientation=None, gripper_target=None)
    for _ in range(steps):
        world.step(render=True); record_current_step(world)


def move_ee_segmented_hold_gripper(
    world,
    franka,
    controller,
    start_pos,
    end_pos,
    target_orientation,
    hold_fingers,
    segments=8,
    steps_per_segment=90,
    label="segmented_move_hold_gripper",
    observed_obj=None,
):
    start_pos = np.asarray(start_pos, dtype=np.float32)
    end_pos = np.asarray(end_pos, dtype=np.float32)

    print()
    print("=" * 80)
    print(label)
    print("start_pos:", start_pos)
    print("end_pos:", end_pos)
    print("segments:", segments)
    print("steps_per_segment:", steps_per_segment)

    for i in range(segments):
        alpha = float(i + 1) / float(segments)
        waypoint = (1.0 - alpha) * start_pos + alpha * end_pos
        move_ee_to_hold_gripper(
            world,
            franka,
            controller,
            waypoint,
            target_orientation,
            hold_fingers,
            steps=steps_per_segment,
            label=f"{label} segment {i + 1}/{segments}",
            observed_obj=observed_obj,
        )

        if observed_obj is not None:
            obj_pos = get_pos(observed_obj)
            print(f"{label} segment {i + 1} object_pos:", obj_pos)




def move_ee_to(world, franka, controller, target_pos, target_orientation, steps=400, label="move"):
    print()
    print("=" * 80)
    print(label)
    print("target_pos:", np.asarray(target_pos))
    print("target_orientation:", np.asarray(target_orientation))
    set_record_context(phase=_phase_from_label(label), target_pos=target_pos, target_orientation=target_orientation, gripper_target=None)

    for step in range(steps):
        actions = controller.forward(
            target_end_effector_position=np.asarray(target_pos, dtype=np.float32),
            target_end_effector_orientation=np.asarray(target_orientation, dtype=np.float32),
        )
        franka.apply_action(actions)
        world.step(render=True); record_current_step(world)

        if step % 100 == 0:
            ee_pos, _ = get_ee_pose(franka)
            dist = np.linalg.norm(np.asarray(ee_pos) - np.asarray(target_pos))
            print(f"step={step}, ee_pos={np.asarray(ee_pos)}, dist_to_target={dist:.4f}")

    ee_pos, ee_quat = get_ee_pose(franka)
    dist = np.linalg.norm(np.asarray(ee_pos) - np.asarray(target_pos))
    print("final_ee_pos:", np.asarray(ee_pos))
    print("final_distance_to_target:", float(dist))
    return np.asarray(ee_pos), np.asarray(ee_quat), float(dist)


def run_lift_segments(world, franka, controller, target_cube, target_orientation, hold_fingers, cube_start_pos):
    max_z_delta = float(get_pos(target_cube)[2] - cube_start_pos[2])
    final_z_delta = max_z_delta
    status = "lift_not_started"

    lift_segments = [
        ("probe_0.01", 0.01, 80),
        ("micro_0.02", 0.02, 90),
        ("continue_0.03", 0.03, 100),
        ("continue_0.04", 0.04, 120),
    ]

    for segment_index, (segment_label, dz, steps) in enumerate(lift_segments):
        ee_now, _ = get_ee_pose(franka)
        ee_now = np.asarray(ee_now, dtype=np.float32)
        target_pos = np.array([ee_now[0], ee_now[1], ee_now[2] + dz], dtype=np.float32)
        cube_before = get_pos(target_cube)

        print()
        print("=" * 80)
        print(f"Lift segment {segment_index}: {segment_label}")
        print("segment_target_pos:", target_pos)
        print("cube_before_segment:", cube_before)
        print("global_cube_z_delta_before:", float(cube_before[2] - cube_start_pos[2]))

        move_ee_to_hold_gripper(
            world,
            franka,
            controller,
            target_pos,
            target_orientation,
            hold_fingers,
            steps=steps,
            label=f"Lift segment {segment_label}",
            observed_obj=target_cube,
        )

        cube_after = get_pos(target_cube)
        ee_after, _ = get_ee_pose(franka)
        ee_after = np.asarray(ee_after, dtype=np.float32)
        segment_cube_delta = cube_after - cube_before
        final_z_delta = float(cube_after[2] - cube_start_pos[2])
        max_z_delta = max(max_z_delta, final_z_delta)
        lateral_delta = float(np.linalg.norm((cube_after - cube_start_pos)[:2]))

        print()
        print("=" * 80)
        print(f"Lift segment summary: {segment_label}")
        print("cube_after_segment:", cube_after)
        print("segment_cube_delta:", segment_cube_delta)
        print("global_cube_z_delta:", final_z_delta)
        print("global_cube_lateral_delta:", lateral_delta)
        print("ee_minus_cube:", ee_after - cube_after)
        print("gripper_joints:", franka.get_joint_positions()[-2:])

        if final_z_delta > SUCCESS_Z_DELTA:
            status = "success"
            break
        if lateral_delta > 0.04:
            status = "lift_pushed_cube_laterally"
            break
        if cube_after[2] < cube_start_pos[2] - 0.03:
            status = "lift_dropped_cube"
            break
        if segment_index == 0 and segment_cube_delta[2] < 0.003 and final_z_delta < 0.008:
            status = "micro_lift_no_cube_follow"
            break
        status = "lift_incomplete"

    return {
        "status": status,
        "final_z_delta": final_z_delta,
        "max_z_delta": max_z_delta,
        "final_cube_pos": get_pos(target_cube),
    }


def run_candidate(
    world,
    franka,
    controller,
    scene_cfg,
    objects,
    target_cube,
    candidate,
    cube_size,
    candidate_number,
    total_candidates,
):
    print()
    print("#" * 80)
    print(f"Candidate {candidate_number + 1}/{total_candidates}")
    print("candidate_id:", candidate["candidate_id"])
    print("y_offset:", candidate["y_offset"])
    print("grasp_z:", candidate["grasp_z"], candidate["grasp_z_label"])
    print("close_target:", candidate["close_target"])
    print("orientation:", candidate["orientation_label"], candidate["orientation"])
    print("lift_hold_mode:", candidate["lift_hold_mode"])
    set_record_context(phase="reset", candidate_id=candidate["candidate_id"])
    print_orientation_debug("Candidate target orientation axes", candidate["orientation"])

    reset_for_candidate(world, controller, franka, objects, scene_cfg)

    cube_start_pos, _ = print_pose(target_cube, "Target cube pose at candidate start")
    cube_pos = get_pos(target_cube)
    cube_top_z = cube_pos[2] + cube_size / 2.0

    grasp_xy_offset = np.array([0.0, candidate["y_offset"], 0.0], dtype=np.float32)
    target_orientation = candidate["orientation"]
    above_pick = np.array(
        [
            cube_pos[0],
            cube_pos[1],
            cube_pos[2] + 0.22,
        ],
        dtype=np.float32,
    ) + grasp_xy_offset
    grasp_pose = np.array(
        [
            cube_pos[0],
            cube_pos[1],
            candidate["grasp_z"],
        ],
        dtype=np.float32,
    ) + grasp_xy_offset

    print()
    print("=" * 80)
    print("Candidate waypoints")
    print("cube_pos:", cube_pos)
    print("cube_top_z:", cube_top_z)
    print("above_pick:", above_pick)
    print("grasp_pose:", grasp_pose)

    move_ee_to(
        world,
        franka,
        controller,
        above_pick,
        target_orientation,
        steps=420,
        label="Move to above_pick",
    )
    print_grasp_error(franka, target_cube, "After above_pick")
    if CAPTURE_DEBUG_IMAGES and candidate_number == 0:
        capture_image(world, OUTPUT_ABOVE)

    move_ee_to(
        world,
        franka,
        controller,
        grasp_pose,
        target_orientation,
        steps=620,
        label="Move to grasp_pose",
    )
    grasp_err = print_grasp_error(franka, target_cube, "At grasp_pose before closing")
    if CAPTURE_DEBUG_IMAGES and candidate_number == 0:
        capture_image(world, OUTPUT_GRASP)

    print()
    print("=" * 80)
    print("Closing gripper slowly...")
    close_diag = close_gripper_slowly(
        world,
        franka,
        target_cube,
        start=0.04,
        end=candidate["close_target"],
        steps=140,
    )

    hold_fingers_after_close = franka.get_joint_positions().copy()[-2:]
    print("Gripper joints after closing:", hold_fingers_after_close)
    if candidate["lift_hold_mode"] == "target":
        lift_hold_fingers = np.array([candidate["close_target"], candidate["close_target"]], dtype=np.float32)
    else:
        lift_hold_fingers = hold_fingers_after_close.copy()
    print("Lift hold fingers:", lift_hold_fingers)

    close_err = print_grasp_error(franka, target_cube, "After closing gripper")
    print_pose(target_cube, "Target cube pose after gripper close")
    if CAPTURE_DEBUG_IMAGES and candidate_number == 0:
        capture_image(world, OUTPUT_CLOSED)

    cube_after_close = close_diag["cube_final"]
    close_cube_delta = cube_after_close - cube_start_pos
    close_xy_push = float(np.linalg.norm(close_cube_delta[:2]))
    close_z_delta = float(cube_after_close[2] - cube_start_pos[2])
    finger_mean = float(np.mean(hold_fingers_after_close))
    contact_score = finger_mean - candidate["close_target"]
    no_contact_likely = contact_score < 0.0015 and close_z_delta < 0.005
    # If the fingers clearly blocked before the close target, allow a slightly
    # larger push so micro-lift can tell whether it is a recoverable grasp.
    push_limit = 0.06 if close_z_delta >= 0.005 else (0.05 if contact_score >= 0.002 else 0.03)
    pushed_too_far = close_xy_push > push_limit
    dropped = cube_after_close[2] < cube_start_pos[2] - 0.03
    ee_far = close_err["xy_error"] > 0.06 or close_err["z_error"] > 0.14

    print()
    print("=" * 80)
    print("Close diagnostic summary")
    print("close_cube_delta:", close_cube_delta)
    print("close_xy_push:", close_xy_push)
    print("close_z_delta:", close_z_delta)
    print("finger_mean:", finger_mean)
    print("contact_score finger_mean-close_target:", contact_score)
    print("push_limit:", push_limit)
    print("no_contact_likely:", no_contact_likely)
    print("pushed_too_far:", pushed_too_far)
    print("dropped:", dropped)
    print("ee_far:", ee_far)

    result = {
        "candidate": candidate,
        "grasp_xy_error": grasp_err["xy_error"],
        "grasp_z_error": grasp_err["z_error"],
        "close_xy_push": close_xy_push,
        "close_z_delta": close_z_delta,
        "contact_score": contact_score,
        "finger_mean": finger_mean,
        "final_z_delta": close_z_delta,
        "max_z_delta": close_z_delta,
        "status": "not_lifted",
        "lift_hold_fingers": np.asarray(lift_hold_fingers, dtype=np.float32),
    }

    if dropped:
        result["status"] = "close_dropped_cube"
        return result
    if pushed_too_far:
        result["status"] = "close_pushed_cube_too_far"
        return result
    if no_contact_likely and ee_far:
        result["status"] = "close_no_contact_and_ee_far"
        return result
    if no_contact_likely:
        result["status"] = "close_no_contact_likely"
        return result

    lift_result = run_lift_segments(
        world,
        franka,
        controller,
        target_cube,
        target_orientation,
        lift_hold_fingers,
        cube_start_pos,
    )
    result.update(lift_result)

    for _ in range(80):
        world.step(render=True); record_current_step(world)

    cube_final_pos, _ = print_pose(target_cube, "Target cube pose after candidate lift")
    print_grasp_error(franka, target_cube, "After candidate lift")
    if CAPTURE_DEBUG_IMAGES and candidate_number == 0:
        capture_image(world, OUTPUT_LIFTED)

    z_delta = float(cube_final_pos[2] - cube_start_pos[2])
    result["final_z_delta"] = z_delta
    result["max_z_delta"] = max(result["max_z_delta"], z_delta)
    result["final_cube_pos"] = cube_final_pos
    if z_delta > SUCCESS_Z_DELTA:
        result["status"] = "success"

    print()
    print("=" * 80)
    print("Candidate result")
    print("status:", result["status"])
    print("cube_start_z:", float(cube_start_pos[2]))
    print("cube_final_z:", float(cube_final_pos[2]))
    print("z_delta:", z_delta)
    print("max_z_delta:", result["max_z_delta"])
    return result




def run_place_after_success(
    world,
    franka,
    controller,
    scene_cfg,
    target_cube,
    grasp_result,
    candidate_number,
):
    print()
    print("#" * 80)
    print("Running real pick-place after successful grasp")

    candidate = grasp_result["candidate"]
    target_orientation = candidate["orientation"]
    hold_fingers = np.asarray(franka.get_joint_positions().copy()[-2:], dtype=np.float32)
    y_offset = float(candidate["y_offset"])

    target_position = np.asarray(scene_cfg["goal"]["target_position"], dtype=np.float32)
    place_xy_offset = np.array([0.0, y_offset, 0.0], dtype=np.float32)

    ee_now, _ = get_ee_pose(franka)
    ee_now = np.asarray(ee_now, dtype=np.float32)
    carry_height = max(float(ee_now[2]), float(target_position[2] + 0.15))
    carry_height = min(carry_height, float(ee_now[2] + 0.03))

    above_target = np.array(
        [
            target_position[0],
            target_position[1],
            carry_height,
        ],
        dtype=np.float32,
    ) + place_xy_offset

    place_pose = np.array(
        [
            target_position[0],
            target_position[1],
            float(target_position[2] + 0.075),
        ],
        dtype=np.float32,
    ) + place_xy_offset

    retreat_pose = np.array(
        [
            target_position[0],
            target_position[1],
            float(target_position[2] + 0.24),
        ],
        dtype=np.float32,
    ) + place_xy_offset

    print("target_position:", target_position)
    print("above_target:", above_target)
    print("place_pose:", place_pose)
    print("retreat_pose:", retreat_pose)
    print("carry_height:", carry_height)
    print("grasp_result_lift_hold_fingers:", grasp_result["lift_hold_fingers"])
    print("actual_hold_fingers_for_place:", hold_fingers)
    print("hold_fingers:", hold_fingers)

    if CAPTURE_DEBUG_IMAGES:
        capture_image(world, OUTPUT_LIFTED)

    # Transport is fragile: a single long RMPFlow move can swing the grasped cube
    # and make it slip. Move in smaller interpolated segments while holding fingers.
    ee_before_transport, _ = get_ee_pose(franka)
    ee_before_transport = np.asarray(ee_before_transport, dtype=np.float32)

    carry_start = ee_before_transport.copy()
    carry_target = above_target.copy()
    carry_start[2] = carry_height
    carry_target[2] = carry_height

    move_ee_to_hold_gripper(
        world,
        franka,
        controller,
        carry_start,
        target_orientation,
        hold_fingers,
        steps=80,
        label="Stabilize grasp at carry height",
        observed_obj=target_cube,
    )

    move_ee_segmented_hold_gripper(
        world,
        franka,
        controller,
        carry_start,
        carry_target,
        target_orientation,
        hold_fingers,
        segments=8,
        steps_per_segment=90,
        label="Segmented transport to above target",
        observed_obj=target_cube,
    )

    move_ee_to_hold_gripper(
        world,
        franka,
        controller,
        above_target,
        target_orientation,
        hold_fingers,
        steps=160,
        label="Settle above target",
        observed_obj=target_cube,
    )
    if CAPTURE_DEBUG_IMAGES:
        capture_image(world, OUTPUT_ABOVE_TARGET)

    move_ee_to_hold_gripper(
        world,
        franka,
        controller,
        place_pose,
        target_orientation,
        hold_fingers,
        steps=260,
        label="Move grasped cube to place pose",
        observed_obj=target_cube,
    )
    if CAPTURE_DEBUG_IMAGES:
        capture_image(world, OUTPUT_PLACE_POSE)

    open_gripper_slowly(world, franka, start=float(np.mean(hold_fingers)), end=0.04, steps=160)
    settle_world(world, steps=180)
    if CAPTURE_DEBUG_IMAGES:
        capture_image(world, OUTPUT_RELEASED)

    move_ee_to(
        world,
        franka,
        controller,
        retreat_pose,
        target_orientation,
        steps=180,
        label="Retreat after release",
    )
    settle_world(world, steps=220)

    final_pos = get_pos(target_cube)
    target_xy = target_position[:2]
    final_xy = final_pos[:2]
    place_xy_error = float(np.linalg.norm(final_xy - target_xy))
    place_success = bool(place_xy_error <= PLACE_XY_THRESHOLD)

    if CAPTURE_DEBUG_IMAGES:
        capture_image(world, OUTPUT_RESULT)

    print()
    print("=" * 80)
    print("Pick-place result")
    print("target_position:", target_position)
    print("final_object_position:", final_pos)
    print("place_xy_error:", place_xy_error)
    print("place_threshold:", PLACE_XY_THRESHOLD)
    print("place_success:", place_success)

    return {
        "candidate_id": int(candidate["candidate_id"]),
        "target_position": target_position.tolist(),
        "final_object_position": np.asarray(final_pos, dtype=float).tolist(),
        "place_xy_error": place_xy_error,
        "place_threshold": float(PLACE_XY_THRESHOLD),
        "place_success": place_success,
        "status": "success" if place_success else "place_failed",
    }


def write_pick_place_summary(scene_cfg, scene_path, target_object_name, grasp_result, place_result, output_path: Path):
    if grasp_result is None:
        payload = {
            "scene_path": str(scene_path),
            "seed": scene_cfg.get("seed"),
            "target_object": target_object_name,
            "grasp_status": "failed",
            "best_grasp_candidate_id": None,
            "grasp_final_z_delta": None,
            "target_position": scene_cfg.get("goal", {}).get("target_position"),
            "final_object_position": None,
            "place_xy_error": None,
            "place_success": False,
            "status": "grasp_failed",
        }
    else:
        candidate = grasp_result["candidate"]
        payload = {
            "scene_path": str(scene_path),
            "seed": scene_cfg.get("seed"),
            "target_object": target_object_name,
            "grasp_status": "success",
            "best_grasp_candidate_id": int(candidate["candidate_id"]),
            "grasp_final_z_delta": float(grasp_result["final_z_delta"]),
            "target_position": scene_cfg.get("goal", {}).get("target_position"),
            "final_object_position": None if place_result is None else place_result.get("final_object_position"),
            "place_xy_error": None if place_result is None or place_result.get("place_xy_error") is None else float(place_result["place_xy_error"]),
            "place_success": False if place_result is None else bool(place_result.get("place_success", False)),
            "status": "place_not_run" if place_result is None else place_result["status"],
        }
        if place_result is not None and "error" in place_result:
            payload["error"] = place_result["error"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved pick-place summary: {output_path}")
    print(json.dumps(payload, indent=2))


def write_error_summary(scene_path: Path, output_path: Path, error: str):
    scene_cfg = {}
    try:
        if scene_path.exists():
            scene_cfg = load_json(scene_path)
    except Exception:
        scene_cfg = {}

    payload = {
        "scene_path": str(scene_path),
        "seed": scene_cfg.get("seed"),
        "target_object": scene_cfg.get("goal", {}).get("target_object"),
        "grasp_status": "error",
        "best_grasp_candidate_id": None,
        "grasp_final_z_delta": None,
        "target_position": scene_cfg.get("goal", {}).get("target_position"),
        "final_object_position": None,
        "place_xy_error": None,
        "place_success": False,
        "status": "error",
        "error": error,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved pick-place error summary: {output_path}")
    print(json.dumps(payload, indent=2))


def write_start_summary(scene_cfg, scene_path: Path, target_object_name: str, output_path: Path):
    payload = {
        "scene_path": str(scene_path),
        "seed": scene_cfg.get("seed"),
        "target_object": target_object_name,
        "grasp_status": "running",
        "best_grasp_candidate_id": None,
        "grasp_final_z_delta": None,
        "target_position": scene_cfg.get("goal", {}).get("target_position"),
        "final_object_position": None,
        "place_xy_error": None,
        "place_success": False,
        "status": "running",
        "note": "Script started. This placeholder is overwritten when pick-place finishes.",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved pick-place start summary: {output_path}")


def print_search_summary(results):
    print()
    print("=" * 80)
    print("Candidate search summary")
    if not results:
        print("No candidates were run.")
        return

    best_by_z = max(results, key=lambda item: item.get("max_z_delta", -999.0))
    best_contact = max(results, key=lambda item: item.get("contact_score", -999.0))
    least_push = min(results, key=lambda item: item.get("close_xy_push", 999.0))

    for result in results:
        candidate = result["candidate"]
        print(
            f"candidate_id={candidate['candidate_id']} "
            f"status={result['status']} "
            f"y={candidate['y_offset']:.3f} "
            f"z={candidate['grasp_z_label']}({candidate['grasp_z']:.4f}) "
            f"close={candidate['close_target']:.3f} "
            f"ori={candidate['orientation_label']} "
            f"hold={candidate['lift_hold_mode']} "
            f"grasp_xy={result['grasp_xy_error']:.4f} "
            f"grasp_zerr={result['grasp_z_error']:.4f} "
            f"close_push={result['close_xy_push']:.4f} "
            f"contact_score={result['contact_score']:.4f} "
            f"max_z_delta={result['max_z_delta']:.4f}"
        )

    print()
    print("Best candidate by max z_delta:")
    print(best_by_z["candidate"])
    print("best_max_z_delta:", best_by_z["max_z_delta"])
    print("best_status:", best_by_z["status"])

    print()
    print("Most likely contact candidate by finger blockage:")
    print(best_contact["candidate"])
    print("contact_score:", best_contact["contact_score"])
    print("status:", best_contact["status"])

    print()
    print("Least cube push after close:")
    print(least_push["candidate"])
    print("close_xy_push:", least_push["close_xy_push"])
    print("status:", least_push["status"])

    if best_by_z["max_z_delta"] <= 0.01:
        print()
        print("Recommended next range: lower grasp_z near center+0.000..center+0.015 and try x180/x90 orientations.")
    elif best_by_z["max_z_delta"] <= SUCCESS_Z_DELTA:
        print()
        print("Recommended next range: keep best y/z/orientation and try higher friction or smaller close_target.")


def write_search_summary(results, output_path: Path):
    serializable_results = []
    for result in results:
        candidate = result["candidate"]
        serializable_results.append(
            {
                "candidate_id": int(candidate["candidate_id"]),
                "status": result["status"],
                "y_offset": float(candidate["y_offset"]),
                "grasp_z_label": candidate["grasp_z_label"],
                "grasp_z": float(candidate["grasp_z"]),
                "close_target": float(candidate["close_target"]),
                "orientation_label": candidate["orientation_label"],
                "orientation": np.asarray(candidate["orientation"], dtype=float).tolist(),
                "lift_hold_mode": candidate["lift_hold_mode"],
                "grasp_xy_error": float(result["grasp_xy_error"]),
                "grasp_z_error": float(result["grasp_z_error"]),
                "close_xy_push": float(result["close_xy_push"]),
                "close_z_delta": float(result["close_z_delta"]),
                "contact_score": float(result["contact_score"]),
                "finger_mean": float(result["finger_mean"]),
                "final_z_delta": float(result["final_z_delta"]),
                "max_z_delta": float(result["max_z_delta"]),
            }
        )

    payload = {
        "success": any(item["final_z_delta"] > SUCCESS_Z_DELTA for item in serializable_results),
        "success_z_delta": SUCCESS_Z_DELTA,
        "results": serializable_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved candidate summary: {output_path}")


def run_main():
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

    write_start_summary(scene_cfg, SCENE_CONFIG_PATH, target_object_name, OUTPUT_SUMMARY)

    cube_size = float(target_obj_cfg["size"][0])

    print("Target object:", target_object_name)
    print("Target object config:")
    print(json.dumps(target_obj_cfg, indent=2))
    print("cube_size:", cube_size)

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

    print("Applying high friction material to target cube...")
    high_friction_material = create_high_friction_material()
    apply_high_friction_to_object(target_cube, high_friction_material, label=target_object_name)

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

    global RECORDER
    demo_id, demo_dir = _next_demo_dir(DEMO_OUTPUT_ROOT, DEMO_ID_ENV)
    print("Creating demo recorder...")
    print("demo_id:", demo_id)
    print("demo_dir:", demo_dir)
    RECORDER = DemoRecorder(demo_id, demo_dir, SCENE_CONFIG_PATH, scene_cfg, franka, objects)

    print("Applying high friction material to target cube and Franka fingers...")
    high_friction_material = create_high_friction_material()
    apply_high_friction_to_object(target_cube, high_friction_material, label=target_object_name)
    stage = omni.usd.get_context().get_stage()
    apply_high_friction_to_finger_prims(stage, high_friction_material)

    apply_high_friction_materials(target_cube, franka)

    print("Initializing world once before candidate generation...")
    reset_for_candidate(world, controller, franka, objects, scene_cfg)

    cube_start_pos, _ = print_pose(target_cube, "Target cube pose at initial reset")
    print("Initial Franka joints:", franka.get_joint_positions())
    print_grasp_error(franka, target_cube, "Initial grasp error")
    if CAPTURE_DEBUG_IMAGES:
        capture_image(world, OUTPUT_INIT)

    cube_pos = get_pos(target_cube)
    cube_top_z = cube_pos[2] + cube_size / 2.0
    candidates = make_candidate_configs(cube_pos, cube_top_z)

    max_candidates = int(os.environ.get("REAL_GRASP_MAX_CANDIDATES", str(DEFAULT_MAX_CANDIDATES)))
    start_candidate = int(os.environ.get("REAL_GRASP_START_CANDIDATE", "0"))
    selected_candidates = candidates[start_candidate : start_candidate + max_candidates]

    print()
    print("=" * 80)
    print("Candidate search settings")
    print("total_generated_candidates:", len(candidates))
    print("start_candidate:", start_candidate)
    print("max_candidates_this_run:", max_candidates)
    print("selected_candidate_ids:", [c["candidate_id"] for c in selected_candidates])
    print("capture_debug_images:", CAPTURE_DEBUG_IMAGES)
    print("Set REAL_GRASP_MAX_CANDIDATES or REAL_GRASP_START_CANDIDATE to limit the search.")

    results = []
    success_result = None
    place_result = None

    for candidate_number, candidate in enumerate(selected_candidates):
        result = run_candidate(
            world,
            franka,
            controller,
            scene_cfg,
            objects,
            target_cube,
            candidate,
            cube_size,
            candidate_number,
            len(selected_candidates),
        )
        results.append(result)

        if result["status"] == "success" or result["final_z_delta"] > SUCCESS_Z_DELTA:
            success_result = result
            candidate_cfg = result["candidate"]
            print()
            print("=" * 80)
            print("SUCCESS grasp candidate config")
            print("candidate_id:", candidate_cfg["candidate_id"])
            print("y_offset:", candidate_cfg["y_offset"])
            print("grasp_z:", candidate_cfg["grasp_z"], candidate_cfg["grasp_z_label"])
            print("close_target:", candidate_cfg["close_target"])
            print("orientation:", candidate_cfg["orientation_label"], candidate_cfg["orientation"])
            print("lift_hold_mode:", candidate_cfg["lift_hold_mode"])
            print("final cube z_delta:", result["final_z_delta"])

            try:
                place_result = run_place_after_success(
                    world,
                    franka,
                    controller,
                    scene_cfg,
                    target_cube,
                    result,
                    candidate_number,
                )
            except Exception:
                error = traceback.format_exc()
                print()
                print("=" * 80)
                print("PLACE ERROR")
                print(error)
                place_result = {
                    "candidate_id": int(candidate_cfg["candidate_id"]),
                    "target_position": scene_cfg.get("goal", {}).get("target_position"),
                    "final_object_position": np.asarray(get_pos(target_cube), dtype=float).tolist(),
                    "place_xy_error": None,
                    "place_threshold": float(PLACE_XY_THRESHOLD),
                    "place_success": False,
                    "status": "place_error",
                    "error": error,
                }

            if place_result is not None and place_result.get("place_success"):
                break

            print()
            print("=" * 80)
            print("PLACE FAILED for this grasp candidate; trying next candidate if available.")
            print("failed_candidate_id:", candidate_cfg["candidate_id"])
            if place_result is not None:
                print("place_status:", place_result.get("status"))
                print("place_xy_error:", place_result.get("place_xy_error"))

            # Keep searching. A candidate may briefly lift the cube but be unstable for transport.
            # Scene-level pick-place success should mean any candidate succeeds at both pick and place.
            continue

    print_search_summary(results)
    write_search_summary(results, OUTPUT_CANDIDATE_SUMMARY)
    write_pick_place_summary(
        scene_cfg,
        SCENE_CONFIG_PATH,
        target_object_name,
        success_result,
        place_result,
        OUTPUT_SUMMARY,
    )

    if RECORDER is not None:
        try:
            summary_payload = load_json(OUTPUT_SUMMARY) if OUTPUT_SUMMARY.exists() else {}
        except Exception:
            summary_payload = {}
        set_record_context(phase="done", target_pos=None, target_orientation=None, gripper_target=None)
        record_current_step(world, force=True)
        RECORDER.write_metadata(summary_payload)

    print()
    print("=" * 80)
    print("Real pick-place test result")
    if success_result is None:
        print("FAILURE: cube was not physically lifted.")
    elif place_result is None:
        print("FAILURE: grasp succeeded but place was not run.")
    elif place_result["place_success"]:
        print("SUCCESS: cube was physically picked and placed.")
    else:
        print("FAILURE: cube was picked but final place error is too large.")

    print()
    print("Done: real pick-place test finished.")


def main():
    try:
        run_main()
    except KeyboardInterrupt:
        error = "Interrupted by user."
        print()
        print("=" * 80)
        print("PICK-PLACE SCRIPT INTERRUPTED")
        write_error_summary(SCENE_CONFIG_PATH, OUTPUT_SUMMARY, error)
    except Exception:
        error = traceback.format_exc()
        print()
        print("=" * 80)
        print("PICK-PLACE SCRIPT ERROR")
        print(error)
        write_error_summary(SCENE_CONFIG_PATH, OUTPUT_SUMMARY, error)
    finally:
        global RECORDER
        if RECORDER is not None:
            try:
                if not (RECORDER.out_dir / "metadata.json").exists():
                    summary_payload = load_json(OUTPUT_SUMMARY) if OUTPUT_SUMMARY.exists() else {
                        "status": "error",
                        "place_success": False,
                    }
                    RECORDER.write_metadata(summary_payload)
                RECORDER.close()
            except Exception as exc:
                print(f"WARNING: failed to close demo recorder cleanly: {exc}")
        print("Closing Isaac Sim...")
        simulation_app.close()


if __name__ == "__main__":
    main()
