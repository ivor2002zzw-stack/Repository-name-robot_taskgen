import argparse
import json
import math
import random
import re
from pathlib import Path


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
TASK_TEMPLATE_PATH = PROJECT_DIR / "configs" / "debug_task_template.json"
OUTPUT_SCENE_CONFIG_PATH = PROJECT_DIR / "configs" / "generated_scene_config.json"


TABLE_CENTER = [0.5, 0.0, 0.35]
TABLE_SIZE = [0.8, 0.6, 0.05]

CUBE_SIZE = 0.05

# 为了避免方块靠桌边，采样区域比桌面略小
SAMPLE_X_MIN = 0.35
SAMPLE_X_MAX = 0.60
SAMPLE_Y_MIN = -0.25
SAMPLE_Y_MAX = 0.05

# 真实 Franka 抓取验证用 workspace。
# 目标对象由 goal.target_object 匹配得到，不硬编码 red；当前 debug task 里它是 red cube。
# y 下限使用 -0.25，以继续满足现有 validator 的桌面边界检查。
TARGET_SAMPLE_X_MIN = 0.46
TARGET_SAMPLE_X_MAX = 0.56
TARGET_SAMPLE_Y_MIN = -0.25
TARGET_SAMPLE_Y_MAX = -0.18

# 非目标物体仍随机，但避开目标抓取通道，减少 approach/close 时挡住 gripper。
DISTRACTOR_SAMPLE_X_MIN = 0.38
DISTRACTOR_SAMPLE_X_MAX = 0.62
DISTRACTOR_SAMPLE_Y_MIN = -0.10
DISTRACTOR_SAMPLE_Y_MAX = 0.05

ALLOWED_REGIONS = {
    "right_side",
    "left_side",
    "front_side",
    "back_side",
    "center",
}

REGION_BOUNDS = {
    "right_side": (0.58, 0.75, -0.20, 0.07),
    "left_side": (0.25, 0.42, -0.20, 0.07),
    "front_side": (0.38, 0.62, -0.25, -0.12),
    "back_side": (0.38, 0.62, 0.08, 0.20),
    "center": (0.43, 0.57, -0.10, 0.05),
}

OBJECT_MARGIN = 0.06
TARGET_MARGIN = 0.10
MAX_SAMPLE_TRIES = 1000


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def table_height() -> float:
    return TABLE_CENTER[2] + TABLE_SIZE[2] / 2.0


def cube_center_z() -> float:
    return table_height() + CUBE_SIZE / 2.0


def xy_distance(p1, p2) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def sample_xy(rng: random.Random, x_min, x_max, y_min, y_max):
    return [
        rng.uniform(x_min, x_max),
        rng.uniform(y_min, y_max),
    ]


def is_far_enough(candidate_xy, existing_xy_list, min_dist):
    for xy in existing_xy_list:
        if xy_distance(candidate_xy, xy) < min_dist:
            return False
    return True


def find_target_object_index(task_objects, target_object_spec):
    target_type = target_object_spec["type"]
    target_color = target_object_spec["color"]

    matches = []
    for i, obj in enumerate(task_objects):
        if obj["type"] == target_type and obj["color"] == target_color:
            matches.append(i)

    if len(matches) != 1:
        raise ValueError(
            f"Target object spec is not unique in task template. Spec={target_object_spec}, matches={matches}"
        )

    return matches[0]


def sample_object_xy_in_range(rng: random.Random, existing_xy_list, min_dist, x_min, x_max, y_min, y_max):
    for _try in range(MAX_SAMPLE_TRIES):
        xy = sample_xy(rng, x_min, x_max, y_min, y_max)

        if is_far_enough(xy, existing_xy_list, min_dist):
            return xy

    raise RuntimeError("Failed to sample non-overlapping object position.")


def sample_object_positions(rng: random.Random, task_objects, target_object_spec):
    target_index = find_target_object_index(task_objects, target_object_spec)
    positions_xy = [None] * len(task_objects)
    existing_xy = []
    min_dist = CUBE_SIZE + OBJECT_MARGIN

    target_xy = sample_object_xy_in_range(
        rng,
        existing_xy,
        min_dist,
        TARGET_SAMPLE_X_MIN,
        TARGET_SAMPLE_X_MAX,
        TARGET_SAMPLE_Y_MIN,
        TARGET_SAMPLE_Y_MAX,
    )
    positions_xy[target_index] = target_xy
    existing_xy.append(target_xy)

    for i, _obj in enumerate(task_objects):
        if i == target_index:
            continue

        xy = sample_object_xy_in_range(
            rng,
            existing_xy,
            min_dist,
            DISTRACTOR_SAMPLE_X_MIN,
            DISTRACTOR_SAMPLE_X_MAX,
            DISTRACTOR_SAMPLE_Y_MIN,
            DISTRACTOR_SAMPLE_Y_MAX,
        )
        positions_xy[i] = xy
        existing_xy.append(xy)

    z = cube_center_z()
    return [[xy[0], xy[1], z] for xy in positions_xy]


def sample_target_position_by_region(region: str, rng: random.Random, existing_object_positions):
    if region not in ALLOWED_REGIONS:
        raise ValueError(
            f"Unsupported target_region={region!r}. Expected one of {sorted(ALLOWED_REGIONS)}."
        )

    object_xy_list = [[p[0], p[1]] for p in existing_object_positions]
    min_dist = CUBE_SIZE + TARGET_MARGIN
    x_min, x_max, y_min, y_max = REGION_BOUNDS[region]

    for _try in range(MAX_SAMPLE_TRIES):
        xy = sample_xy(rng, x_min, x_max, y_min, y_max)

        if is_far_enough(xy, object_xy_list, min_dist):
            return [xy[0], xy[1], cube_center_z()]

    raise RuntimeError(
        f"Failed to sample valid target_position for region={region!r} "
        f"within bounds x=[{x_min}, {x_max}], y=[{y_min}, {y_max}] "
        f"after {MAX_SAMPLE_TRIES} tries."
    )


def sample_target_position(rng: random.Random, object_positions):
    return sample_target_position_by_region("right_side", rng, object_positions)


def make_object_name(obj: dict, index: int) -> str:
    color = obj["color"]
    obj_type = obj["type"]
    return f"{color}_{obj_type}_{index}"


def find_target_object_name(scene_objects, target_object_spec):
    target_type = target_object_spec["type"]
    target_color = target_object_spec["color"]

    matches = []
    for obj in scene_objects:
        if obj["type"] == target_type and obj["color"] == target_color:
            matches.append(obj["name"])

    if len(matches) != 1:
        raise ValueError(
            f"Target object is not unique. Spec={target_object_spec}, matches={matches}"
        )

    return matches[0]



def is_llm_style_task_template(task: dict) -> bool:
    """
    Detect Phase 7 LLM-style semantic task templates.

    Expected high-level schema:
      - instruction: str
      - objects: [{"type": "cube", "color": "..."}]
      - goal.target_object: "red cube"
      - goal.target_region: one of right_side, left_side, front_side, back_side, center

    This format intentionally does not contain object positions or target_position.
    """
    if not isinstance(task, dict):
        return False

    if "instruction" not in task or "objects" not in task or "goal" not in task:
        return False

    goal = task.get("goal", {})
    target_object = goal.get("target_object")

    if not isinstance(target_object, str):
        return False

    # Existing debug template uses dict target_object:
    # {"type": "cube", "color": "red"}
    # LLM-style template uses string target_object:
    # "red cube"
    return True


def parse_semantic_target_object(target_object_text: str) -> dict:
    """
    Convert strings like "red cube" or "red block" into the original sampler format:
      {"type": "cube", "color": "red"}
    """
    if not isinstance(target_object_text, str):
        raise ValueError(
            f"LLM-style goal.target_object must be a string, got {type(target_object_text)}"
        )

    text = target_object_text.strip().lower()
    tokens = re.split(r"\s+", text)

    allowed_colors = {"red", "blue", "green", "yellow"}
    allowed_types = {"cube", "block"}

    color = None
    obj_type = None

    for token in tokens:
        if token in allowed_colors:
            color = token
        if token in allowed_types:
            obj_type = token

    if color is None:
        raise ValueError(
            f"Could not parse color from LLM-style goal.target_object={target_object_text!r}"
        )

    if obj_type is None:
        obj_type = "cube"

    # User-facing instruction may say "block", but this MVP's geometry is cube.
    if obj_type == "block":
        obj_type = "cube"

    return {
        "type": obj_type,
        "color": color,
    }


def convert_llm_style_task_template(task: dict) -> dict:
    """
    Convert Phase 7 LLM-style semantic template to the existing debug-template schema.

    Important:
    - Do not trust or copy any LLM-generated object position.
    - Do not trust or copy any LLM-generated target_position.
    - Existing sampler still generates positions, sizes, concrete names, and target_position.
    """
    if not is_llm_style_task_template(task):
        return task

    objects = task.get("objects", [])
    if not isinstance(objects, list) or len(objects) != 2:
        raise ValueError("LLM-style MVP expects exactly 2 objects.")

    converted_objects = []
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError(f"Each LLM-style object must be a dict, got: {obj!r}")

        obj_type = str(obj.get("type", "cube")).strip().lower()
        color = str(obj.get("color", "")).strip().lower()

        if obj_type == "block":
            obj_type = "cube"

        if obj_type != "cube":
            raise ValueError(f"This MVP only supports cube objects, got: {obj_type!r}")

        if color not in {"red", "blue", "green", "yellow"}:
            raise ValueError(f"Unsupported object color in LLM-style template: {color!r}")

        # Only keep semantic fields. Drop position / size / target_position if present.
        converted_objects.append(
            {
                "type": obj_type,
                "color": color,
            }
        )

    goal = task.get("goal", {})
    target_spec = parse_semantic_target_object(goal.get("target_object"))

    converted = {
        "task_id": task.get("task_id", "llm_style_task"),
        "task_type": task.get("task_type", "pick_place"),
        "instruction": task["instruction"],
        "seed": int(task.get("seed", 0)),
        "objects": converted_objects,
        "goal": {
            "target_object": target_spec,
            "target_region": goal.get("target_region", "right_side"),
        },
    }

    return converted

def validate_task_template(task: dict):
    if task.get("task_type") != "pick_place":
        raise ValueError("Only task_type='pick_place' is supported in this MVP.")

    if "objects" not in task or len(task["objects"]) != 2:
        raise ValueError("This MVP expects exactly 2 objects.")

    colors = []
    for obj in task["objects"]:
        if obj.get("type") != "cube":
            raise ValueError("This MVP only supports cube objects.")
        if "color" not in obj:
            raise ValueError("Each object must have a color.")
        colors.append(obj["color"])

    # 第一版避免颜色重复，否则 target_object 可能不唯一
    if len(colors) != len(set(colors)):
        raise ValueError(f"Duplicate object colors are not allowed in MVP: {colors}")

    goal = task.get("goal", {})
    target_region = goal.get("target_region")
    if target_region not in ALLOWED_REGIONS:
        raise ValueError(
            f"Unsupported target_region={target_region!r}. Expected one of {sorted(ALLOWED_REGIONS)}."
        )

    target = goal.get("target_object")
    if not target:
        raise ValueError("goal.target_object is required.")


def generate_scene_config(task: dict) -> dict:
    validate_task_template(task)

    seed = int(task.get("seed", 0))
    rng = random.Random(seed)

    object_positions = sample_object_positions(
        rng,
        task["objects"],
        task["goal"]["target_object"],
    )

    scene_objects = []
    for i, obj in enumerate(task["objects"]):
        name = make_object_name(obj, i)

        scene_objects.append(
            {
                "name": name,
                "type": obj["type"],
                "color": obj["color"],
                "size": [CUBE_SIZE, CUBE_SIZE, CUBE_SIZE],
                "position": object_positions[i],
            }
        )

    target_object_name = find_target_object_name(
        scene_objects,
        task["goal"]["target_object"],
    )

    target_position = sample_target_position_by_region(
        task["goal"]["target_region"],
        rng,
        object_positions,
    )

    scene_config = {
        "task_id": task["task_id"],
        "instruction": task["instruction"],
        "seed": seed,
        "table": {
            "center": TABLE_CENTER,
            "size": TABLE_SIZE,
            "height": table_height(),
        },
        "objects": scene_objects,
        "goal": {
            "target_object": target_object_name,
            "target_region": task["goal"]["target_region"],
            "target_position": target_position,
        },
        "camera": {
            "type": "viewport_topdown",
            "output_image": "outputs/generated_scene_rgb.png",
        },
    }

    return scene_config


def main():
    parser = argparse.ArgumentParser(
        description="Generate sampled scene config from a task template."
    )
    parser.add_argument(
        "--template",
        type=str,
        default=str(TASK_TEMPLATE_PATH),
        help="Input task template JSON. Supports original debug template and Phase 7 LLM-style semantic template.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_SCENE_CONFIG_PATH),
        help="Output scene config JSON path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed used by the program sampler.",
    )
    args = parser.parse_args()

    template_path = Path(args.template)
    output_path = Path(args.output)

    if not template_path.is_absolute():
        template_path = PROJECT_DIR / template_path
    if not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path

    task = load_json(template_path)
    task = convert_llm_style_task_template(task)

    if args.seed is not None:
        task["seed"] = int(args.seed)

    scene_config = generate_scene_config(task)
    save_json(scene_config, output_path)

    print(f"Generated scene config: {output_path}")
    print(json.dumps(scene_config, indent=2))


if __name__ == "__main__":
    main()
