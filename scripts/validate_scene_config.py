import json
import math
from pathlib import Path


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
SCENE_CONFIG_PATH = PROJECT_DIR / "configs" / "generated_scene_config.json"


EPS = 1e-4
TABLE_MARGIN = 0.02
OBJECT_MARGIN = 0.02
TARGET_MARGIN = 0.08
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


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def xy_distance(p1, p2) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def add_error(errors, message):
    errors.append(message)


def get_table_bounds(scene: dict):
    center = scene["table"]["center"]
    size = scene["table"]["size"]

    x_min = center[0] - size[0] / 2.0
    x_max = center[0] + size[0] / 2.0
    y_min = center[1] - size[1] / 2.0
    y_max = center[1] + size[1] / 2.0

    return x_min, x_max, y_min, y_max


def get_table_height(scene: dict):
    center = scene["table"]["center"]
    size = scene["table"]["size"]
    return center[2] + size[2] / 2.0


def validate_required_fields(scene: dict, errors: list):
    for field in ["task_id", "instruction", "seed", "table", "objects", "goal"]:
        if field not in scene:
            add_error(errors, f"Missing required field: {field}")

    if "table" in scene:
        for field in ["center", "size"]:
            if field not in scene["table"]:
                add_error(errors, f"Missing table field: {field}")

    if "goal" in scene:
        for field in ["target_object", "target_region", "target_position"]:
            if field not in scene["goal"]:
                add_error(errors, f"Missing goal field: {field}")


def validate_objects(scene: dict, errors: list):
    objects = scene.get("objects", [])

    if len(objects) != 2:
        add_error(errors, f"MVP expects exactly 2 objects, got {len(objects)}")

    names = set()
    for i, obj in enumerate(objects):
        for field in ["name", "type", "color", "size", "position"]:
            if field not in obj:
                add_error(errors, f"Object {i} missing field: {field}")

        name = obj.get("name")
        if name in names:
            add_error(errors, f"Duplicate object name: {name}")
        names.add(name)

        if obj.get("type") != "cube":
            add_error(errors, f"Unsupported object type: {obj.get('type')}")

        size = obj.get("size", [])
        if len(size) != 3:
            add_error(errors, f"Object {name} size must have length 3")

        pos = obj.get("position", [])
        if len(pos) != 3:
            add_error(errors, f"Object {name} position must have length 3")


def validate_object_table_bounds(scene: dict, errors: list):
    x_min, x_max, y_min, y_max = get_table_bounds(scene)
    table_height = get_table_height(scene)

    for obj in scene["objects"]:
        name = obj["name"]
        pos = obj["position"]
        size = obj["size"]

        half_x = size[0] / 2.0
        half_y = size[1] / 2.0
        expected_z = table_height + size[2] / 2.0

        if pos[0] - half_x < x_min + TABLE_MARGIN:
            add_error(errors, f"{name} is too close to / outside left table bound")
        if pos[0] + half_x > x_max - TABLE_MARGIN:
            add_error(errors, f"{name} is too close to / outside right table bound")
        if pos[1] - half_y < y_min + TABLE_MARGIN:
            add_error(errors, f"{name} is too close to / outside lower table bound")
        if pos[1] + half_y > y_max - TABLE_MARGIN:
            add_error(errors, f"{name} is too close to / outside upper table bound")

        if abs(pos[2] - expected_z) > 1e-3:
            add_error(
                errors,
                f"{name} has wrong z height: got {pos[2]}, expected {expected_z}",
            )


def validate_object_overlap(scene: dict, errors: list):
    objects = scene["objects"]

    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            obj_i = objects[i]
            obj_j = objects[j]

            pi = obj_i["position"]
            pj = obj_j["position"]

            # 第一版只支持 cube，用 xy 中心距离近似检查
            min_dist = obj_i["size"][0] / 2.0 + obj_j["size"][0] / 2.0 + OBJECT_MARGIN
            dist = xy_distance(pi, pj)

            if dist < min_dist:
                add_error(
                    errors,
                    f"Objects overlap or too close: {obj_i['name']} and {obj_j['name']}, distance={dist:.4f}, min={min_dist:.4f}",
                )


def validate_target(scene: dict, errors: list):
    goal = scene["goal"]
    target_object = goal["target_object"]
    target_region = goal["target_region"]
    target_position = goal["target_position"]

    names = [obj["name"] for obj in scene["objects"]]
    if target_object not in names:
        add_error(errors, f"target_object not found in objects: {target_object}")

    x_min, x_max, y_min, y_max = get_table_bounds(scene)

    tx, ty, tz = target_position

    if not (x_min + TABLE_MARGIN <= tx <= x_max - TABLE_MARGIN):
        add_error(errors, f"target_position x out of table bounds: {tx}")
    if not (y_min + TABLE_MARGIN <= ty <= y_max - TABLE_MARGIN):
        add_error(errors, f"target_position y out of table bounds: {ty}")

    if target_region not in ALLOWED_REGIONS:
        add_error(
            errors,
            f"target_region must be one of {sorted(ALLOWED_REGIONS)}, got {target_region!r}",
        )
    else:
        rx_min, rx_max, ry_min, ry_max = REGION_BOUNDS[target_region]
        if not (rx_min - EPS <= tx <= rx_max + EPS):
            add_error(
                errors,
                f"target_position x={tx} is outside {target_region} bounds [{rx_min}, {rx_max}]",
            )
        if not (ry_min - EPS <= ty <= ry_max + EPS):
            add_error(
                errors,
                f"target_position y={ty} is outside {target_region} bounds [{ry_min}, {ry_max}]",
            )

    # target z 高度应和 cube 中心高度一致
    target_obj = None
    for obj in scene["objects"]:
        if obj["name"] == target_object:
            target_obj = obj
            break

    if target_obj is not None:
        expected_z = get_table_height(scene) + target_obj["size"][2] / 2.0
        if abs(tz - expected_z) > 1e-3:
            add_error(
                errors,
                f"target_position has wrong z: got {tz}, expected {expected_z}",
            )

    # target_position 不能和任何物体太近
    for obj in scene["objects"]:
        dist = xy_distance(target_position, obj["position"])
        min_dist = obj["size"][0] / 2.0 + TARGET_MARGIN
        if dist < min_dist:
            add_error(
                errors,
                f"target_position too close to object {obj['name']}: distance={dist:.4f}, min={min_dist:.4f}",
            )


def validate_scene(scene: dict) -> dict:
    errors = []
    warnings = []

    validate_required_fields(scene, errors)

    # 如果关键字段缺失，后面的检查可能会 KeyError，直接返回
    if errors:
        return {
            "ok": False,
            "errors": errors,
            "warnings": warnings,
        }

    validate_objects(scene, errors)
    if errors:
        return {
            "ok": False,
            "errors": errors,
            "warnings": warnings,
        }

    validate_object_table_bounds(scene, errors)
    validate_object_overlap(scene, errors)
    validate_target(scene, errors)

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }


def main():
    scene = load_json(SCENE_CONFIG_PATH)
    result = validate_scene(scene)

    print(json.dumps(result, indent=2))

    if not result["ok"]:
        raise SystemExit("Scene config validation failed.")

    print("Scene config validation passed.")


if __name__ == "__main__":
    main()
