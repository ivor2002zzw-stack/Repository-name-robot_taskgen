import argparse
import json
from pathlib import Path
from collections import Counter

ALLOWED_REGIONS = {"right_side", "left_side", "front_side"}
DISABLED_REGIONS = {"back_side", "center"}

ALLOWED_TASK_TYPES = {"pick_place"}
ALLOWED_OBJECT_TYPES = {"cube"}
ALLOWED_COLORS = {
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "purple",
    "white",
    "black",
}

REGION_KEYWORDS = {
    "right_side": ["right", "right side", "right_side"],
    "left_side": ["left", "left side", "left_side"],
    "front_side": ["front", "front side", "front_side"],
    "back_side": ["back", "back side", "back_side"],
    "center": ["center", "middle", "centre"],
}

FORBIDDEN_KEYS = {
    "position",
    "positions",
    "target_position",
    "object_position",
    "object_positions",
    "pose",
    "poses",
    "joint",
    "joints",
    "action",
    "actions",
    "trajectory",
    "waypoints",
}


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return None, [f"invalid_json: {e}"]


def find_forbidden_keys(obj, prefix=""):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{prefix}.{k}" if prefix else k
            if k in FORBIDDEN_KEYS:
                hits.append(key_path)
            hits.extend(find_forbidden_keys(v, key_path))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(find_forbidden_keys(v, f"{prefix}[{i}]"))
    return hits


def normalize_target_object(target_object):
    if isinstance(target_object, dict):
        return target_object.get("type"), target_object.get("color")
    if isinstance(target_object, str):
        parts = target_object.lower().replace("_", " ").split()
        color = None
        obj_type = None
        for p in parts:
            if p in ALLOWED_COLORS:
                color = p
            if p in ALLOWED_OBJECT_TYPES:
                obj_type = p
        return obj_type, color
    return None, None


def object_exists(objects, obj_type, color):
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        if obj.get("type") == obj_type and obj.get("color") == color:
            return True
    return False


def instruction_region_conflict(instruction, target_region):
    text = instruction.lower().replace("-", " ").replace("_", " ")

    mentioned = set()
    for region, kws in REGION_KEYWORDS.items():
        for kw in kws:
            if kw.replace("_", " ") in text:
                mentioned.add(region)

    stable_mentions = mentioned & ALLOWED_REGIONS
    disabled_mentions = mentioned & DISABLED_REGIONS

    errors = []

    if disabled_mentions:
        errors.append(
            "instruction_mentions_disabled_region: "
            + ",".join(sorted(disabled_mentions))
        )

    if stable_mentions and target_region not in stable_mentions:
        errors.append(
            "instruction_region_conflict: "
            f"instruction_mentions={sorted(stable_mentions)}, "
            f"target_region={target_region}"
        )

    return errors


def verify_template(data):
    errors = []
    warnings = []

    if not isinstance(data, dict):
        return ["template_is_not_object"], warnings

    forbidden = find_forbidden_keys(data)
    if forbidden:
        errors.append("forbidden_keys_present: " + ", ".join(forbidden))

    required_top = ["task_id", "instruction", "objects", "goal"]
    for k in required_top:
        if k not in data:
            errors.append(f"missing_required_key: {k}")

    if errors:
        return errors, warnings

    task_type = data.get("task_type")
    if task_type is None:
        task_type = "pick_place"
        data["task_type"] = task_type
        warnings.append("missing_task_type_assumed_pick_place")

    if task_type not in ALLOWED_TASK_TYPES:
        errors.append(f"invalid_task_type: {task_type}")

    instruction = data.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        errors.append("invalid_instruction")

    objects = data.get("objects")
    if not isinstance(objects, list) or len(objects) == 0:
        errors.append("objects_must_be_nonempty_list")
        objects = []

    for i, obj in enumerate(objects):
        if not isinstance(obj, dict):
            errors.append(f"objects[{i}]_not_object")
            continue

        obj_type = obj.get("type")
        color = obj.get("color")

        if obj_type not in ALLOWED_OBJECT_TYPES:
            errors.append(f"objects[{i}].invalid_type: {obj_type}")

        if color not in ALLOWED_COLORS:
            errors.append(f"objects[{i}].invalid_color: {color}")

    goal = data.get("goal")
    if not isinstance(goal, dict):
        errors.append("goal_must_be_object")
        return errors, warnings

    if "target_object" not in goal:
        errors.append("goal.missing_target_object")

    if "target_region" not in goal:
        errors.append("goal.missing_target_region")

    target_region = goal.get("target_region")
    if target_region not in ALLOWED_REGIONS:
        errors.append(
            f"invalid_or_disabled_target_region: {target_region}. "
            f"allowed={sorted(ALLOWED_REGIONS)}"
        )

    target_type, target_color = normalize_target_object(goal.get("target_object"))
    if not target_type or not target_color:
        errors.append(f"invalid_target_object: {goal.get('target_object')}")
    elif not object_exists(objects, target_type, target_color):
        errors.append(
            f"target_object_not_in_objects: type={target_type}, color={target_color}"
        )

    if isinstance(instruction, str) and isinstance(target_region, str):
        errors.extend(instruction_region_conflict(instruction, target_region))

    colors = [obj.get("color") for obj in objects if isinstance(obj, dict)]
    if len(colors) != len(set(colors)):
        warnings.append("duplicate_object_colors")

    return errors, warnings


def iter_json_files(input_path: Path):
    if input_path.is_file():
        return [input_path]
    return sorted(input_path.rglob("*.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to one template JSON file or a directory of template JSON files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/task_template_verification_summary.json",
    )
    parser.add_argument(
        "--write_valid_list",
        type=str,
        default="outputs/valid_task_templates.txt",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    valid_list_path = Path(args.write_valid_list)

    files = iter_json_files(input_path)

    results = []
    valid_paths = []
    region_counter = Counter()
    task_type_counter = Counter()

    for path in files:
        raw = load_json(path)
        if isinstance(raw, tuple):
            data, load_errors = raw
            errors = load_errors
            warnings = []
        else:
            data = raw
            errors, warnings = verify_template(data)

        ok = len(errors) == 0

        if ok:
            valid_paths.append(str(path))
            region_counter[data["goal"]["target_region"]] += 1
            task_type_counter[data["task_type"]] += 1

        results.append(
            {
                "path": str(path),
                "ok": ok,
                "errors": errors,
                "warnings": warnings,
            }
        )

        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {path}")
        for e in errors:
            print(f"  ERROR: {e}")
        for w in warnings:
            print(f"  WARN: {w}")

    summary = {
        "input": str(input_path),
        "total": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "failed": sum(1 for r in results if not r["ok"]),
        "allowed_regions": sorted(ALLOWED_REGIONS),
        "disabled_regions": sorted(DISABLED_REGIONS),
        "region_counter": dict(region_counter),
        "task_type_counter": dict(task_type_counter),
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    valid_list_path.parent.mkdir(parents=True, exist_ok=True)
    valid_list_path.write_text("\n".join(valid_paths) + ("\n" if valid_paths else ""), encoding="utf-8")

    print()
    print("Task template verification summary")
    print("----------------------------------")
    print("Input:", input_path)
    print("Total:", summary["total"])
    print("Passed:", summary["passed"])
    print("Failed:", summary["failed"])
    print("Region counter:", summary["region_counter"])
    print("Output:", output_path)
    print("Valid list:", valid_list_path)

    if summary["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
