#!/usr/bin/env python3
"""
Validate one recorded real pick-place demo folder.

Example:
  python3 scripts/validate_demo.py --demo_dir outputs/demos/demo_000000

Checks:
  - metadata.json / states.jsonl / actions.jsonl exist
  - JSON lines are readable
  - states/actions line counts match metadata["num_frames"]
  - frame and sim_step are aligned and monotonic
  - required fields exist
  - no NaN / Inf values
  - required phase labels are present
  - metadata final_object_position matches final recorded target object position
  - metadata place_xy_error matches recomputed XY error
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List


REQUIRED_PHASES = [
    "reset",
    "above_pick",
    "grasp",
    "close_gripper",
    "lift",
    "move_to_place",
    "place_down",
    "open_gripper",
    "retreat",
    "settle",
    "done",
]

REQUIRED_METADATA_KEYS = [
    "demo_id",
    "scene_path",
    "seed",
    "instruction",
    "target_object",
    "target_position",
    "success",
    "grasp_status",
    "best_grasp_candidate_id",
    "grasp_final_z_delta",
    "place_success",
    "place_xy_error",
    "num_frames",
    "created_by_script",
    "demo_record_every_n_steps",
    "final_object_position",
]

REQUIRED_STATE_KEYS = [
    "frame",
    "sim_step",
    "phase",
    "joint_positions",
    "joint_velocities",
    "gripper_joints",
    "end_effector_position",
    "end_effector_orientation_wxyz",
    "objects",
]

REQUIRED_ACTION_KEYS = [
    "frame",
    "sim_step",
    "phase",
    "target_end_effector_position",
    "target_end_effector_orientation",
    "gripper_target",
    "candidate_id",
]


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                raise ValueError(f"{path} has empty line at line {line_idx}")
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} invalid JSON at line {line_idx}: {exc}") from exc
    return rows


def is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def check_no_nan_inf(value: Any, path: str, errors: List[str]) -> None:
    if is_number(value):
        if not math.isfinite(float(value)):
            errors.append(f"Non-finite number at {path}: {value}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            check_no_nan_inf(v, f"{path}[{i}]", errors)
    elif isinstance(value, dict):
        for k, v in value.items():
            check_no_nan_inf(v, f"{path}.{k}", errors)


def xy_error(a: Iterable[float], b: Iterable[float]) -> float:
    aa = list(a)
    bb = list(b)
    return math.dist(aa[:2], bb[:2])


def almost_equal_list(a: List[float], b: List[float], tol: float = 1e-5) -> bool:
    if len(a) != len(b):
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def validate_demo(demo_dir: Path, require_success: bool = False) -> int:
    errors: List[str] = []
    warnings: List[str] = []

    metadata_path = demo_dir / "metadata.json"
    states_path = demo_dir / "states.jsonl"
    actions_path = demo_dir / "actions.jsonl"
    frames_dir = demo_dir / "frames"

    for p in [metadata_path, states_path, actions_path]:
        if not p.exists():
            errors.append(f"Missing required file: {p}")

    if not frames_dir.exists():
        warnings.append(f"Missing frames directory: {frames_dir}")

    if errors:
        print_report(demo_dir, None, [], [], errors, warnings)
        return 1

    try:
        meta = load_json(metadata_path)
        states = load_jsonl(states_path)
        actions = load_jsonl(actions_path)
    except Exception as exc:
        errors.append(str(exc))
        print_report(demo_dir, None, [], [], errors, warnings)
        return 1

    for key in REQUIRED_METADATA_KEYS:
        if key not in meta:
            errors.append(f"metadata missing key: {key}")

    for i, row in enumerate(states):
        for key in REQUIRED_STATE_KEYS:
            if key not in row:
                errors.append(f"states[{i}] missing key: {key}")

    for i, row in enumerate(actions):
        for key in REQUIRED_ACTION_KEYS:
            if key not in row:
                errors.append(f"actions[{i}] missing key: {key}")

    check_no_nan_inf(meta, "metadata", errors)
    for i, row in enumerate(states):
        check_no_nan_inf(row, f"states[{i}]", errors)
    for i, row in enumerate(actions):
        check_no_nan_inf(row, f"actions[{i}]", errors)

    n_meta = meta.get("num_frames")
    if not isinstance(n_meta, int):
        errors.append(f"metadata num_frames should be int, got: {type(n_meta).__name__}")
    else:
        if len(states) != n_meta:
            errors.append(f"states line count {len(states)} != metadata num_frames {n_meta}")
        if len(actions) != n_meta:
            errors.append(f"actions line count {len(actions)} != metadata num_frames {n_meta}")

    if len(states) != len(actions):
        errors.append(f"states line count {len(states)} != actions line count {len(actions)}")

    n = min(len(states), len(actions))
    for i in range(n):
        s = states[i]
        a = actions[i]

        if s.get("frame") != i:
            errors.append(f"states[{i}].frame = {s.get('frame')} but expected {i}")
        if a.get("frame") != i:
            errors.append(f"actions[{i}].frame = {a.get('frame')} but expected {i}")

        if s.get("frame") != a.get("frame"):
            errors.append(f"frame mismatch at row {i}: state={s.get('frame')} action={a.get('frame')}")
        if s.get("sim_step") != a.get("sim_step"):
            errors.append(f"sim_step mismatch at row {i}: state={s.get('sim_step')} action={a.get('sim_step')}")
        if s.get("phase") != a.get("phase"):
            errors.append(f"phase mismatch at row {i}: state={s.get('phase')} action={a.get('phase')}")

        if i > 0:
            prev_step = states[i - 1].get("sim_step")
            cur_step = s.get("sim_step")
            if isinstance(prev_step, int) and isinstance(cur_step, int):
                if cur_step <= prev_step:
                    errors.append(f"sim_step is not strictly increasing at row {i}: {prev_step} -> {cur_step}")

                record_every = meta.get("demo_record_every_n_steps", 1)
                if isinstance(record_every, int) and record_every > 0:
                    step_delta = cur_step - prev_step
                    # Downsampled demos usually advance by record_every.
                    # The final forced "done" frame may have a smaller delta,
                    # so allow deltas in [1, record_every].
                    if step_delta < 1 or step_delta > record_every:
                        errors.append(
                            f"unexpected sim_step delta at row {i}: {step_delta}; "
                            f"expected 1..{record_every} for demo_record_every_n_steps={record_every}"
                        )

    phase_counts = Counter(s.get("phase") for s in states)

    missing_phases = [p for p in REQUIRED_PHASES if phase_counts.get(p, 0) == 0]
    if missing_phases:
        errors.append(f"missing required phases: {missing_phases}")

    if states:
        if states[-1].get("phase") != "done":
            warnings.append(f"last state phase is {states[-1].get('phase')}, expected done")
        if actions[-1].get("phase") != "done":
            warnings.append(f"last action phase is {actions[-1].get('phase')}, expected done")

    if require_success and not bool(meta.get("success")):
        errors.append("require_success is set but metadata success is false")

    target_object = meta.get("target_object")
    target_position = meta.get("target_position")
    final_position = meta.get("final_object_position")

    if states and target_object:
        final_objects = states[-1].get("objects", {})
        if target_object not in final_objects:
            errors.append(f"last state objects missing target object: {target_object}")
        else:
            recorded_final = final_objects[target_object].get("position")
            if final_position is not None and recorded_final is not None:
                if not almost_equal_list(list(final_position), list(recorded_final), tol=2e-4):
                    errors.append(
                        "metadata final_object_position does not match last state target object position: "
                        f"metadata={final_position}, last_state={recorded_final}"
                    )

    if target_position is not None and final_position is not None and meta.get("place_xy_error") is not None:
        recomputed = xy_error(target_position, final_position)
        stored = float(meta["place_xy_error"])
        if abs(recomputed - stored) > 1e-5:
            errors.append(
                f"place_xy_error mismatch: metadata={stored}, recomputed={recomputed}, diff={abs(recomputed - stored)}"
            )

    print_report(demo_dir, meta, states, actions, errors, warnings)
    return 1 if errors else 0


def print_report(
    demo_dir: Path,
    meta: Dict[str, Any] | None,
    states: List[Dict[str, Any]],
    actions: List[Dict[str, Any]],
    errors: List[str],
    warnings: List[str],
) -> None:
    print("=" * 80)
    print("Demo validation report")
    print("=" * 80)
    print("demo_dir:", demo_dir)

    if meta is not None:
        print("demo_id:", meta.get("demo_id"))
        print("scene_path:", meta.get("scene_path"))
        print("instruction:", meta.get("instruction"))
        print("success:", meta.get("success"))
        print("grasp_status:", meta.get("grasp_status"))
        print("best_grasp_candidate_id:", meta.get("best_grasp_candidate_id"))
        print("place_success:", meta.get("place_success"))
        print("place_xy_error:", meta.get("place_xy_error"))
        print("metadata num_frames:", meta.get("num_frames"))
        print("demo_record_every_n_steps:", meta.get("demo_record_every_n_steps"))

    print("states lines:", len(states))
    print("actions lines:", len(actions))

    if states:
        phase_counts = Counter(s.get("phase") for s in states)
        print()
        print("Phase counts:")
        for phase, count in phase_counts.most_common():
            print(f"  {phase}: {count}")

        print()
        print("first frame:", states[0].get("frame"))
        print("last frame:", states[-1].get("frame"))
        print("last phase:", states[-1].get("phase"))

    if warnings:
        print()
        print("Warnings:")
        for w in warnings:
            print("  [WARN]", w)

    if errors:
        print()
        print("Errors:")
        for e in errors[:80]:
            print("  [ERROR]", e)
        if len(errors) > 80:
            print(f"  ... {len(errors) - 80} more errors")
        print()
        print("VALIDATION: FAILED")
    else:
        print()
        print("VALIDATION: PASSED")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo_dir",
        type=Path,
        default=Path("outputs/demos/demo_000000"),
        help="Path to one demo folder.",
    )
    parser.add_argument(
        "--require_success",
        action="store_true",
        help="Fail validation if metadata success is false.",
    )
    args = parser.parse_args()

    raise SystemExit(validate_demo(args.demo_dir, require_success=args.require_success))


if __name__ == "__main__":
    main()
