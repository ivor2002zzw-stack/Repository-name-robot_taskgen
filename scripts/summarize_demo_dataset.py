#!/usr/bin/env python3
"""
Summarize and inspect a recorded demo dataset.

This script only reads existing demo files and manifest.json.
It does NOT:
  - run Isaac Sim
  - record new demos
  - modify record_real_pick_place_demo.py
  - modify validate_demo.py
  - modify build_demo_manifest.py
  - modify real grasp / pick-place primitive

Default behavior:
  - Reads outputs/demos/manifest.json
  - Writes outputs/demos/dataset_summary.json
  - Uses official_only filtering by default:
      include only demo_id matching demo_000000, demo_000001, ...
    This excludes demo_stride_5 and backup/demo scratch folders.

Examples:
  python3 scripts/summarize_demo_dataset.py

  python3 scripts/summarize_demo_dataset.py \
    --manifest outputs/demos/manifest.json \
    --output outputs/demos/dataset_summary.json \
    --official_only \
    --print_details

  python3 scripts/summarize_demo_dataset.py \
    --include_all \
    --exclude_demo_ids demo_stride_5
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
OFFICIAL_DEMO_RE = re.compile(r"^demo_\d{6}$")
DEFAULT_MANIFEST = Path("outputs/demos/manifest.json")
DEFAULT_OUTPUT = Path("outputs/demos/dataset_summary.json")
PLACE_XY_THRESHOLD = 0.06

EXPECTED_PHASES = [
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


def log(msg: str) -> None:
    print(msg, flush=True)


def resolve_project_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_DIR.resolve()))
    except Exception:
        return str(path)


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if not math.isfinite(v):
        return None
    return v


def safe_int(x: Any) -> Optional[int]:
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    try:
        return int(x)
    except Exception:
        return None


def read_last_jsonl_row(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    last = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                last = line
    if last is None:
        return None
    try:
        return json.loads(last)
    except Exception:
        return None


def count_jsonl_lines(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def count_phases(states_path: Path) -> Tuple[Counter, Optional[str], Optional[int], Optional[str]]:
    """
    Returns:
      phase_counts, last_phase, line_count, error
    """
    counts: Counter = Counter()
    last_phase = None
    line_count = 0

    if not states_path.exists():
        return counts, None, None, "missing states.jsonl"

    try:
        with states_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    return counts, last_phase, line_count, f"empty line in states.jsonl at line {line_idx}"
                row = json.loads(line)
                phase = row.get("phase")
                counts[phase] += 1
                last_phase = phase
                line_count += 1
    except Exception as exc:
        return counts, last_phase, line_count, str(exc)

    return counts, last_phase, line_count, None


def parse_exclude_demo_ids(values: Optional[List[str]]) -> set[str]:
    out: set[str] = set()
    if not values:
        return out
    for v in values:
        for part in str(v).split(","):
            part = part.strip()
            if part:
                out.add(part)
    return out


def should_include_demo(
    demo: Dict[str, Any],
    *,
    official_only: bool,
    include_all: bool,
    exclude_demo_ids: set[str],
    global_warnings: List[str],
) -> bool:
    demo_id = str(demo.get("demo_id", ""))
    demo_dir = str(demo.get("demo_dir", ""))

    if demo_id in exclude_demo_ids:
        global_warnings.append(f"{demo_id} excluded by --exclude_demo_ids")
        return False

    lower_dir = demo_dir.lower()
    if any(marker in lower_dir for marker in ["_bak", "backup", ".bak"]):
        global_warnings.append(f"{demo_id} excluded because demo_dir looks like backup: {demo_dir}")
        return False

    if include_all:
        return True

    if official_only:
        if OFFICIAL_DEMO_RE.match(demo_id):
            return True
        global_warnings.append(f"{demo_id} excluded by official_only")
        return False

    return True


def summarize_one_demo(
    demo: Dict[str, Any],
    *,
    unusually_short_threshold: Optional[int],
    unusually_long_threshold: Optional[int],
) -> Dict[str, Any]:
    demo_warnings: List[str] = []

    demo_id = demo.get("demo_id")
    demo_dir = demo.get("demo_dir")

    metadata_path = demo.get("metadata_path")
    states_path = demo.get("states_path")
    actions_path = demo.get("actions_path")

    metadata_path_abs = resolve_project_path(Path(metadata_path)) if metadata_path else None
    states_path_abs = resolve_project_path(Path(states_path)) if states_path else None
    actions_path_abs = resolve_project_path(Path(actions_path)) if actions_path else None

    metadata_exists = bool(metadata_path_abs and metadata_path_abs.exists())
    states_exists = bool(states_path_abs and states_path_abs.exists())
    actions_exists = bool(actions_path_abs and actions_path_abs.exists())

    if not metadata_exists:
        demo_warnings.append("missing metadata_path")
    if not states_exists:
        demo_warnings.append("missing states_path")
    if not actions_exists:
        demo_warnings.append("missing actions_path")

    manifest_states_lines = safe_int(demo.get("states_lines"))
    manifest_actions_lines = safe_int(demo.get("actions_lines"))
    manifest_num_frames = safe_int(demo.get("num_frames"))

    counted_states_lines = count_jsonl_lines(states_path_abs) if states_exists and states_path_abs else None
    counted_actions_lines = count_jsonl_lines(actions_path_abs) if actions_exists and actions_path_abs else None

    states_lines = counted_states_lines if counted_states_lines is not None else manifest_states_lines
    actions_lines = counted_actions_lines if counted_actions_lines is not None else manifest_actions_lines
    num_frames = manifest_num_frames

    frame_count_matches = demo.get("frame_count_matches")
    if frame_count_matches is not True:
        demo_warnings.append("frame_count_matches is not true")

    if states_lines is not None and actions_lines is not None and states_lines != actions_lines:
        demo_warnings.append(f"states_lines != actions_lines: {states_lines} vs {actions_lines}")

    if num_frames is not None:
        if states_lines is not None and num_frames != states_lines:
            demo_warnings.append(f"metadata num_frames != states_lines: {num_frames} vs {states_lines}")
        if actions_lines is not None and num_frames != actions_lines:
            demo_warnings.append(f"metadata num_frames != actions_lines: {num_frames} vs {actions_lines}")

    phase_counts, last_phase, phase_line_count, phase_error = (
        count_phases(states_path_abs) if states_exists and states_path_abs else (Counter(), None, None, "missing states.jsonl")
    )
    if phase_error:
        demo_warnings.append(f"phase read error: {phase_error}")

    if last_phase != "done":
        demo_warnings.append(f"last_phase is {last_phase}, expected done")

    missing_phases = [p for p in EXPECTED_PHASES if phase_counts.get(p, 0) == 0]
    if missing_phases:
        demo_warnings.append(f"missing phases: {missing_phases}")

    success = bool(demo.get("success", False))
    place_success = bool(demo.get("place_success", False))
    place_xy_error = safe_float(demo.get("place_xy_error"))

    if not success:
        demo_warnings.append("success is false")
    if not place_success:
        demo_warnings.append("place_success is false")
    if place_xy_error is not None and place_xy_error > PLACE_XY_THRESHOLD:
        demo_warnings.append(f"place_xy_error exceeds threshold {PLACE_XY_THRESHOLD}: {place_xy_error}")
    if place_xy_error is None and success:
        demo_warnings.append("success true but place_xy_error is missing")

    if num_frames is not None:
        if unusually_short_threshold is not None and num_frames < unusually_short_threshold:
            demo_warnings.append(f"unusually short num_frames={num_frames} < {unusually_short_threshold}")
        if unusually_long_threshold is not None and num_frames > unusually_long_threshold:
            demo_warnings.append(f"unusually long num_frames={num_frames} > {unusually_long_threshold}")

    result = {
        "demo_id": demo_id,
        "demo_dir": demo_dir,
        "metadata_path": metadata_path,
        "states_path": states_path,
        "actions_path": actions_path,
        "metadata_exists": metadata_exists,
        "states_exists": states_exists,
        "actions_exists": actions_exists,
        "success": success,
        "status": demo.get("status"),
        "place_success": place_success,
        "place_xy_error": place_xy_error,
        "num_frames": num_frames,
        "stride": demo.get("stride"),
        "seed": demo.get("seed"),
        "scene_path": demo.get("scene_path"),
        "target_object": demo.get("target_object"),
        "best_grasp_candidate_id": demo.get("best_grasp_candidate_id"),
        "grasp_status": demo.get("grasp_status"),
        "grasp_final_z_delta": safe_float(demo.get("grasp_final_z_delta")),
        "frame_count_matches": frame_count_matches,
        "states_lines": states_lines,
        "actions_lines": actions_lines,
        "last_phase": last_phase,
        "phase_counts": dict(phase_counts),
        "warnings": demo_warnings,
    }
    return result


def mean(values: Iterable[float]) -> Optional[float]:
    vals = list(values)
    if not vals:
        return None
    return sum(vals) / len(vals)


def min_demo_by(demos: List[Dict[str, Any]], key: str) -> Optional[str]:
    valid = [d for d in demos if d.get(key) is not None]
    if not valid:
        return None
    return min(valid, key=lambda d: d[key]).get("demo_id")


def max_demo_by(demos: List[Dict[str, Any]], key: str) -> Optional[str]:
    valid = [d for d in demos if d.get(key) is not None]
    if not valid:
        return None
    return max(valid, key=lambda d: d[key]).get("demo_id")


def build_summary(
    *,
    manifest_path: Path,
    output_path: Path,
    official_only: bool,
    include_all: bool,
    exclude_demo_ids: set[str],
    print_details: bool,
) -> Dict[str, Any]:
    manifest = load_json(manifest_path)
    manifest_demos = manifest.get("demos", [])

    global_warnings: List[str] = []

    selected_manifest_demos = []
    for demo in manifest_demos:
        if should_include_demo(
            demo,
            official_only=official_only,
            include_all=include_all,
            exclude_demo_ids=exclude_demo_ids,
            global_warnings=global_warnings,
        ):
            selected_manifest_demos.append(demo)

    # First pass to know frame distribution, then use it for unusual thresholds.
    frame_values_raw = [
        safe_int(d.get("num_frames"))
        for d in selected_manifest_demos
        if safe_int(d.get("num_frames")) is not None
    ]

    unusually_short_threshold = None
    unusually_long_threshold = None
    if frame_values_raw:
        avg_frames_raw = sum(frame_values_raw) / len(frame_values_raw)
        unusually_short_threshold = max(1, int(avg_frames_raw * 0.35))
        unusually_long_threshold = int(avg_frames_raw * 2.5)

    demo_summaries = [
        summarize_one_demo(
            demo,
            unusually_short_threshold=unusually_short_threshold,
            unusually_long_threshold=unusually_long_threshold,
        )
        for demo in selected_manifest_demos
    ]

    num_demos = len(demo_summaries)
    num_success = sum(1 for d in demo_summaries if d.get("success"))
    num_failed = num_demos - num_success
    success_rate = (num_success / num_demos) if num_demos else None

    frame_values = [
        d["num_frames"]
        for d in demo_summaries
        if isinstance(d.get("num_frames"), int)
    ]

    success_place_errors = [
        d["place_xy_error"]
        for d in demo_summaries
        if d.get("success") and d.get("place_xy_error") is not None
    ]

    candidate_hist = Counter()
    for d in demo_summaries:
        candidate = d.get("best_grasp_candidate_id")
        if candidate is None:
            candidate_hist["null"] += 1
        else:
            candidate_hist[str(candidate)] += 1

    phase_counts_total = Counter()
    phase_counts_by_demo: Dict[str, Dict[str, int]] = {}
    for d in demo_summaries:
        pc = Counter(d.get("phase_counts", {}))
        phase_counts_total.update(pc)
        phase_counts_by_demo[str(d.get("demo_id"))] = dict(pc)

    average_phase_counts_per_demo = {}
    if num_demos:
        for phase, count in phase_counts_total.items():
            average_phase_counts_per_demo[phase] = count / num_demos

    for d in demo_summaries:
        for w in d.get("warnings", []):
            global_warnings.append(f"{d.get('demo_id')}: {w}")

    best_place_demo = min_demo_by(
        [d for d in demo_summaries if d.get("place_xy_error") is not None],
        "place_xy_error",
    )
    worst_place_demo = max_demo_by(
        [d for d in demo_summaries if d.get("place_xy_error") is not None],
        "place_xy_error",
    )

    summary = {
        "manifest_path": rel_or_abs(manifest_path),
        "output_path": rel_or_abs(output_path),
        "official_only": official_only and not include_all,
        "include_all": include_all,
        "excluded_demo_ids": sorted(exclude_demo_ids),
        "num_manifest_demos": len(manifest_demos),
        "num_demos": num_demos,
        "num_success": num_success,
        "num_failed": num_failed,
        "success_rate": success_rate,
        "total_frames": sum(frame_values),
        "average_num_frames": mean(frame_values),
        "min_num_frames": min(frame_values) if frame_values else None,
        "max_num_frames": max(frame_values) if frame_values else None,
        "shortest_demo": min_demo_by(demo_summaries, "num_frames"),
        "longest_demo": max_demo_by(demo_summaries, "num_frames"),
        "average_place_xy_error_success_only": mean(success_place_errors),
        "min_place_xy_error_success_only": min(success_place_errors) if success_place_errors else None,
        "max_place_xy_error_success_only": max(success_place_errors) if success_place_errors else None,
        "best_place_demo": best_place_demo,
        "worst_place_demo": worst_place_demo,
        "best_grasp_candidate_id_histogram": dict(sorted(candidate_hist.items(), key=lambda kv: kv[0])),
        "phase_counts_total": dict(phase_counts_total),
        "phase_counts_by_demo": phase_counts_by_demo,
        "average_phase_counts_per_demo": dict(sorted(average_phase_counts_per_demo.items())),
        "demos": demo_summaries,
        "warnings": global_warnings,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_summary(summary, print_details=print_details)
    return summary


def print_summary(summary: Dict[str, Any], *, print_details: bool) -> None:
    log("=" * 80)
    log("Demo dataset summary")
    log("=" * 80)
    log(f"manifest_path: {summary['manifest_path']}")
    log(f"output_path: {summary['output_path']}")
    log(f"official_only: {summary['official_only']}")
    log(f"include_all: {summary['include_all']}")
    log(f"num_manifest_demos: {summary['num_manifest_demos']}")
    log(f"num_demos: {summary['num_demos']}")
    log(f"num_success: {summary['num_success']}")
    log(f"num_failed: {summary['num_failed']}")
    log(f"success_rate: {summary['success_rate']}")
    log("")
    log(f"total_frames: {summary['total_frames']}")
    log(f"average_num_frames: {summary['average_num_frames']}")
    log(f"min_num_frames: {summary['min_num_frames']} ({summary['shortest_demo']})")
    log(f"max_num_frames: {summary['max_num_frames']} ({summary['longest_demo']})")
    log("")
    log(f"average_place_xy_error_success_only: {summary['average_place_xy_error_success_only']}")
    log(f"min_place_xy_error_success_only: {summary['min_place_xy_error_success_only']} ({summary['best_place_demo']})")
    log(f"max_place_xy_error_success_only: {summary['max_place_xy_error_success_only']} ({summary['worst_place_demo']})")
    log("")
    log("best_grasp_candidate_id_histogram:")
    for k, v in summary["best_grasp_candidate_id_histogram"].items():
        log(f"  {k}: {v}")
    log("")
    log("phase_counts_total:")
    for k, v in summary["phase_counts_total"].items():
        log(f"  {k}: {v}")

    if print_details:
        log("")
        log("Demos:")
        for d in summary["demos"]:
            log(
                "  "
                f"{d['demo_id']} "
                f"success={d['success']} "
                f"place_success={d['place_success']} "
                f"err={d['place_xy_error']} "
                f"frames={d['num_frames']} "
                f"candidate={d['best_grasp_candidate_id']} "
                f"last_phase={d['last_phase']} "
                f"warnings={len(d['warnings'])}"
            )

    if summary["warnings"]:
        log("")
        log("Warnings:")
        for w in summary["warnings"]:
            log(f"  [WARN] {w}")
    else:
        log("")
        log("Warnings: []")

    log("")
    log("Wrote dataset summary.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--official_only",
        action="store_true",
        default=True,
        help="Only include demo_id matching demo_000000 format. Default.",
    )
    group.add_argument(
        "--include_all",
        action="store_true",
        help="Include all non-backup demos in manifest, unless excluded by --exclude_demo_ids.",
    )

    parser.add_argument(
        "--exclude_demo_ids",
        nargs="*",
        default=[],
        help="Demo ids to exclude. Accepts space-separated values or comma-separated chunks.",
    )
    parser.add_argument("--print_details", action="store_true")

    args = parser.parse_args()

    manifest_path = resolve_project_path(args.manifest)
    output_path = resolve_project_path(args.output)
    exclude_demo_ids = parse_exclude_demo_ids(args.exclude_demo_ids)

    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    build_summary(
        manifest_path=manifest_path,
        output_path=output_path,
        official_only=args.official_only,
        include_all=args.include_all,
        exclude_demo_ids=exclude_demo_ids,
        print_details=args.print_details,
    )


def parse_exclude_demo_ids(values: List[str]) -> set[str]:
    out: set[str] = set()
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                out.add(part)
    return out


if __name__ == "__main__":
    main()
