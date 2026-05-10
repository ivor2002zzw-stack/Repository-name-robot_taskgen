#!/usr/bin/env python3
"""
Build a dataset manifest from recorded demo metadata files.

This script does not run Isaac Sim.
It does not modify record_real_pick_place_demo.py.
It does not modify test_real_pick_place.py.
It only scans outputs/demos/*/metadata.json and writes outputs/demos/manifest.json.

Example:
  python3 scripts/build_demo_manifest.py

Optional:
  python3 scripts/build_demo_manifest.py \
    --demo_root outputs/demos \
    --output outputs/demos/manifest.json \
    --require_states_actions
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def relpath(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except Exception:
        return str(path)


def count_jsonl_lines(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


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


def collect_one_demo(demo_dir: Path, project_dir: Path, require_states_actions: bool = False) -> Optional[Dict[str, Any]]:
    metadata_path = demo_dir / "metadata.json"
    if not metadata_path.exists():
        return None

    meta = load_json(metadata_path)

    states_path = demo_dir / "states.jsonl"
    actions_path = demo_dir / "actions.jsonl"

    states_lines = count_jsonl_lines(states_path)
    actions_lines = count_jsonl_lines(actions_path)

    if require_states_actions:
        if states_lines is None:
            raise FileNotFoundError(f"Missing states.jsonl for demo: {demo_dir}")
        if actions_lines is None:
            raise FileNotFoundError(f"Missing actions.jsonl for demo: {demo_dir}")

    num_frames = meta.get("num_frames")
    frame_count_matches = None
    if isinstance(num_frames, int) and states_lines is not None and actions_lines is not None:
        frame_count_matches = (num_frames == states_lines == actions_lines)

    stride = meta.get("demo_record_every_n_steps", 1)
    if not isinstance(stride, int) or stride < 1:
        stride = 1

    row = {
        "demo_id": meta.get("demo_id", demo_dir.name),
        "demo_dir": relpath(demo_dir, project_dir),
        "metadata_path": relpath(metadata_path, project_dir),
        "scene_path": meta.get("scene_path"),
        "seed": meta.get("seed"),
        "instruction": meta.get("instruction"),
        "target_object": meta.get("target_object"),
        "target_position": meta.get("target_position"),
        "success": bool(meta.get("success", False)),
        "status": meta.get("status"),
        "grasp_status": meta.get("grasp_status"),
        "best_grasp_candidate_id": meta.get("best_grasp_candidate_id"),
        "grasp_final_z_delta": safe_float(meta.get("grasp_final_z_delta")),
        "place_success": bool(meta.get("place_success", False)),
        "place_xy_error": safe_float(meta.get("place_xy_error")),
        "final_object_position": meta.get("final_object_position"),
        "num_frames": num_frames,
        "stride": stride,
        "created_by_script": meta.get("created_by_script"),
        "source_script": meta.get("source_script"),
        "states_path": relpath(states_path, project_dir) if states_path.exists() else None,
        "actions_path": relpath(actions_path, project_dir) if actions_path.exists() else None,
        "states_lines": states_lines,
        "actions_lines": actions_lines,
        "frame_count_matches": frame_count_matches,
    }
    return row


def build_manifest(demo_root: Path, output_path: Path, require_states_actions: bool = False) -> Dict[str, Any]:
    project_dir = Path.cwd()

    demo_dirs = sorted(
        p for p in demo_root.iterdir()
        if p.is_dir() and (p / "metadata.json").exists()
    )

    if not getattr(build_manifest, "include_backups", False):
        backup_markers = ["_bak", "backup", ".bak"]
        demo_dirs = [
            p for p in demo_dirs
            if not any(marker in p.name.lower() for marker in backup_markers)
        ]

    demos: List[Dict[str, Any]] = []
    for demo_dir in demo_dirs:
        row = collect_one_demo(
            demo_dir=demo_dir,
            project_dir=project_dir,
            require_states_actions=require_states_actions,
        )
        if row is not None:
            demos.append(row)

    num_demos = len(demos)
    num_success = sum(1 for d in demos if d.get("success"))
    num_failed = num_demos - num_success

    frame_values = [
        d["num_frames"] for d in demos
        if isinstance(d.get("num_frames"), int)
    ]

    place_errors_success = [
        d["place_xy_error"] for d in demos
        if d.get("success") and d.get("place_xy_error") is not None
    ]

    manifest = {
        "dataset_root": relpath(demo_root, project_dir),
        "manifest_path": relpath(output_path, project_dir),
        "num_demos": num_demos,
        "num_success": num_success,
        "num_failed": num_failed,
        "success_rate": (num_success / num_demos) if num_demos else None,
        "total_frames": sum(frame_values),
        "average_num_frames": (sum(frame_values) / len(frame_values)) if frame_values else None,
        "average_place_xy_error_success_only": (
            sum(place_errors_success) / len(place_errors_success)
            if place_errors_success else None
        ),
        "demos": demos,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo_root",
        type=Path,
        default=Path("outputs/demos"),
        help="Directory containing demo folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/demos/manifest.json"),
        help="Output manifest path.",
    )
    parser.add_argument(
        "--require_states_actions",
        action="store_true",
        help="Fail if a demo is missing states.jsonl or actions.jsonl.",
    )
    parser.add_argument(
        "--include_backups",
        action="store_true",
        help="Include demo directories whose names look like backups, e.g. *_bak*.",
    )
    args = parser.parse_args()

    build_manifest.include_backups = args.include_backups
    manifest = build_manifest(
        demo_root=args.demo_root,
        output_path=args.output,
        require_states_actions=args.require_states_actions,
    )

    print("Wrote manifest:", args.output)
    print("num_demos:", manifest["num_demos"])
    print("num_success:", manifest["num_success"])
    print("num_failed:", manifest["num_failed"])
    print("success_rate:", manifest["success_rate"])
    print("total_frames:", manifest["total_frames"])
    print("average_num_frames:", manifest["average_num_frames"])
    print("average_place_xy_error_success_only:", manifest["average_place_xy_error_success_only"])


if __name__ == "__main__":
    main()
