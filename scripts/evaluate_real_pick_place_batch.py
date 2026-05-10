#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
ISAAC_PYTHON = Path("/home/ubuntu/fruit/software/isaacsim/python.sh")

DEFAULT_SCENE_DIR = PROJECT_DIR / "configs" / "generated_scenes"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "real_pick_place_batch_summary.json"
SINGLE_SUMMARY = PROJECT_DIR / "outputs" / "real_pick_place_summary.json"
PICK_PLACE_SCRIPT = PROJECT_DIR / "scripts" / "test_real_pick_place.py"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=Path, default=DEFAULT_SCENE_DIR)
    parser.add_argument("--max_scenes", type=int, default=None)
    parser.add_argument("--max_candidates", type=int, default=15)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--capture_images", action="store_true")
    parser.add_argument("--start_scene", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    scene_dir = args.scene_dir
    if not scene_dir.is_absolute():
        scene_dir = PROJECT_DIR / scene_dir

    output_path = args.output
    if not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path

    if not scene_dir.exists():
        raise FileNotFoundError(f"scene_dir not found: {scene_dir}")

    scene_paths = sorted(scene_dir.glob("scene_*.json"))
    if args.start_scene > 0:
        scene_paths = scene_paths[args.start_scene:]
    if args.max_scenes is not None:
        scene_paths = scene_paths[: args.max_scenes]

    if not scene_paths:
        raise RuntimeError(f"No scene_*.json files found in {scene_dir}")

    print("Real pick-place batch evaluation")
    print("--------------------------------")
    print("scene_dir:", scene_dir)
    print("num_scenes:", len(scene_paths))
    print("max_candidates:", args.max_candidates)
    print("capture_images:", args.capture_images)
    print("output:", output_path)

    results = []

    for i, scene_path in enumerate(scene_paths):
        print()
        print("=" * 80)
        print(f"[RUN] {i + 1}/{len(scene_paths)} {scene_path}")

        if SINGLE_SUMMARY.exists():
            SINGLE_SUMMARY.unlink()

        env = os.environ.copy()
        env["SCENE_CONFIG_PATH"] = str(scene_path)
        env["REAL_GRASP_MAX_CANDIDATES"] = str(args.max_candidates)
        env["REAL_GRASP_CAPTURE_IMAGES"] = "1" if args.capture_images else "0"

        cmd = [
            str(ISAAC_PYTHON),
            str(PICK_PLACE_SCRIPT),
        ]

        try:
            completed = subprocess.run(
                cmd,
                cwd=str(PROJECT_DIR),
                env=env,
                timeout=args.timeout,
            )
            returncode = completed.returncode
        except subprocess.TimeoutExpired:
            print(f"[ERROR] timeout after {args.timeout}s: {scene_path}")
            result = {
                "scene_path": str(scene_path),
                "returncode": None,
                "status": "timeout",
                "grasp_status": "unknown",
                "place_success": False,
            }
            results.append(result)
            continue
        except Exception as exc:
            print(f"[ERROR] exception while running {scene_path}: {exc}")
            result = {
                "scene_path": str(scene_path),
                "returncode": None,
                "status": "error",
                "error": repr(exc),
                "grasp_status": "unknown",
                "place_success": False,
            }
            results.append(result)
            continue

        if not SINGLE_SUMMARY.exists():
            print(f"[ERROR] missing single-scene summary: {SINGLE_SUMMARY}")
            result = {
                "scene_path": str(scene_path),
                "returncode": returncode,
                "status": "missing_summary",
                "grasp_status": "unknown",
                "place_success": False,
            }
            results.append(result)
            continue

        summary = load_json(SINGLE_SUMMARY)
        result = {
            "scene_path": str(scene_path),
            "seed": summary.get("seed"),
            "target_object": summary.get("target_object"),
            "returncode": returncode,
            "status": summary.get("status"),
            "grasp_status": summary.get("grasp_status"),
            "best_grasp_candidate_id": summary.get("best_grasp_candidate_id"),
            "grasp_final_z_delta": summary.get("grasp_final_z_delta"),
            "target_position": summary.get("target_position"),
            "final_object_position": summary.get("final_object_position"),
            "place_xy_error": summary.get("place_xy_error"),
            "place_success": bool(summary.get("place_success")),
        }

        results.append(result)

        if result["place_success"]:
            print(
                f"[PASS] {scene_path.name} "
                f"candidate={result['best_grasp_candidate_id']} "
                f"place_xy_error={result['place_xy_error']}"
            )
        else:
            print(
                f"[FAIL] {scene_path.name} "
                f"status={result['status']} "
                f"grasp={result['grasp_status']} "
                f"candidate={result['best_grasp_candidate_id']} "
                f"place_xy_error={result['place_xy_error']}"
            )

    total = len(results)
    grasp_success = sum(1 for r in results if r.get("grasp_status") == "success")
    place_success = sum(1 for r in results if r.get("place_success") is True)
    errors = [
        r["place_xy_error"]
        for r in results
        if isinstance(r.get("place_xy_error"), (int, float))
    ]

    failures = [
        r for r in results
        if r.get("place_success") is not True
    ]

    payload = {
        "total": total,
        "grasp_success": grasp_success,
        "place_success": place_success,
        "grasp_success_rate": grasp_success / total if total else 0.0,
        "place_success_rate": place_success / total if total else 0.0,
        "success_rate": place_success / total if total else 0.0,
        "average_place_xy_error": sum(errors) / len(errors) if errors else None,
        "scene_dir": str(scene_dir),
        "max_candidates": args.max_candidates,
        "failures": failures,
        "results": results,
    }

    write_json(output_path, payload)

    print()
    print("Real pick-place batch summary")
    print("-----------------------------")
    print("Total scenes:", total)
    print("Grasp success:", grasp_success)
    print("Place success:", place_success)
    print("Success rate:", f"{payload['success_rate']:.3f}")
    print("Average place xy error:", payload["average_place_xy_error"])
    print("Output:", output_path)

    return 0 if place_success == total else 1


if __name__ == "__main__":
    sys.exit(main())
