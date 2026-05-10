#!/usr/bin/env python3
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


ISAAC_PYTHON = "/home/ubuntu/fruit/software/isaacsim/python.sh"
DEFAULT_TEMPLATE_OUTPUT = Path("configs/llm_generated_task_templates/task_000000.json")
DEFAULT_SCENE_OUTPUT = Path("configs/generated_scene_config.json")
DEFAULT_SUMMARY_OUTPUT = Path("outputs/llm_task_pick_place_run_summary.json")
PICK_PLACE_SUMMARY_PATH = Path("outputs/real_pick_place_summary.json")


def run_cmd(cmd, env=None, timeout=None):
    print("[CMD]", " ".join(str(x) for x in cmd), flush=True)
    return subprocess.run(
        [str(x) for x in cmd],
        env=env,
        timeout=timeout,
        text=True,
    )


def task_id_to_start_index(task_id: str) -> int:
    m = re.fullmatch(r"task_(\d+)", task_id)
    if not m:
        raise ValueError("--task_id must look like task_000000")
    return int(m.group(1))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="One-shot pipeline: LLM prompt -> task JSON -> scene config -> validation -> Isaac Sim pick-place."
    )
    parser.add_argument("--prompt", required=True, help="Natural-language task request.")
    parser.add_argument("--task_id", default="task_000000")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_candidates", type=int, default=15)
    parser.add_argument("--capture_images", type=int, default=1)
    parser.add_argument("--template_output", type=Path, default=DEFAULT_TEMPLATE_OUTPUT)
    parser.add_argument("--scene_output", type=Path, default=DEFAULT_SCENE_OUTPUT)
    parser.add_argument("--summary_output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument("--skip_isaac", action="store_true")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--raw_llm_output", type=Path, default=Path("outputs/llm_api_raw_once.json"))
    args = parser.parse_args()

    summary = {
        "prompt": args.prompt,
        "task_id": args.task_id,
        "task_template_path": str(args.template_output),
        "scene_config_path": str(args.scene_output),
        "scene_validation_passed": False,
        "isaac_ran": False,
        "pick_place_summary_path": str(PICK_PLACE_SUMMARY_PATH),
        "pick_place_status": None,
        "place_success": None,
        "place_xy_error": None,
        "target_object": None,
        "error": None,
    }

    try:
        start_index = task_id_to_start_index(args.task_id)
        template_dir = args.template_output.parent
        expected_template = template_dir / f"{args.task_id}.json"

        if expected_template != args.template_output:
            raise ValueError(
                f"template_output must match task_id path. Expected {expected_template}, got {args.template_output}"
            )

        print("=" * 80)
        print("[LLM] Generating task template")
        print("prompt:", args.prompt)

        llm_cmd = [
            sys.executable,
            "scripts/generate_task_templates_with_api.py",
            "--num_tasks",
            "1",
            "--start_id",
            str(start_index),
            "--output_dir",
            str(template_dir),
            "--user_prompt",
            args.prompt,
            "--raw_output",
            str(args.raw_llm_output),
            "--timeout",
            "180",
        ]
        result = run_cmd(llm_cmd)
        if result.returncode != 0:
            raise RuntimeError(f"LLM task generation failed with returncode {result.returncode}")

        if not args.template_output.exists():
            raise FileNotFoundError(f"Task template not found: {args.template_output}")

        print("=" * 80)
        print("[SCENE] Generating scene config")
        scene_cmd = [
            sys.executable,
            "scripts/generate_scene_config.py",
            "--template",
            str(args.template_output),
            "--output",
            str(args.scene_output),
            "--seed",
            str(args.seed),
        ]
        result = run_cmd(scene_cmd)
        if result.returncode != 0:
            raise RuntimeError(f"Scene generation failed with returncode {result.returncode}")

        if not args.scene_output.exists():
            raise FileNotFoundError(f"Scene config not found: {args.scene_output}")

        print("=" * 80)
        print("[VALIDATE] Validating scene config")
        validate_cmd = [sys.executable, "scripts/validate_scene_config.py"]
        result = run_cmd(validate_cmd)
        if result.returncode != 0:
            raise RuntimeError(f"Scene validation failed with returncode {result.returncode}")
        summary["scene_validation_passed"] = True

        if args.skip_isaac:
            print("=" * 80)
            print("[ISAAC] Skipped by --skip_isaac")
            write_json(args.summary_output, summary)
            print("[SUMMARY] wrote", args.summary_output)
            print("[DONE] pipeline completed without Isaac Sim")
            return 0

        print("=" * 80)
        print("[ISAAC] Running real pick-place")
        if PICK_PLACE_SUMMARY_PATH.exists():
            PICK_PLACE_SUMMARY_PATH.unlink()

        env = os.environ.copy()
        env["SCENE_CONFIG_PATH"] = str(args.scene_output)
        env["REAL_GRASP_MAX_CANDIDATES"] = str(args.max_candidates)
        env["REAL_GRASP_CAPTURE_IMAGES"] = str(args.capture_images)

        isaac_cmd = [ISAAC_PYTHON, "scripts/test_real_pick_place.py"]
        result = run_cmd(isaac_cmd, env=env, timeout=args.timeout)
        summary["isaac_ran"] = True

        if result.returncode != 0:
            raise RuntimeError(f"Isaac pick-place failed with returncode {result.returncode}")

        if not PICK_PLACE_SUMMARY_PATH.exists():
            raise FileNotFoundError(f"Pick-place summary not found: {PICK_PLACE_SUMMARY_PATH}")

        pick_summary = read_json(PICK_PLACE_SUMMARY_PATH)
        summary["pick_place_status"] = pick_summary.get("status")
        summary["place_success"] = pick_summary.get("place_success")
        summary["place_xy_error"] = pick_summary.get("place_xy_error")
        summary["target_object"] = pick_summary.get("target_object")

        print("=" * 80)
        print("[SUMMARY]")
        print(json.dumps(summary, indent=2, ensure_ascii=False))

        write_json(args.summary_output, summary)
        print("[SUMMARY] wrote", args.summary_output)

        if summary["pick_place_status"] == "success" and summary["place_success"] is True:
            print("[DONE] LLM task pick-place succeeded")
            return 0

        print("[FAIL] Pick-place did not succeed")
        return 1

    except Exception as exc:
        summary["error"] = str(exc)
        print("=" * 80)
        print("[ERROR]", exc, file=sys.stderr)
        write_json(args.summary_output, summary)
        print("[SUMMARY] wrote", args.summary_output)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
