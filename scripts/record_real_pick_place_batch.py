#!/usr/bin/env python3
"""
Batch recorder for real-physics Franka pick-place demos.

This script is orchestration only:
  scene_config -> record_real_pick_place_demo.py -> validate_demo.py -> build_demo_manifest.py

It does NOT:
  - modify record_real_pick_place_demo.py
  - modify test_real_pick_place.py
  - change grasp / pick-place primitive
  - use scripted attach
  - train models
  - connect LLMs

Example:
  python3 scripts/record_real_pick_place_batch.py \
    --max_scenes 3 \
    --stride 5 \
    --max_candidates 15 \
    --overwrite
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
ISAAC_PYTHON = Path("/home/ubuntu/fruit/software/isaacsim/python.sh")

DEFAULT_SCENE_DIR = Path("configs/generated_scenes")
DEFAULT_OUTPUT_ROOT = Path("outputs/demos")
DEFAULT_SUMMARY = Path("outputs/demos/batch_record_summary.json")
DEFAULT_MAX_SCENES = 3
DEFAULT_START_INDEX = 0
DEFAULT_STRIDE = 5
DEFAULT_MAX_CANDIDATES = 15
DEFAULT_TIMEOUT = 900


def log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", flush=True)


def rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_DIR.resolve()))
    except Exception:
        return str(path)


def resolve_project_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        log("ERROR", f"Failed to read JSON {path}: {exc}")
        return None


def run_subprocess(
    cmd: List[str],
    *,
    env: Optional[Dict[str, str]] = None,
    timeout: Optional[int] = None,
    cwd: Path = PROJECT_DIR,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        timeout=timeout,
        text=True,
    )


def discover_scenes(scene_dir: Path, max_scenes: int, start_index: int) -> List[Path]:
    scene_paths = sorted(scene_dir.glob("scene_*.json"))
    if start_index < 0:
        raise ValueError("--start_index must be >= 0")
    if max_scenes is None or max_scenes < 0:
        return scene_paths[start_index:]
    return scene_paths[start_index:start_index + max_scenes]


def demo_id_for_index(index: int) -> str:
    return f"demo_{index:06d}"


def read_demo_metadata(demo_dir: Path) -> Dict[str, Any]:
    meta = load_json_if_exists(demo_dir / "metadata.json")
    return meta or {}


def result_from_metadata(
    *,
    scene_path: Path,
    demo_id: str,
    demo_dir: Path,
    record_returncode: Optional[int],
    validate_returncode: Optional[int],
    status: str,
    elapsed_sec: Optional[float] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    meta = read_demo_metadata(demo_dir)

    return {
        "scene_path": rel_or_abs(scene_path),
        "demo_id": demo_id,
        "demo_dir": rel_or_abs(demo_dir),
        "record_returncode": record_returncode,
        "validate_returncode": validate_returncode,
        "status": status,
        "success": bool(meta.get("success", False)),
        "grasp_status": meta.get("grasp_status"),
        "best_grasp_candidate_id": meta.get("best_grasp_candidate_id"),
        "place_success": bool(meta.get("place_success", False)),
        "place_xy_error": meta.get("place_xy_error"),
        "num_frames": meta.get("num_frames"),
        "stride": meta.get("demo_record_every_n_steps"),
        "elapsed_sec": elapsed_sec,
        "error": error,
    }


def write_summary(
    *,
    summary_path: Path,
    results: List[Dict[str, Any]],
    stride: int,
    max_candidates: int,
    scene_dir: Path,
    output_root: Path,
    max_scenes: int,
    start_index: int,
    timeout: int,
) -> Dict[str, Any]:
    total = len(results)
    success = sum(1 for r in results if r.get("status") == "success")
    failed = sum(1 for r in results if r.get("status") not in ("success", "skipped_exists"))
    skipped = sum(1 for r in results if r.get("status") == "skipped_exists")

    summary = {
        "total": total,
        "success": success,
        "failed": failed,
        "skipped": skipped,
        "success_rate": (success / total) if total else None,
        "stride": stride,
        "max_candidates": max_candidates,
        "scene_dir": rel_or_abs(scene_dir),
        "output_root": rel_or_abs(output_root),
        "max_scenes": max_scenes,
        "start_index": start_index,
        "timeout": timeout,
        "results": results,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_manifest(output_root: Path) -> int:
    cmd = [
        sys.executable,
        "scripts/build_demo_manifest.py",
        "--demo_root",
        rel_or_abs(output_root),
        "--output",
        rel_or_abs(output_root / "manifest.json"),
        "--require_states_actions",
    ]

    log("MANIFEST", " ".join(cmd))
    try:
        proc = run_subprocess(cmd, timeout=None)
        if proc.returncode == 0:
            log("MANIFEST", f"Manifest written to {rel_or_abs(output_root / 'manifest.json')}")
        else:
            log("ERROR", f"Manifest command failed with returncode={proc.returncode}")
        return int(proc.returncode)
    except Exception as exc:
        log("ERROR", f"Manifest generation failed: {exc}")
        return 1


def record_one_demo(
    *,
    scene_path: Path,
    demo_id: str,
    demo_dir: Path,
    output_root: Path,
    stride: int,
    max_candidates: int,
    timeout: int,
    overwrite: bool,
) -> Dict[str, Any]:
    if demo_dir.exists():
        if overwrite:
            log("RUN", f"Removing existing demo_dir because --overwrite is set: {rel_or_abs(demo_dir)}")
            shutil.rmtree(demo_dir)
        else:
            log("SKIP", f"Demo already exists: {rel_or_abs(demo_dir)}")
            return result_from_metadata(
                scene_path=scene_path,
                demo_id=demo_id,
                demo_dir=demo_dir,
                record_returncode=None,
                validate_returncode=None,
                status="skipped_exists",
            )

    env = os.environ.copy()
    env["SCENE_CONFIG_PATH"] = rel_or_abs(scene_path)
    env["REAL_GRASP_MAX_CANDIDATES"] = str(max_candidates)
    env["REAL_GRASP_CAPTURE_IMAGES"] = "0"
    env["DEMO_ID"] = demo_id
    env["DEMO_OUTPUT_ROOT"] = rel_or_abs(output_root)
    env["DEMO_RECORD_EVERY_N_STEPS"] = str(stride)

    record_cmd = [
        str(ISAAC_PYTHON),
        "scripts/record_real_pick_place_demo.py",
    ]

    log("RUN", f"scene={rel_or_abs(scene_path)} demo_id={demo_id}")
    log("RUN", " ".join(record_cmd))

    start_time = time.time()
    record_returncode: Optional[int] = None
    validate_returncode: Optional[int] = None

    try:
        record_proc = run_subprocess(record_cmd, env=env, timeout=timeout)
        record_returncode = int(record_proc.returncode)
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_time
        log("FAIL", f"Recording timed out after {timeout}s for {demo_id}")
        return result_from_metadata(
            scene_path=scene_path,
            demo_id=demo_id,
            demo_dir=demo_dir,
            record_returncode=None,
            validate_returncode=None,
            status="record_timeout",
            elapsed_sec=elapsed,
            error=f"timeout after {timeout}s",
        )
    except Exception as exc:
        elapsed = time.time() - start_time
        log("ERROR", f"Recording crashed for {demo_id}: {exc}")
        return result_from_metadata(
            scene_path=scene_path,
            demo_id=demo_id,
            demo_dir=demo_dir,
            record_returncode=None,
            validate_returncode=None,
            status="record_error",
            elapsed_sec=elapsed,
            error=str(exc),
        )

    elapsed = time.time() - start_time

    if record_returncode != 0:
        log("FAIL", f"Recording failed for {demo_id}, returncode={record_returncode}")
        return result_from_metadata(
            scene_path=scene_path,
            demo_id=demo_id,
            demo_dir=demo_dir,
            record_returncode=record_returncode,
            validate_returncode=None,
            status="record_failed",
            elapsed_sec=elapsed,
        )

    validate_cmd = [
        sys.executable,
        "scripts/validate_demo.py",
        "--demo_dir",
        rel_or_abs(demo_dir),
        "--require_success",
    ]

    log("RUN", f"Validating {demo_id}")
    log("RUN", " ".join(validate_cmd))

    try:
        validate_proc = run_subprocess(validate_cmd, timeout=120)
        validate_returncode = int(validate_proc.returncode)
    except subprocess.TimeoutExpired:
        log("FAIL", f"Validation timed out for {demo_id}")
        return result_from_metadata(
            scene_path=scene_path,
            demo_id=demo_id,
            demo_dir=demo_dir,
            record_returncode=record_returncode,
            validate_returncode=None,
            status="validate_timeout",
            elapsed_sec=elapsed,
            error="validation timeout",
        )
    except Exception as exc:
        log("ERROR", f"Validation crashed for {demo_id}: {exc}")
        return result_from_metadata(
            scene_path=scene_path,
            demo_id=demo_id,
            demo_dir=demo_dir,
            record_returncode=record_returncode,
            validate_returncode=None,
            status="validate_error",
            elapsed_sec=elapsed,
            error=str(exc),
        )

    if validate_returncode == 0:
        log("PASS", f"{demo_id} recorded and validated")
        return result_from_metadata(
            scene_path=scene_path,
            demo_id=demo_id,
            demo_dir=demo_dir,
            record_returncode=record_returncode,
            validate_returncode=validate_returncode,
            status="success",
            elapsed_sec=elapsed,
        )

    log("FAIL", f"Validation failed for {demo_id}, returncode={validate_returncode}")
    return result_from_metadata(
        scene_path=scene_path,
        demo_id=demo_id,
        demo_dir=demo_dir,
        record_returncode=record_returncode,
        validate_returncode=validate_returncode,
        status="validate_failed",
        elapsed_sec=elapsed,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=Path, default=DEFAULT_SCENE_DIR)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--max_scenes", type=int, default=DEFAULT_MAX_SCENES)
    parser.add_argument("--start_index", type=int, default=DEFAULT_START_INDEX)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--max_candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    scene_dir = resolve_project_path(args.scene_dir)
    output_root = resolve_project_path(args.output_root)
    summary_path = resolve_project_path(args.summary)

    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.max_candidates < 1:
        raise ValueError("--max_candidates must be >= 1")
    if args.timeout < 1:
        raise ValueError("--timeout must be >= 1")

    if not scene_dir.exists():
        raise FileNotFoundError(f"scene_dir does not exist: {scene_dir}")

    if not ISAAC_PYTHON.exists():
        raise FileNotFoundError(f"Isaac Sim python.sh not found: {ISAAC_PYTHON}")

    output_root.mkdir(parents=True, exist_ok=True)

    scenes = discover_scenes(
        scene_dir=scene_dir,
        max_scenes=args.max_scenes,
        start_index=args.start_index,
    )

    if not scenes:
        log("ERROR", f"No scene_*.json found in {scene_dir} with start_index={args.start_index}")
        summary = write_summary(
            summary_path=summary_path,
            results=[],
            stride=args.stride,
            max_candidates=args.max_candidates,
            scene_dir=scene_dir,
            output_root=output_root,
            max_scenes=args.max_scenes,
            start_index=args.start_index,
            timeout=args.timeout,
        )
        log("ERROR", f"Wrote empty summary to {rel_or_abs(summary_path)}")
        raise SystemExit(1)

    log("RUN", f"Project dir: {PROJECT_DIR}")
    log("RUN", f"Scene dir: {rel_or_abs(scene_dir)}")
    log("RUN", f"Output root: {rel_or_abs(output_root)}")
    log("RUN", f"Num scenes selected: {len(scenes)}")
    log("RUN", f"start_index={args.start_index} stride={args.stride} max_candidates={args.max_candidates} timeout={args.timeout}")
    log("RUN", f"overwrite={args.overwrite}")

    results: List[Dict[str, Any]] = []

    for offset, scene_path in enumerate(scenes):
        global_index = args.start_index + offset
        demo_id = demo_id_for_index(global_index)
        demo_dir = output_root / demo_id

        result = record_one_demo(
            scene_path=scene_path,
            demo_id=demo_id,
            demo_dir=demo_dir,
            output_root=output_root,
            stride=args.stride,
            max_candidates=args.max_candidates,
            timeout=args.timeout,
            overwrite=args.overwrite,
        )
        results.append(result)

        # Always write incremental summary so long batches preserve progress.
        write_summary(
            summary_path=summary_path,
            results=results,
            stride=args.stride,
            max_candidates=args.max_candidates,
            scene_dir=scene_dir,
            output_root=output_root,
            max_scenes=args.max_scenes,
            start_index=args.start_index,
            timeout=args.timeout,
        )

    manifest_returncode = run_manifest(output_root)

    summary = write_summary(
        summary_path=summary_path,
        results=results,
        stride=args.stride,
        max_candidates=args.max_candidates,
        scene_dir=scene_dir,
        output_root=output_root,
        max_scenes=args.max_scenes,
        start_index=args.start_index,
        timeout=args.timeout,
    )
    summary["manifest_returncode"] = manifest_returncode
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log("RUN", f"Batch summary written to {rel_or_abs(summary_path)}")
    log("RUN", f"Manifest path: {rel_or_abs(output_root / 'manifest.json')}")
    log("RUN", f"total={summary['total']} success={summary['success']} failed={summary['failed']} skipped={summary['skipped']} success_rate={summary['success_rate']}")

    if summary["failed"] > 0 or manifest_returncode != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
