import argparse
import json
import os
import subprocess
from pathlib import Path


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
ISAAC_PYTHON = Path("/home/ubuntu/fruit/software/isaacsim/python.sh")
DEFAULT_SCENE_DIR = PROJECT_DIR / "configs" / "generated_scenes"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "real_grasp_batch_summary.json"
CANDIDATE_SUMMARY = PROJECT_DIR / "outputs" / "real_grasp_candidate_summary.json"
REAL_GRASP_SCRIPT = PROJECT_DIR / "scripts" / "test_real_grasp_lift.py"
SUCCESS_Z_DELTA = 0.05


def project_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def tail(text: str, max_chars: int = 4000) -> str:
    if not text:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text[-max_chars:]


def best_candidate(candidate_summary: dict):
    results = candidate_summary.get("results", [])
    if not results:
        return None
    return max(results, key=lambda item: item.get("max_z_delta", item.get("final_z_delta", -999.0)))


def summarize_scene_result(scene_path: Path, scene_cfg: dict, returncode: int, candidate_summary: dict | None, error: str = ""):
    result = {
        "scene_path": str(scene_path),
        "seed": scene_cfg.get("seed"),
        "target_object": scene_cfg.get("goal", {}).get("target_object"),
        "returncode": returncode,
        "status": "error",
        "best_candidate_id": None,
        "final_z_delta": None,
        "max_z_delta": None,
    }

    if error:
        result["error"] = error

    if candidate_summary is None:
        return result

    best = best_candidate(candidate_summary)
    if best is not None:
        result["best_candidate_id"] = best.get("candidate_id")
        result["final_z_delta"] = best.get("final_z_delta")
        result["max_z_delta"] = best.get("max_z_delta")

    success = bool(candidate_summary.get("success"))
    if best is not None:
        success = success or float(best.get("final_z_delta", 0.0)) > SUCCESS_Z_DELTA

    if returncode == 0 and success:
        result["status"] = "success"
    elif returncode == 0:
        result["status"] = "failed"
    else:
        result["status"] = "error"

    return result


def run_scene(scene_path: Path, max_candidates: int, timeout: int):
    scene_cfg = load_json(scene_path)

    if CANDIDATE_SUMMARY.exists():
        CANDIDATE_SUMMARY.unlink()

    env = os.environ.copy()
    env["SCENE_CONFIG_PATH"] = str(scene_path)
    env["REAL_GRASP_MAX_CANDIDATES"] = str(max_candidates)
    env.setdefault("REAL_GRASP_CAPTURE_IMAGES", "0")

    cmd = [str(ISAAC_PYTHON), str(REAL_GRASP_SCRIPT.relative_to(PROJECT_DIR))]

    try:
        completed = subprocess.run(
            cmd,
            cwd=str(PROJECT_DIR),
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return summarize_scene_result(
            scene_path=scene_path,
            scene_cfg=scene_cfg,
            returncode=-1,
            candidate_summary=None,
            error=f"Timed out after {timeout}s\nstdout_tail:\n{tail(exc.stdout or '')}\nstderr_tail:\n{tail(exc.stderr or '')}",
        )
    except Exception as exc:
        return summarize_scene_result(
            scene_path=scene_path,
            scene_cfg=scene_cfg,
            returncode=-1,
            candidate_summary=None,
            error=str(exc),
        )

    candidate_summary = None
    error = ""
    if CANDIDATE_SUMMARY.exists():
        try:
            candidate_summary = load_json(CANDIDATE_SUMMARY)
        except Exception as exc:
            error = f"Could not read candidate summary: {exc}"
    else:
        error = (
            "Candidate summary was not generated.\n"
            f"stdout_tail:\n{tail(completed.stdout)}\n"
            f"stderr_tail:\n{tail(completed.stderr)}"
        )

    if completed.returncode != 0 and not error:
        error = (
            f"Real grasp script exited with returncode={completed.returncode}.\n"
            f"stdout_tail:\n{tail(completed.stdout)}\n"
            f"stderr_tail:\n{tail(completed.stderr)}"
        )

    return summarize_scene_result(
        scene_path=scene_path,
        scene_cfg=scene_cfg,
        returncode=completed.returncode,
        candidate_summary=candidate_summary,
        error=error,
    )


def evaluate(scene_dir: Path, max_scenes: int, max_candidates: int, output_path: Path, timeout: int):
    scene_paths = sorted(scene_dir.glob("scene_*.json"))
    if max_scenes is not None and max_scenes > 0:
        scene_paths = scene_paths[:max_scenes]

    if not scene_paths:
        raise FileNotFoundError(f"No scene_*.json files found in {scene_dir}")

    results = []

    for index, scene_path in enumerate(scene_paths, start=1):
        print(f"[RUN] {index}/{len(scene_paths)} {scene_path}")
        try:
            result = run_scene(scene_path=scene_path, max_candidates=max_candidates, timeout=timeout)
        except Exception as exc:
            result = {
                "scene_path": str(scene_path),
                "seed": None,
                "target_object": None,
                "returncode": -1,
                "status": "error",
                "best_candidate_id": None,
                "final_z_delta": None,
                "max_z_delta": None,
                "error": str(exc),
            }
        results.append(result)

        final_z = result.get("final_z_delta")
        max_z = result.get("max_z_delta")
        if result["status"] == "success":
            print(
                f"[PASS] {scene_path.name} "
                f"best_candidate_id={result.get('best_candidate_id')} "
                f"final_z_delta={final_z} max_z_delta={max_z}"
            )
        elif result["status"] == "failed":
            print(
                f"[FAIL] {scene_path.name} "
                f"best_candidate_id={result.get('best_candidate_id')} "
                f"final_z_delta={final_z} max_z_delta={max_z}"
            )
        else:
            print(f"[ERROR] {scene_path.name} {result.get('error', '')[:300]}")

    success_count = sum(1 for result in results if result["status"] == "success")
    failed_count = len(results) - success_count
    summary = {
        "total": len(results),
        "success": success_count,
        "failed": failed_count,
        "success_rate": success_count / len(results) if results else 0.0,
        "scene_dir": str(scene_dir),
        "max_candidates": max_candidates,
        "results": results,
    }

    save_json(summary, output_path)

    print()
    print("Real grasp batch summary")
    print("------------------------")
    print(f"Total scenes: {summary['total']}")
    print(f"Success: {summary['success']}")
    print(f"Failed: {summary['failed']}")
    print(f"Success rate: {summary['success_rate']:.3f}")
    print(f"Output: {output_path}")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=str, default=str(DEFAULT_SCENE_DIR))
    parser.add_argument("--max_scenes", type=int, default=3)
    parser.add_argument("--max_candidates", type=int, default=3)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    evaluate(
        scene_dir=project_path(args.scene_dir),
        max_scenes=args.max_scenes,
        max_candidates=args.max_candidates,
        output_path=project_path(args.output),
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
