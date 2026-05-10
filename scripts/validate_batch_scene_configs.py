import argparse
import json
from pathlib import Path

from validate_scene_config import validate_scene


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
DEFAULT_INPUT_DIR = PROJECT_DIR / "configs" / "generated_scenes"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_batch(input_dir: Path):
    scene_paths = sorted(input_dir.glob("scene_*.json"))

    if not scene_paths:
        raise FileNotFoundError(f"No scene_*.json files found in {input_dir}")

    passed = []
    failed = []

    for path in scene_paths:
        try:
            scene = load_json(path)
            result = validate_scene(scene)

            if result["ok"]:
                passed.append(path)
                print(f"[PASS] {path.name}")
            else:
                failed.append((path, result))
                print(f"[FAIL] {path.name}")
                for error in result["errors"]:
                    print(f"       - {error}")

        except Exception as exc:
            failed.append((path, {"errors": [str(exc)], "warnings": []}))
            print(f"[ERROR] {path.name}")
            print(f"        - {exc}")

    print()
    print("Batch validation summary")
    print("------------------------")
    print(f"Input directory: {input_dir}")
    print(f"Total scenes: {len(scene_paths)}")
    print(f"Passed: {len(passed)}")
    print(f"Failed: {len(failed)}")

    if failed:
        print()
        print("Failed scenes:")
        for path, result in failed:
            print(f"- {path.name}")
            for error in result.get("errors", []):
                print(f"  - {error}")

    return len(failed) == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default=str(DEFAULT_INPUT_DIR),
        help="Directory containing scene_*.json files.",
    )
    args = parser.parse_args()

    ok = validate_batch(Path(args.input_dir))

    if not ok:
        raise SystemExit("Batch scene config validation failed.")

    print()
    print("All generated scene configs passed validation.")


if __name__ == "__main__":
    main()
