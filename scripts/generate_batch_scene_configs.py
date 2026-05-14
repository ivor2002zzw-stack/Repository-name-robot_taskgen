import argparse
import json
from pathlib import Path

# 复用之前单场景生成脚本里的函数
from generate_scene_config import (
    load_json,
    generate_scene_config,
)


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
TASK_TEMPLATE_PATH = PROJECT_DIR / "configs" / "debug_task_template.json"
OUTPUT_DIR = PROJECT_DIR / "configs" / "generated_scenes"


def save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def generate_batch(num_scenes: int, start_seed: int, output_dir: Path):
    task_template = load_json(TASK_TEMPLATE_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)

    generated_paths = []
    regions = ["right_side", "left_side", "front_side"]

    for i in range(num_scenes):
        seed = start_seed + i
        region = regions[i % len(regions)]

        # 每个 scene 使用同一个 task template，但换 seed 和 target_region
        task = dict(task_template)
        task["seed"] = seed
        task["task_id"] = f"task_{i:06d}_{region}"
        task["instruction"] = f"pick the red cube and place it in the {region} region"

        task["goal"] = dict(task["goal"])
        task["goal"]["target_region"] = region

        scene_config = generate_scene_config(task)

        output_path = output_dir / f"scene_{i:06d}.json"
        save_json(scene_config, output_path)

        generated_paths.append(output_path)
        print(f"[OK] seed={seed} region={region} -> {output_path}")

    return generated_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_scenes", type=int, default=10)
    parser.add_argument("--start_seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    paths = generate_batch(
        num_scenes=args.num_scenes,
        start_seed=args.start_seed,
        output_dir=Path(args.output_dir),
    )

    print()
    print(f"Generated {len(paths)} scene configs.")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
