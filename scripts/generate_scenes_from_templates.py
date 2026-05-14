import argparse
import json
from pathlib import Path
from collections import Counter

from generate_scene_config import load_json, generate_scene_config


PROJECT_DIR = Path("/home/ubuntu/fruit/projects/robot_taskgen")
DEFAULT_TEMPLATE_DIR = PROJECT_DIR / "configs" / "verified_task_templates_3regions"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "configs" / "generated_scenes"


def save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_dir", type=str, default=str(DEFAULT_TEMPLATE_DIR))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--start_seed", type=int, default=0)
    parser.add_argument("--max_templates", type=int, default=None)
    parser.add_argument("--max_seed_attempts", type=int, default=50)
    parser.add_argument("--clear_output", action="store_true")
    args = parser.parse_args()

    template_dir = Path(args.template_dir)
    output_dir = Path(args.output_dir)

    templates = sorted(template_dir.glob("*.json"))
    if args.max_templates is not None:
        templates = templates[: args.max_templates]

    if args.clear_output:
        output_dir.mkdir(parents=True, exist_ok=True)
        for p in output_dir.glob("scene_*.json"):
            p.unlink()
        summary_file = output_dir / "generation_summary.json"
        if summary_file.exists():
            summary_file.unlink()

    output_dir.mkdir(parents=True, exist_ok=True)

    region_counter = Counter()
    generated = []
    failures = []
    used_seeds = set()

    next_seed = args.start_seed

    for i, template_path in enumerate(templates):
        task_base = load_json(template_path)
        success = False
        last_error = None

        for attempt in range(args.max_seed_attempts):
            while next_seed in used_seeds:
                next_seed += 1

            seed = next_seed
            used_seeds.add(seed)
            next_seed += 1

            task = json.loads(json.dumps(task_base))
            task["seed"] = seed
            task["task_id"] = f"{task.get('task_id', f'task_{i:06d}')}_seed_{seed:06d}"

            try:
                scene_config = generate_scene_config(task)
            except Exception as e:
                last_error = str(e)
                print(
                    f"[RETRY] template={template_path.name} attempt={attempt + 1} "
                    f"seed={seed} error={last_error}"
                )
                continue

            output_path = output_dir / f"scene_{len(generated):06d}.json"
            save_json(scene_config, output_path)

            region = scene_config["goal"]["target_region"]
            region_counter[region] += 1
            generated.append(
                {
                    "scene_path": str(output_path),
                    "template_path": str(template_path),
                    "seed": seed,
                    "region": region,
                    "task_id": scene_config["task_id"],
                }
            )

            print(
                f"[OK] template={template_path.name} seed={seed} "
                f"region={region} -> {output_path}"
            )
            success = True
            break

        if not success:
            failures.append(
                {
                    "template_path": str(template_path),
                    "last_error": last_error,
                }
            )
            print(f"[FAIL] template={template_path.name} last_error={last_error}")

    summary = {
        "template_dir": str(template_dir),
        "output_dir": str(output_dir),
        "total_templates": len(templates),
        "total_generated": len(generated),
        "total_failed_templates": len(failures),
        "start_seed": args.start_seed,
        "max_seed_attempts": args.max_seed_attempts,
        "region_counter": dict(region_counter),
        "generated": generated,
        "failures": failures,
    }

    summary_path = output_dir / "generation_summary.json"
    save_json(summary, summary_path)

    print()
    print("Scene generation from templates summary")
    print("--------------------------------------")
    print("Templates:", summary["total_templates"])
    print("Generated:", summary["total_generated"])
    print("Failed templates:", summary["total_failed_templates"])
    print("Region counter:", summary["region_counter"])
    print("Summary:", summary_path)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
