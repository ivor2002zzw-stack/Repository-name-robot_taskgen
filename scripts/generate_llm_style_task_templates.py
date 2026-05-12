#!/usr/bin/env python3
"""
Generate LLM-style high-level semantic task templates.

This script does NOT call OpenAI API.
It only simulates LLM-style semantic outputs with local templates.

Output schema example:
{
  "task_id": "task_000000",
  "instruction": "pick the red cube and place it on the right side of the table",
  "objects": [
    {"type": "cube", "color": "red"},
    {"type": "cube", "color": "blue"}
  ],
  "goal": {
    "target_object": "red cube",
    "target_region": "right_side"
  },
  "source": "local_template_generator",
  "notes": "LLM-style semantic task only; positions are sampled later by program sampler."
}
"""

import argparse
import json
import random
from pathlib import Path


COLORS = ["red", "blue", "green", "yellow"]
REGIONS = ["right_side", "left_side", "front_side", "back_side", "center"]

INSTRUCTION_TEMPLATES_BY_REGION = {
    "right_side": [
        "pick up the {color} cube and place it on the right side of the table",
        "move the {color} cube to the right side of the table",
        "take the {color} cube and place it on the right side",
    ],
    "left_side": [
        "pick up the {color} cube and place it on the left side of the table",
        "move the {color} cube to the left side of the table",
        "put the {color} cube on the left side of the table",
    ],
    "front_side": [
        "move the {color} cube to the front side of the table",
        "pick up the {color} cube and place it on the front side of the table",
        "put the {color} cube on the front side of the table",
    ],
    "back_side": [
        "take the {color} cube and put it on the back side of the table",
        "move the {color} cube to the back side of the table",
        "place the {color} cube on the back side of the table",
    ],
    "center": [
        "place the {color} cube in the center of the table",
        "move the {color} cube to the center of the table",
        "pick up the {color} cube and place it in the center of the table",
    ],
}

NOTES = "LLM-style semantic task only; positions are sampled later by program sampler."


def build_task(task_index: int, rng: random.Random) -> dict:
    object_colors = rng.sample(COLORS, 2)
    target_color = rng.choice(object_colors)
    target_region = rng.choice(REGIONS)

    instruction_template = rng.choice(INSTRUCTION_TEMPLATES_BY_REGION[target_region])
    instruction = instruction_template.format(color=target_color)

    task = {
        "task_id": f"task_{task_index:06d}",
        "instruction": instruction,
        "objects": [
            {
                "type": "cube",
                "color": object_colors[0],
            },
            {
                "type": "cube",
                "color": object_colors[1],
            },
        ],
        "goal": {
            "target_object": f"{target_color} cube",
            "target_region": target_region,
        },
        "source": "local_template_generator",
        "notes": NOTES,
    }
    return task


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate local LLM-style semantic task templates."
    )
    parser.add_argument(
        "--num_tasks",
        type=int,
        default=10,
        help="Number of task templates to generate.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="configs/llm_style_task_templates",
        help="Directory to save generated task template JSON files.",
    )
    parser.add_argument(
        "--start_id",
        type=int,
        default=0,
        help="Starting numeric task id.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    args = parser.parse_args()

    if args.num_tasks <= 0:
        raise ValueError("--num_tasks must be positive")
    if args.start_id < 0:
        raise ValueError("--start_id must be non-negative")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    written = []
    for offset in range(args.num_tasks):
        task_index = args.start_id + offset
        task = build_task(task_index, rng)
        output_path = output_dir / f"{task['task_id']}.json"

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(task, f, indent=2, ensure_ascii=False)
            f.write("\n")

        written.append(output_path)

    print(f"[OK] wrote {len(written)} task templates to {output_dir}")
    for path in written:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
