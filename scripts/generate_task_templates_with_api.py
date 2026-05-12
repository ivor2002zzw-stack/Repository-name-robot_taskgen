#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path


ALLOWED_COLORS = {"red", "blue", "green", "yellow"}
ALLOWED_TYPES = {"cube"}
ALLOWED_REGIONS = {
    "right_side",
    "left_side",
    "front_side",
    "back_side",
    "center",
}
DEFAULT_MODEL = "gpt-5.5"


def build_prompt(task_id: str, user_prompt: str | None = None) -> str:
    user_part = ""
    if user_prompt:
        user_part = f"""

User task request:
{user_prompt}

Use the user task request when choosing object colors, target object, and instruction wording.
If the user asks for specific colors, include exactly those colors when possible.
If the user asks for a specific target object color, goal.target_object must use that color.
"""

    return f"""You are generating task templates for a robot tabletop pick-and-place pipeline.

Output ONLY one valid JSON object.
Do not output markdown.
Do not explain.

The JSON schema must be exactly:
{{
  "task_id": string,
  "instruction": string,
  "objects": [
    {{"type": "cube", "color": string}},
    {{"type": "cube", "color": string}}
  ],
  "goal": {{
    "target_object": string,
    "target_region": string
  }}
}}

Constraints:
- task_id must be "{task_id}".
- objects must contain exactly two cubes.
- type must always be exactly "cube".
- colors must be two different values chosen only from: red, blue, green, yellow.
- goal.target_object must be a string in the format "<color> cube".
- The color in goal.target_object must match one of the object colors.
- goal.target_region must be one of: right_side, left_side, front_side, back_side, center.
- Do not use "block"; use "cube".
- Do not include object position.
- Do not include target_position.
- Do not include Python code.
- Do not include robot action, joint action, low-level control command, or robot control commands.
- The instruction should be a natural-language tabletop pick-and-place instruction.
{user_part}
"""


def call_responses_api(base_url: str, api_key: str, model: str, prompt: str, timeout: int) -> dict:
    url = base_url.rstrip("/") + "/v1/responses"
    payload = {
        "model": model,
        "input": prompt,
        "store": False,
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"URL error: {exc}") from exc


def extract_text_from_response(resp: dict) -> str:
    try:
        outputs = resp["output"]
        for item in outputs:
            if item.get("type") == "message":
                for content in item.get("content", []):
                    if content.get("type") == "output_text":
                        return content["text"]
    except Exception:
        pass
    raise ValueError("Could not find output_text in API response.")


def extract_json_object(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def normalize_task(task: dict, task_id: str) -> dict:
    task["task_id"] = task_id

    for obj in task.get("objects", []):
        if obj.get("type") == "block":
            obj["type"] = "cube"

    goal = task.get("goal", {})
    target = goal.get("target_object")

    if isinstance(target, dict):
        color = target.get("color")
        obj_type = target.get("type", "cube")
        if obj_type == "block":
            obj_type = "cube"
        if color:
            goal["target_object"] = f"{color} {obj_type}"

    task["goal"] = goal
    return task


def validate_task(task: dict) -> list[str]:
    errors = []

    if not isinstance(task, dict):
        return ["task must be a JSON object"]

    if not isinstance(task.get("task_id"), str) or not task["task_id"]:
        errors.append("task_id must be a non-empty string")

    if not isinstance(task.get("instruction"), str) or not task["instruction"]:
        errors.append("instruction must be a non-empty string")

    objects = task.get("objects")
    if not isinstance(objects, list) or len(objects) != 2:
        errors.append("objects must be a list with exactly two entries")
        return errors

    colors = []
    for i, obj in enumerate(objects):
        if not isinstance(obj, dict):
            errors.append(f"objects[{i}] must be an object")
            continue

        obj_type = obj.get("type")
        color = obj.get("color")

        if obj_type not in ALLOWED_TYPES:
            errors.append(f"objects[{i}].type must be 'cube', got {obj_type!r}")
        if color not in ALLOWED_COLORS:
            errors.append(f"objects[{i}].color must be one of {sorted(ALLOWED_COLORS)}, got {color!r}")
        if "position" in obj:
            errors.append(f"objects[{i}] must not include position")
        if "size" in obj:
            errors.append(f"objects[{i}] must not include size; sampler will fill it")
        colors.append(color)

    if len(set(colors)) != 2:
        errors.append(f"object colors must be two different colors, got {colors}")

    goal = task.get("goal")
    if not isinstance(goal, dict):
        errors.append("goal must be an object")
        return errors

    target_object = goal.get("target_object")
    target_region = goal.get("target_region")

    if not isinstance(target_object, str):
        errors.append("goal.target_object must be a string like 'red cube'")
    else:
        m = re.fullmatch(r"(red|blue|green|yellow) cube", target_object.strip())
        if not m:
            errors.append("goal.target_object must match '<color> cube'")
        elif m.group(1) not in colors:
            errors.append("goal.target_object color must match one object color")

    if target_region not in ALLOWED_REGIONS:
        errors.append(
            f"goal.target_region must be one of {sorted(ALLOWED_REGIONS)}, got {target_region!r}"
        )

    if "target_position" in goal:
        errors.append("goal must not include target_position")

    return errors


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate LLM task templates through an OpenAI Responses-compatible API."
    )
    parser.add_argument("--num_tasks", type=int, default=1)
    parser.add_argument("--output_dir", type=Path, default=Path("configs/llm_generated_task_templates"))
    parser.add_argument("--start_id", type=int, default=0)
    parser.add_argument("--user_prompt", default=None, help="Natural-language task request to guide the LLM.")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--base_url", default=os.environ.get("LLM_BASE_URL"))
    parser.add_argument("--api_key", default=os.environ.get("LLM_API_KEY"))
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--raw_output", type=Path, default=None, help="Optional path to save raw API responses.")
    args = parser.parse_args()

    if not args.base_url:
        print("ERROR: missing --base_url or LLM_BASE_URL", file=sys.stderr)
        return 2
    if not args.api_key:
        print("ERROR: missing --api_key or LLM_API_KEY", file=sys.stderr)
        return 2

    written = []
    raw_records = []

    for i in range(args.num_tasks):
        task_num = args.start_id + i
        task_id = f"task_{task_num:06d}"
        out_path = args.output_dir / f"{task_id}.json"

        print(f"[RUN] generating {task_id}")
        prompt = build_prompt(task_id, user_prompt=args.user_prompt)

        try:
            resp = call_responses_api(args.base_url, args.api_key, args.model, prompt, args.timeout)
            text = extract_text_from_response(resp)
            task = extract_json_object(text)
            task = normalize_task(task, task_id)
            errors = validate_task(task)

            raw_records.append(
                {
                    "task_id": task_id,
                    "response_text": text,
                    "parsed_task": task,
                    "errors": errors,
                }
            )

            if errors:
                print(f"[FAIL] {task_id}")
                for err in errors:
                    print(f"  - {err}")
                continue

            write_json(out_path, task)
            written.append(str(out_path))
            print(f"[OK] wrote {out_path}")

        except Exception as exc:
            print(f"[ERROR] {task_id}: {exc}", file=sys.stderr)
            raw_records.append(
                {
                    "task_id": task_id,
                    "error": str(exc),
                }
            )

    if args.raw_output:
        write_json(
            args.raw_output,
            {
                "model": args.model,
                "base_url": args.base_url,
                "num_tasks": args.num_tasks,
                "user_prompt": args.user_prompt,
                "written": written,
                "records": raw_records,
            },
        )
        print(f"[OK] wrote raw output {args.raw_output}")

    print()
    print("=" * 80)
    print("LLM task generation summary")
    print("requested:", args.num_tasks)
    print("written:", len(written))
    print("output_dir:", args.output_dir)
    for path in written:
        print("  -", path)

    return 0 if len(written) == args.num_tasks else 1


if __name__ == "__main__":
    raise SystemExit(main())
