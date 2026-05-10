# robot_taskgen 项目代码笔记

本文档基于 `/home/ubuntu/fruit/projects/robot_taskgen` 的静态代码阅读和已有 JSON summary 输出整理。没有运行 Isaac Sim，没有删除或移动 `outputs/` 数据。

## 1. 项目目标

`robot_taskgen` 是一个 Isaac Sim / Franka Panda / tabletop manipulation 项目，当前目标是搭建一个固定、可复现的机械臂仿真数据采集 pipeline。

项目的设计分工是：

- LLM 或 LLM-style sampler 只负责高层语义，例如 instruction、目标物体、目标区域。
- 程序 sampler 负责连续坐标采样，例如 object positions 和 `goal.target_position`。
- validator 负责检查场景是否合法。
- Isaac Sim loader 负责加载桌面、物体、Franka。
- RMPFlow / scripted primitive 负责底层运动生成、真实物理抓取、pick-place。
- demo recorder 负责记录统一格式的 states/actions/metadata。

LLM 不直接控制机械臂，原因是底层 joint action / gripper action 对实时性、碰撞、接触物理和安全性要求高，直接由语言模型输出不稳定、不可验证、不可复现。当前路线是 scripted expert + RMPFlow / IK-like motion generation，用确定性程序保证低层执行，再把成功轨迹作为后续 robot learning 数据。

当前重点是可复现的数据采集 pipeline，不是 policy training。

## 2. 当前完成阶段

| Phase | 名称 | 状态 | 关键脚本 | 输出 |
|---|---|---|---|---|
| Phase 1 | scene generation / validation | 已完成 MVP，支持 seed 可复现批量场景 | `scripts/generate_scene_config.py`, `scripts/generate_batch_scene_configs.py`, `scripts/validate_scene_config.py`, `scripts/validate_batch_scene_configs.py` | `configs/generated_scene_config.json`, `configs/generated_scenes/scene_*.json` |
| Phase 2 | Franka control | 已完成基础加载、joint control、gripper、reach 测试脚本 | `scripts/test_franka_load.py`, `scripts/test_franka_joint_control.py`, `scripts/test_gripper_open_close.py`, `scripts/test_reach_above_cube.py` | `outputs/franka_*.png`, `outputs/gripper_*.png`, `outputs/reach_*.png` |
| Phase 3 | real grasp | 已完成真实 DynamicCuboid 抓取 + lift candidate search | `scripts/test_real_grasp_lift.py`, `scripts/evaluate_real_grasp_batch.py` | `outputs/real_grasp_candidate_summary.json`, `outputs/real_grasp_batch_summary.json` |
| Phase 4 | real pick-place | 已完成真实 grasp 后的 segmented pick-place primitive | `scripts/test_real_pick_place.py` | `outputs/real_pick_place_summary.json`, `outputs/real_pick_place_candidate_summary.json` |
| Phase 5 | batch pick-place evaluation | 已完成批量调用单场景 pick-place 并汇总 | `scripts/evaluate_real_pick_place_batch.py` | `outputs/real_pick_place_batch_summary.json`, `outputs/real_pick_place_batch_summary_50.json` |
| Phase 6 | demo recorder / validator / manifest / dataset summary | 已完成 demo 记录、验证、manifest、dataset summary | `scripts/record_real_pick_place_demo.py`, `scripts/validate_demo.py`, `scripts/build_demo_manifest.py`, `scripts/record_real_pick_place_batch.py`, `scripts/summarize_demo_dataset.py` | `outputs/demos/demo_*/`, `outputs/demos/manifest.json`, `outputs/demos/batch_record_summary.json`, `outputs/demos/dataset_summary.json` |
| Phase 7 | LLM-style task generation interface | 已有本地 LLM-style template generator；还未接真实 LLM API | `scripts/generate_llm_style_task_templates.py` | `configs/llm_style_task_templates/task_*.json` |

## 3. 总体 pipeline

```text
LLM-style semantic task template
  -> scripts/generate_llm_style_task_templates.py
  -> task template JSON

task template JSON
  -> scripts/generate_scene_config.py
  -> program sampler fills object positions and target_position
  -> scene_config

scene_config
  -> scripts/validate_scene_config.py
  -> legal / illegal scene report

batch scene_config
  -> scripts/generate_batch_scene_configs.py
  -> scripts/validate_batch_scene_configs.py
  -> configs/generated_scenes/scene_*.json

scene_config
  -> scripts/load_scene_from_json.py or render/test scripts
  -> Isaac Sim scene loader
  -> table + DynamicCuboid target + FixedCuboid distractor
  -> Franka + RMPFlowController

Franka scene
  -> scripts/test_real_grasp_lift.py
  -> real grasp candidate search
  -> lift success checker

successful grasp
  -> scripts/test_real_pick_place.py
  -> segmented transport to target_position
  -> release + settle + retreat
  -> place success checker

single pick-place
  -> scripts/evaluate_real_pick_place_batch.py
  -> batch pick-place summary

single pick-place with recorder
  -> scripts/record_real_pick_place_demo.py
  -> states.jsonl + actions.jsonl + metadata.json
  -> scripts/validate_demo.py
  -> scripts/build_demo_manifest.py
  -> scripts/summarize_demo_dataset.py
```

## 4. 数据文件格式

### 4.1 task template / LLM-style template

示例文件：

- `configs/debug_task_template.json`
- `configs/llm_style_task_templates/task_000000.json`

核心字段：

- `task_id`: 任务 ID，例如 `task_0001` 或 `task_000000`。
- `instruction`: 自然语言指令。
- `task_type`: debug template 里是 `pick_place`；LLM-style template 当前不一定包含该字段。
- `objects`: 高层物体语义列表，只包含 `type` / `color`，不包含坐标。
- `goal.target_object`: debug template 中是结构化 spec，例如 `{"type": "cube", "color": "red"}`；LLM-style template 中可能是字符串，例如 `"yellow cube"`。
- `goal.target_region`: 当前 MVP 为 `right_side`。
- `source` / `notes`: LLM-style template 里用于说明来源和约束。

重要约束：LLM-style template 不包含 `position` / `target_position`。坐标由 program sampler 生成，不能由 LLM 直接控制。

### 4.2 scene_config

示例文件：

- `configs/generated_scene_config.json`
- `configs/generated_scenes/scene_*.json`

核心字段：

- `task_id`
- `instruction`
- `seed`
- `table`
  - `center`
  - `size`
  - `height`
- `objects`
  - `name`
  - `type`
  - `color`
  - `size`
  - `position`
- `goal`
  - `target_object`
  - `target_region`
  - `target_position`
- `camera`
  - `type`
  - `output_image`

当前 sampler 常量：

- `CUBE_SIZE = 0.05`，即 5cm 边长。
- table center z = `0.35`，table size z = `0.05`。
- table top z = `0.375`。
- cube center z = `0.4`。

注意：当前 `configs/generated_scenes/scene_*.json` 使用 5cm cube；`configs/generated_scene_config.json` 中仍可看到 6cm cube 和 z=0.405，可能是旧生成文件。以当前 `generate_scene_config.py` 和 batch scenes 为准。

### 4.3 demo metadata.json

每个 demo 目录包含 `metadata.json`，例如 `outputs/demos/demo_000000/metadata.json`。

核心字段：

- `demo_id`
- `scene_path`
- `seed`
- `instruction`
- `target_object`
- `target_position`
- `success`
- `grasp_status`
- `best_grasp_candidate_id`
- `grasp_final_z_delta`
- `place_success`
- `place_xy_error`
- `num_frames`
- `created_by_script`
- `demo_record_every_n_steps`
- `source_script`
- `status`
- `final_object_position`

manifest 中还会补充：

- `demo_dir`
- `metadata_path`
- `states_path`
- `actions_path`
- `states_lines`
- `actions_lines`
- `frame_count_matches`
- `stride`

### 4.4 states.jsonl

`states.jsonl` 是逐帧状态记录，每行是一个 JSON object。

每行主要包含：

- `frame`
- `sim_step`
- `phase`
- `joint_positions`
- `joint_velocities`
- `gripper_joints`
- `end_effector_position`
- `end_effector_orientation_wxyz`
- `objects`
  - 每个 object 的 `position`
  - 每个 object 的 `orientation_wxyz`

`phase` 来自 recorder 上下文，常见值包括：

- `reset`
- `above_pick`
- `grasp`
- `close_gripper`
- `lift`
- `move_to_place`
- `place_down`
- `open_gripper`
- `settle`
- `retreat`
- `done`

### 4.5 actions.jsonl

`actions.jsonl` 是逐帧控制意图记录，每行与 `states.jsonl` 对齐。

每行主要包含：

- `frame`
- `sim_step`
- `phase`
- `target_end_effector_position`
- `target_end_effector_orientation`
- `gripper_target`
- `candidate_id`

它不是低层 joint action label，而是 scripted expert 在当前阶段的 EE target / gripper target 记录。

### 4.6 manifest.json / dataset_summary.json

`outputs/demos/manifest.json` 是 demo 索引文件，用于把多个 demo 的 metadata 和文件路径汇总到一个入口。它包含：

- demo 数量
- success 数量
- total frames
- average frames
- average place error
- 每个 demo 的路径、结果、frame count、states/actions 路径

`outputs/demos/dataset_summary.json` 是更偏统计分析的汇总文件，用于数据集质量检查。它包含：

- official demo 过滤结果
- success rate
- frame 分布
- place error 分布
- candidate histogram
- phase counts
- warnings

## 5. 核心脚本调用关系

### 5.1 generate_scene_config.py

输入：

- 默认读取 `configs/debug_task_template.json`。
- 当前脚本本身没有 CLI 参数；路径由常量 `TASK_TEMPLATE_PATH` 和 `OUTPUT_SCENE_CONFIG_PATH` 决定。

输出：

- 默认写入 `configs/generated_scene_config.json`。

主要函数：

- `validate_task_template(task)`: 检查 MVP 只支持 `task_type="pick_place"`、两个 cube、颜色不重复、`target_region="right_side"`。
- `find_target_object_index(task_objects, target_object_spec)`: 在 template objects 中找到目标物体索引，要求唯一。
- `sample_object_positions(...)`: 分 target object 和 distractor object 的 workspace 采样。
- `sample_target_position(...)`: 在 right_side 的稳定区域采样放置目标点。
- `make_object_name(obj, index)`: 生成例如 `red_cube_0` 的具体 object name。
- `find_target_object_name(scene_objects, target_object_spec)`: 把语义目标 `{"type":"cube","color":"red"}` 映射成具体 object name。
- `generate_scene_config(task)`: 生成完整 scene_config。

当前采样范围：

- target object x: `0.46 ~ 0.56`
- target object y: `-0.25 ~ -0.18`
- distractor x: `0.38 ~ 0.62`
- distractor y: `-0.10 ~ 0.05`
- target_position right_side x: `0.58 ~ 0.75`
- target_position stable y: `-0.20 ~ 0.07`

说明：

- seed 来自 task 中的 `seed`。
- object z = `table_height + cube_size / 2`。
- `goal.target_object` 在 scene_config 中是具体名称，例如 `red_cube_0`。

### 5.2 validate_scene_config.py

输入：

- 默认读取 `configs/generated_scene_config.json`。
- `validate_batch_scene_configs.py` 会复用 `validate_scene(scene)` 检查 batch scenes。

主要检查：

- required fields: `task_id`, `instruction`, `seed`, `table`, `objects`, `goal`。
- table fields: `center`, `size`。
- goal fields: `target_object`, `target_region`, `target_position`。
- MVP object 数量必须为 2。
- object 必须有 `name`, `type`, `color`, `size`, `position`。
- object name 不重复。
- object type 只支持 `cube`。
- object 不能越过桌面边界。
- object z 必须等于 table top + half cube height。
- object 之间不能重叠。
- target_object 必须存在于 objects。
- target_region 当前必须为 `right_side`。
- target_position 必须在 table bounds 内，且 x 必须满足 right_side 定义。
- target_position z 必须等于目标物体中心高度。
- target_position 不能与任何 object 太近。

失败时：

- `validate_scene(scene)` 返回 `{"ok": false, "errors": [...], "warnings": [...]}`。
- CLI `main()` 会打印 JSON，并在失败时 `SystemExit("Scene config validation failed.")`。

### 5.3 test_real_grasp_lift.py

输入：

- `SCENE_CONFIG_PATH` 环境变量指定 scene_config。
- 未设置时默认 `configs/generated_scene_config.json`。

主要流程：

1. 加载 scene_config。
2. 添加 table。
3. target object 用 `DynamicCuboid`。
4. distractor 用 `FixedCuboid`。
5. 添加 Franka，base position 为 `[0.35, -0.65, 0.0]`。
6. 创建 `RMPFlowController`。
7. 给 target cube 和 gripper/finger prims 尝试绑定 high-friction material。
8. 生成 grasp candidate configs。
9. 对 candidate 逐个 reset world、open gripper、move to above_pick、move to grasp_pose、slow close、micro lift。
10. 第一个满足 `final_z_delta > 0.05` 的 candidate 视为成功。

candidate 参数：

- `candidate_id`
- `y_offset`
- `grasp_z_label`
- `grasp_z`
- `close_target`
- `orientation_label`
- `orientation`
- `lift_hold_mode`

候选集合：

- priority configs 先尝试经验有效组合。
- 后续网格包含 y offsets、close targets、grasp z、orientation。
- orientation 当前包含 `current_y180`, `x180`, `x90`。

grasp success 判断：

- `SUCCESS_Z_DELTA = 0.05`。
- lift 分段为 `probe_0.01`, `micro_0.02`, `continue_0.03`, `continue_0.04`。
- 如果 cube z delta 超过 0.05，则成功。
- 如果 lateral delta 太大、掉落、micro lift 不跟随，则提前判失败。

输出：

- `outputs/real_grasp_candidate_summary.json`
- 可能的截图：`outputs/real_grasp_*.png`，仅当 `REAL_GRASP_CAPTURE_IMAGES=1`。

### 5.4 test_real_pick_place.py

输入：

- `SCENE_CONFIG_PATH`
- `REAL_GRASP_MAX_CANDIDATES`
- `REAL_GRASP_START_CANDIDATE`
- `REAL_GRASP_CAPTURE_IMAGES`
- `REAL_PICK_PLACE_THRESHOLD`

当前启动策略：

- `REAL_GRASP_CAPTURE_IMAGES=0` 时 headless。
- `REAL_GRASP_CAPTURE_IMAGES=1` 时开 GUI 并允许截图。
- stdout/stderr 使用 line buffering，便于 `tee` 实时看日志。

主要流程：

1. 加载 scene_config。
2. 立即写 `outputs/real_pick_place_summary.json` 的 `status="running"` 占位 summary。
3. 加载 table、objects、Franka、RMPFlow。
4. 复用 grasp candidate search 逻辑。
5. grasp 成功后进入 `run_place_after_success(...)`。
6. place 阶段读取 `scene_cfg["goal"]["target_position"]`。
7. 使用当前真实 finger joints 保持 grasp，而不是重新压到 candidate target width。
8. 稳定到 carry height。
9. `move_ee_segmented_hold_gripper(...)` 分段 transport。
10. 到 target 上方 settle。
11. 下降到 place pose。
12. open gripper。
13. settle。
14. retreat。
15. 计算 `place_xy_error`。

pick-place 阶段：

- `Stabilize grasp at carry height`
- `Segmented transport to above target`
- `Settle above target`
- `Move grasped cube to place pose`
- `Opening gripper slowly`
- `Retreat after release`
- `Pick-place result`

place success 判断：

- `place_xy_error <= PLACE_XY_THRESHOLD`
- 默认 threshold = `0.06`

输出：

- `outputs/real_pick_place_summary.json`
- `outputs/real_pick_place_candidate_summary.json`
- 可选截图：`outputs/pick_place_*.png`

异常处理：

- Python exception 和 Ctrl+C 会写 error summary。
- 外部 SIGKILL 不能被 Python 捕获，但脚本开始后已有 `running` summary。

### 5.5 record_real_pick_place_demo.py

作用：

- 基于 `test_real_pick_place.py` 的真实 pick-place primitive 增加 recorder。
- 不是 scripted attach。

输入环境变量：

- `SCENE_CONFIG_PATH`
- `REAL_GRASP_MAX_CANDIDATES`
- `REAL_GRASP_START_CANDIDATE`
- `REAL_GRASP_CAPTURE_IMAGES`
- `DEMO_ID`
- `DEMO_OUTPUT_ROOT`
- `DEMO_RECORD_EVERY_N_STEPS`

主要 recorder 结构：

- `_next_demo_dir(root, demo_id)`: 创建 demo 目录和 frames 子目录。
- `set_record_context(...)`: 设置当前 phase、EE target、gripper target、candidate id。
- `DemoRecorder.record(...)`: 按 stride 写一行 states 和 actions。
- `DemoRecorder.write_metadata(...)`: 写 demo metadata 和 `outputs/real_pick_place_demo_summary.json`。
- `record_current_step(...)`: 在仿真 step 中被调用。

`DEMO_RECORD_EVERY_N_STEPS`：

- 控制 downsample stride。
- 例如 `5` 表示每 5 个 sim step 记录一帧。
- 最终 `done` frame 会强制记录。

输出目录结构：

```text
outputs/demos/demo_000000/
  metadata.json
  states.jsonl
  actions.jsonl
  frames/
```

当前 frames 目录存在，但默认 `REAL_GRASP_CAPTURE_IMAGES=0` 时不强调截图采集。

### 5.6 validate_demo.py

输入：

- `--demo_dir outputs/demos/demo_000000`
- 可选 `--require_success`

检查内容：

- `metadata.json`, `states.jsonl`, `actions.jsonl` 是否存在。
- JSON / JSONL 是否可读。
- metadata required keys 是否齐全。
- states/actions required keys 是否齐全。
- 无 NaN / Inf。
- states/actions 行数是否匹配 metadata `num_frames`。
- states/actions 每行 `frame`, `sim_step`, `phase` 是否一致。
- `sim_step` 是否单调递增。
- step delta 是否符合 `demo_record_every_n_steps`。
- required phases 是否都出现。
- 最后一帧是否是 `done`。
- metadata `final_object_position` 是否匹配最后一帧目标物体位置。
- metadata `place_xy_error` 是否可重算一致。

`--require_success`：

- 如果 metadata `success=false`，则 validator 直接失败。

### 5.7 build_demo_manifest.py

作用：

- 扫描 `outputs/demos/*/metadata.json`。
- 读取 metadata、统计 states/actions 行数。
- 写 `outputs/demos/manifest.json`。

默认行为：

- 排除名字包含 `_bak`, `backup`, `.bak` 的 demo 目录。
- 可用 `--include_backups` 包含备份目录。
- 可用 `--require_states_actions` 要求 states/actions 存在。

manifest 统计字段：

- `num_demos`
- `num_success`
- `num_failed`
- `success_rate`
- `total_frames`
- `average_num_frames`
- `average_place_xy_error_success_only`
- `demos`

### 5.8 record_real_pick_place_batch.py

作用：

- 批量遍历 `scene_*.json`。
- 对每个 scene 调用 Isaac Sim python 运行 `scripts/record_real_pick_place_demo.py`。
- 对每个 demo 调用 `scripts/validate_demo.py --require_success`。
- 批量结束后调用 `scripts/build_demo_manifest.py`。
- 增量写 `outputs/demos/batch_record_summary.json`，长任务中途也能保留进度。

关键参数：

- `--scene_dir`
- `--output_root`
- `--max_scenes`
- `--start_index`
- `--stride`
- `--max_candidates`
- `--timeout`
- `--overwrite`
- `--summary`

`batch_record_summary.json` 字段：

- `total`
- `success`
- `failed`
- `skipped`
- `success_rate`
- `stride`
- `max_candidates`
- `scene_dir`
- `output_root`
- `max_scenes`
- `start_index`
- `timeout`
- `results`

每个 result 记录：

- `scene_path`
- `demo_id`
- `demo_dir`
- `record_returncode`
- `validate_returncode`
- `status`
- `success`
- `grasp_status`
- `best_grasp_candidate_id`
- `place_success`
- `place_xy_error`
- `num_frames`
- `stride`
- `elapsed_sec`
- `error`

### 5.9 summarize_demo_dataset.py

作用：

- 从 manifest 构建数据集统计摘要。
- 默认 `official_only=True`，只保留 `demo_000000` 这种格式。
- 这会过滤掉例如 `demo_stride_5`。

主要统计：

- demo 数量和成功率。
- total / average / min / max frames。
- shortest / longest demo。
- place xy error 的平均、最小、最大。
- best / worst place demo。
- best grasp candidate histogram。
- phase counts total / by demo / average per demo。
- warnings。

输出：

- 默认 `outputs/demos/dataset_summary.json`。

## 6. 环境变量与命令速查

常用环境变量：

- `SCENE_CONFIG_PATH`: 指定当前输入 scene_config。
- `REAL_GRASP_MAX_CANDIDATES`: 限制 candidate 搜索数量。
- `REAL_GRASP_START_CANDIDATE`: 从某个 candidate index 开始，调试已知 candidate 时有用。
- `REAL_GRASP_CAPTURE_IMAGES`: `0` 为 headless/no screenshot，`1` 为 GUI/screenshot。
- `REAL_PICK_PLACE_THRESHOLD`: place xy error threshold，默认 `0.06`。
- `DEMO_ID`: 指定 demo 目录名。
- `DEMO_OUTPUT_ROOT`: demo 输出根目录，默认 `outputs/demos`。
- `DEMO_RECORD_EVERY_N_STEPS`: recorder stride。

### 生成场景

```bash
python3 scripts/generate_batch_scene_configs.py --num_scenes 10 --start_seed 0
```

### 验证场景

```bash
python3 scripts/validate_batch_scene_configs.py
```

### 运行单场景 pick-place

```bash
SCENE_CONFIG_PATH=configs/generated_scenes/scene_000000.json \
REAL_GRASP_MAX_CANDIDATES=15 \
REAL_GRASP_CAPTURE_IMAGES=0 \
/home/ubuntu/fruit/software/isaacsim/python.sh scripts/test_real_pick_place.py
```

### 批量 pick-place evaluation

```bash
python3 scripts/evaluate_real_pick_place_batch.py --max_scenes 50 --max_candidates 15 --timeout 900
```

### 单 demo recorder

```bash
SCENE_CONFIG_PATH=configs/generated_scenes/scene_000000.json \
REAL_GRASP_MAX_CANDIDATES=15 \
REAL_GRASP_CAPTURE_IMAGES=0 \
DEMO_ID=demo_000000 \
DEMO_RECORD_EVERY_N_STEPS=5 \
/home/ubuntu/fruit/software/isaacsim/python.sh scripts/record_real_pick_place_demo.py
```

### validate demo

```bash
python3 scripts/validate_demo.py --demo_dir outputs/demos/demo_000000 --require_success
```

### batch demo recorder

```bash
python3 scripts/record_real_pick_place_batch.py --max_scenes 10 --stride 5 --max_candidates 15 --overwrite
```

### build manifest

```bash
python3 scripts/build_demo_manifest.py
```

### summarize dataset

```bash
python3 scripts/summarize_demo_dataset.py --manifest outputs/demos/manifest.json --output outputs/demos/dataset_summary.json --official_only --print_details
```

## 7. 当前实验结果

以下结果来自已有 summary JSON，不是本次重新运行 Isaac Sim 得到。

| 文件 | 结果 |
|---|---|
| `outputs/real_grasp_batch_summary.json` | total=1, success=1, failed=0, success_rate=1.0 |
| `outputs/real_pick_place_batch_summary.json` | total=20, grasp_success=20, place_success=18, success_rate=0.9 |
| `outputs/real_pick_place_batch_summary_50.json` | total=50, grasp_success=50, place_success=49, success_rate=0.98, average_place_xy_error=0.03846 |
| `outputs/demos/batch_record_summary.json` | total=10, success=10, failed=0, skipped=0, success_rate=1.0, stride=5 |
| `outputs/demos/manifest.json` | num_demos=11, num_success=11, total_frames=15351, average_num_frames=1395.55 |
| `outputs/demos/dataset_summary.json` | official_only=true, num_manifest_demos=11, num_demos=10, num_success=10, total_frames=13552, average_place_xy_error_success_only=0.03661 |
| `outputs/real_pick_place_demo_summary.json` | latest demo summary shows success=true, place_success=true |

50-scene pick-place failure:

- seed 17
- status `place_failed`
- best_grasp_candidate_id 8
- grasp_final_z_delta `0.16896`
- place_xy_error `0.07495`
- threshold 默认 `0.06`

20-scene pick-place failures:

- seed 13: place failed badly in older summary, place_xy_error `8.46786`。
- seed 17: place_xy_error `0.07240`。

dataset summary warning:

- `demo_stride_5 excluded by official_only`

candidate histogram for official 10 demos:

- candidate 0: 3
- candidate 1: 3
- candidate 3: 3
- candidate 7: 1

## 8. 重要设计原则

- LLM 不直接控制机械臂。
- LLM 不输出 joint action。
- LLM-style template 不包含坐标。
- 坐标由 program sampler 生成。
- validator 比 prompt 更重要，因为 validator 是确定性安全边界。
- RMPFlow / primitive 保证低层执行稳定。
- real grasp 是 DynamicCuboid 真实物理接触，不是 scripted attach。
- recorder 固定 states/actions/metadata 格式，方便后续分析。
- 当前暂时不训练 policy。
- 当前暂时不做 RGB / VLA。
- RGB、policy training、VLA、LLM 闭环控制都是 Future Work。

## 9. 已知问题 / 风险

- `test_real_grasp_lift.py`、`test_real_pick_place.py`、`record_real_pick_place_demo.py` 中有较多复制代码，短期有利于调试，长期维护成本较高。
- `create_high_friction_material` / `apply_high_friction_to_object` 在部分脚本中有重复定义，虽然当前语法通过，但后续容易产生行为差异。
- grasp / pick-place 成功仍依赖 candidate search；某些 scene 可能需要更多 candidate 才能成功。
- place 成功对 target_position 可达性和 RMPFlow 轨迹稳定性敏感；seed 17 在 50-scene summary 中仍略超 0.06 threshold。
- `configs/generated_scene_config.json` 可能是旧的 6cm cube；当前 sampler 和 batch scenes 是 5cm cube。后续最好重新生成或明确这个文件是否只作 debug。
- `outputs/demos/demo_*` 数据较大，已经被 `.gitignore` 忽略，不应上传 GitHub。
- 项目中存在 `.bak` 脚本，例如 `record_real_pick_place_demo.py.bak_phase6_working`、`test_real_grasp_lift.py.bak_*`、`validate_demo.py.bak_phase6_working`，后续可整理或归档。
- 部分早期 test 脚本默认 GUI/headless False，容易在无显示或 GUI 卡顿时影响调试；批量/长期运行应优先 headless。
- `render_batch_scenes.py` 和 `load_scene_from_json.py` 依赖 viewport capture，按设计需要 Isaac Sim GUI 或可用 viewport。
- `summarize_demo_dataset.py` 中 `parse_exclude_demo_ids` 出现两次定义，后一个覆盖前一个；当前不影响运行，但建议后续清理。

## 10. 下一步建议

短期建议，不涉及 policy training：

1. 完善 LLM-style task generator：支持更多颜色、目标区域、instruction 模板，但仍只输出高层语义 JSON。
2. 增加 task template schema validator：特别是兼容 `goal.target_object` 为 structured spec 或字符串两种格式。
3. 完善 README：给出项目目标、目录结构、环境要求、常用命令、不要用系统 Python 跑 Isaac 脚本等规则。
4. 把本文档拆分或补充到 `docs/pipeline_overview.md`、`docs/data_schema.md`、`docs/experiment_results.md`。
5. 增加更多 target_region / instruction diversity，但每个 region 都需要程序 sampler 和 validator 明确规则。
6. 生成更正式的实验表格：记录 scene 数、candidate 数、success rate、平均 place error、失败 seed。
7. 可选：整理 scripts 中历史 `.bak` 文件，或统一放入归档目录。
8. 可选：后续接本地 LLM / Ollama，但只生成高层 task JSON，不生成坐标和 action。
9. 可选：为 current sampler 输出写一个小型 schema/consistency check，避免 `generated_scene_config.json` 与 batch scenes 的 cube size 不一致。

## 11. 附录：脚本清单

| 脚本 | 用途 |
|---|---|
| `scripts/build_demo_manifest.py` | 扫描 demo metadata，生成 `outputs/demos/manifest.json`。 |
| `scripts/evaluate_real_grasp_batch.py` | 批量调用真实 grasp lift 脚本并汇总成功率。 |
| `scripts/evaluate_real_pick_place_batch.py` | 批量调用真实 pick-place 脚本并汇总 grasp/place 成功率。 |
| `scripts/generate_batch_scene_configs.py` | 用不同 seed 批量生成 `configs/generated_scenes/scene_*.json`。 |
| `scripts/generate_llm_style_task_templates.py` | 本地生成 LLM-style 高层语义 task templates，不调用真实 LLM。 |
| `scripts/generate_scene_config.py` | 从 debug task template 采样 object positions 和 target_position，生成 scene_config。 |
| `scripts/load_scene_from_json.py` | 在 Isaac Sim 中从 `generated_scene_config.json` 加载桌面和 DynamicCuboid 并截图。 |
| `scripts/record_real_pick_place_batch.py` | 批量录制 pick-place demo，逐个 validate，并更新 manifest。 |
| `scripts/record_real_pick_place_demo.py` | 运行真实 pick-place 并记录 states/actions/metadata。 |
| `scripts/render_batch_scenes.py` | 批量渲染 `scene_*.json` 为 top-down 图片。 |
| `scripts/summarize_demo_dataset.py` | 从 manifest 生成 dataset-level 统计摘要。 |
| `scripts/test_camera_rgb.py` | 早期 Camera RGB 采集测试。 |
| `scripts/test_create_scene.py` | 最小 Isaac Sim world + DynamicCuboid 创建测试。 |
| `scripts/test_franka_joint_control.py` | Franka joint position control 测试。 |
| `scripts/test_franka_load.py` | Franka 加载和截图测试。 |
| `scripts/test_gripper_open_close.py` | Franka gripper open/close/reopen 测试。 |
| `scripts/test_lift_dynamic_cube.py` | 早期 DynamicCuboid lift 调试脚本。 |
| `scripts/test_reach_above_cube.py` | RMPFlow 到达 cube 上方测试。 |
| `scripts/test_real_grasp_lift.py` | 当前真实物理 grasp + lift candidate search 主脚本。 |
| `scripts/test_real_pick_place.py` | 当前真实 pick-place 主脚本，复用 grasp candidate search 并执行 place。 |
| `scripts/test_scripted_attach_lift.py` | 早期 scripted attach lift 对照测试，不属于真实抓取 pipeline。 |
| `scripts/test_tabletop_scene.py` | 早期 tabletop scene + camera RGB 测试。 |
| `scripts/test_viewport_capture.py` | viewport capture 基础测试。 |
| `scripts/validate_batch_scene_configs.py` | 批量验证 `configs/generated_scenes/scene_*.json`。 |
| `scripts/validate_demo.py` | 验证单个 recorded demo 的 metadata/states/actions 一致性。 |
| `scripts/validate_scene_config.py` | 验证单个 scene_config 合法性。 |

## 静态检查记录

本次文档整理期间运行了：

```bash
python3 -m py_compile scripts/*.py
```

结果：通过。该命令只做语法编译，没有运行 Isaac Sim app。
