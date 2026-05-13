# 30-Episode Real Robot Data Plan for GR00T-N1.5

This plan is for a small but useful real-robot fine-tuning set in GR00T/LeRobot
format. It assumes a tabletop manipulation task:

> Pick a target object from the table and place it into a target container or
> marked region.

If your task is different, keep the same episode balance and replace the object,
placement, and disturbance descriptions.

## Target Dataset Shape

Recommended dataset path:

```text
demo_data/real_robot.pick_place_30/
```

Expected layout:

```text
demo_data/real_robot.pick_place_30/
├── meta/
│   ├── episodes.jsonl
│   ├── info.json
│   ├── modality.json
│   └── tasks.jsonl
├── data/chunk-000/
│   ├── episode_000000.parquet
│   └── ...
└── videos/chunk-000/
    └── observation.images.<camera_name>/
        ├── episode_000000.mp4
        └── ...
```

Each episode should contain:

- `observation.state`: concatenated robot state vector.
- `action`: concatenated robot action vector.
- `timestamp`: seconds from episode start.
- `task_index`: language task id from `meta/tasks.jsonl`.
- `episode_index`, `index`, `next.done`, and optionally `next.reward`.
- Video MP4 aligned with the parquet timeline.

Use 20-30 FPS if possible. For a 30-episode set, prefer short clean episodes of
8-25 seconds over long wandering demonstrations.

## Language Tasks

Use one canonical instruction per object, plus one validity label if you keep
the existing GR00T demo convention.

```jsonl
{"task_index": 0, "task": "pick the red block from the table and place it in the bin"}
{"task_index": 1, "task": "pick the blue block from the table and place it in the bin"}
{"task_index": 2, "task": "pick the yellow cup from the table and place it on the tray"}
{"task_index": 3, "task": "pick the green marker from the table and place it in the holder"}
{"task_index": 4, "task": "pick the sponge from the table and place it in the bowl"}
{"task_index": 5, "task": "valid"}
{"task_index": 6, "task": "invalid"}
```

For training, keep language stable. Do not use many paraphrases in a 30-episode
set; variation should mostly come from robot/object/camera states.

## Episode Distribution

Use this split:

- 22 clean successful demonstrations.
- 4 success demonstrations with mild disturbances.
- 2 recovery demonstrations where the first grasp or approach is imperfect but
  the robot finishes successfully.
- 2 invalid or failed demonstrations for filtering and debugging only.

Train first on the 28 valid/success or recovery episodes. Keep the 2 invalid
episodes available for data-quality checks, not for the first fine-tune.

## Collection Rules

Keep these constant:

- Same camera mount and intrinsics within the whole dataset.
- Same table, container, and robot base location unless the episode says
  "layout variation".
- Same control mode and action representation across all episodes.
- Same `modality.json` mapping for every episode.

Vary these deliberately:

- Object start position: left, center, right, near, far.
- Object yaw: 0, 45, 90, random.
- Place target location: front, center, rear of container or tray.
- Lighting: normal, slightly dim, side light.
- Background clutter: none, light distractors, nearby non-target object.
- Approach path: direct, side approach, slightly higher approach.

Quality gates per episode:

- Object is visible at the first frame.
- Robot hand/end-effector is visible during approach and grasp.
- No long idle segment before or after the task.
- Action and state timestamps are monotonic and aligned to video.
- Final frame clearly shows task completion or failure.

## The 30 Episodes

| Episode | Task | Object Start | Placement Target | Variation | Label | Use |
|---:|---|---|---|---|---|---|
| 000 | red block to bin | center-near | bin center | baseline clean | valid | train |
| 001 | red block to bin | left-near | bin center | clean | valid | train |
| 002 | red block to bin | right-near | bin center | clean | valid | train |
| 003 | red block to bin | center-far | bin center | clean | valid | train |
| 004 | red block to bin | left-far | bin front | object yaw 45 deg | valid | train |
| 005 | red block to bin | right-far | bin rear | object yaw 90 deg | valid | train |
| 006 | blue block to bin | center-near | bin center | baseline clean | valid | train |
| 007 | blue block to bin | left-near | bin front | clean | valid | train |
| 008 | blue block to bin | right-near | bin rear | clean | valid | train |
| 009 | blue block to bin | center-far | bin center | side approach | valid | train |
| 010 | blue block to bin | left-far | bin center | object yaw 45 deg | valid | train |
| 011 | blue block to bin | right-far | bin center | light distractor object | valid | train |
| 012 | yellow cup to tray | center-near | tray center | baseline clean | valid | train |
| 013 | yellow cup to tray | left-near | tray left | clean | valid | train |
| 014 | yellow cup to tray | right-near | tray right | clean | valid | train |
| 015 | yellow cup to tray | center-far | tray center | slightly dim light | valid | train |
| 016 | yellow cup to tray | left-far | tray center | cup rotated/tilted start | valid | train |
| 017 | green marker to holder | center-near | holder | baseline clean | valid | train |
| 018 | green marker to holder | left-near | holder | marker yaw 90 deg | valid | train |
| 019 | green marker to holder | right-near | holder | marker yaw random | valid | train |
| 020 | green marker to holder | center-far | holder | light distractor object | valid | train |
| 021 | sponge to bowl | center-near | bowl center | baseline clean | valid | train |
| 022 | sponge to bowl | left-near | bowl center | soft object deformation | valid | train |
| 023 | sponge to bowl | right-near | bowl rear | side approach | valid | train |
| 024 | red block to bin | center-near | bin center | human moves distractor after start | valid | train |
| 025 | blue block to bin | left-near | bin center | object nudged 2-4 cm during approach | valid | train |
| 026 | yellow cup to tray | right-near | tray center | brief partial occlusion by gripper | valid | train |
| 027 | green marker to holder | center-far | holder | first grasp slips, regrasp succeeds | valid | train |
| 028 | sponge to bowl | left-far | bowl center | failed grasp, episode stopped | invalid | debug only |
| 029 | red block to bin | right-far | bin center | wrong object touched first | invalid | debug only |

## Suggested Train/Eval Split

For a first quick fine-tune:

- Train: episodes `000-023`, `024-027`.
- Holdout open-loop eval: episodes `004`, `011`, `016`, `020`, `027` if you can
  afford to exclude them from training.
- Debug only: episodes `028-029`.

For only 30 episodes, the most practical version is:

- Train on 28 valid episodes.
- Use `scripts/eval_policy.py --plot` on 5 trajectories to inspect whether the
  predicted actions follow the demonstrated actions.
- Do not trust closed-loop deployment until you collect at least 10 more heldout
  episodes or run very slow guarded robot trials.

## Modality Recommendations

Choose the closest built-in config:

- Single SO-100/SO-101 style arm: `--data-config so100` or `so100_dualcam`.
- Unitree G1 upper body: `--data-config unitree_g1`.
- Fourier GR1 arms only: `--data-config fourier_gr1_arms_only`.
- Custom robot: create a custom config using `module:ClassName`.

If using a single arm with one gripper, a minimal `modality.json` looks like:

```json
{
  "state": {
    "single_arm": {"start": 0, "end": 5},
    "gripper": {"start": 5, "end": 6}
  },
  "action": {
    "single_arm": {"start": 0, "end": 5},
    "gripper": {"start": 5, "end": 6}
  },
  "video": {
    "webcam": {"original_key": "observation.images.webcam"}
  },
  "annotation": {
    "human.task_description": {"original_key": "task_index"}
  }
}
```

If your robot action is joint-position control, make `action` the commanded
joint positions. If your robot action is Cartesian delta control, make `action`
the commanded end-effector delta and use a custom data config with the matching
state/action keys.

## First Commands After Collection

Load and inspect the dataset:

```bash
python scripts/load_dataset.py \
  --dataset-path demo_data/real_robot.pick_place_30 \
  --embodiment-tag new_embodiment \
  --video-backend decord \
  --plot-state-action
```

Fine-tune, adjusting `--data-config` and batch size to your robot/GPU:

```bash
python scripts/gr00t_finetune.py \
  --dataset-path demo_data/real_robot.pick_place_30 \
  --embodiment-tag new_embodiment \
  --data-config so100_dualcam \
  --video-backend decord \
  --num-gpus 1 \
  --batch-size 16 \
  --max-steps 3000 \
  --save-steps 500 \
  --output-dir outputs/real_robot_pick_place_30
```

Run open-loop evaluation:

```bash
python scripts/eval_policy.py --plot \
  --embodiment-tag new_embodiment \
  --model-path outputs/real_robot_pick_place_30/checkpoint-3000 \
  --data-config so100_dualcam \
  --dataset-path demo_data/real_robot.pick_place_30 \
  --video-backend decord \
  --modality-keys single_arm gripper \
  --trajs 5
```

