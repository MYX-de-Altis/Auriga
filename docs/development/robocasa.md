# RoboCasa365 Reproduction

Auriga runs RoboCasa365 kitchen episodes with a PandaOmron mobile manipulator through the same physical path as RoboDojo: an Auriga-owned MuJoCo worker behind `Harness.execute`. This page says how to reproduce the reported development result, how to run the official sequential protocol, and how to check that a tree still gives the model the bytes the evaluated condition gave it. Field-level details are in [Configuration](configuration.md#robocasa-kitchen-backend-robocasa).

## Result

| Item | Value |
| --- | --- |
| Panel | [`partition-t340.json`](../../benchmarks/robocasa365-target50-dev/partition-t340.json) of [`robocasa365-target50-dev`](../../benchmarks/robocasa365-target50-dev/README.md): the 18 atomic tasks on seeds 1–10 and the 32 composite tasks on seeds 1–5, split `target`, one fresh worker process per cell |
| Condition | [`configs/robocasa-dev.json`](../../configs/robocasa-dev.json) |
| Rule | `first_launch_strict`: each cell's first launch; an unscored or missing cell counts as a failure |
| Successes | 220 of 340 cells |
| Task-weighted score | **62.0%** = (18 × 72.2 + 16 × 53.8 + 16 × 58.8) / 50 over the category means of per-task success rates: Atomic 72.2%, Composite-Seen 53.8%, Composite-Unseen 58.8% |

This is a development measurement on the `target` split under the official per-task horizon, **not** a RoboCasa365 leaderboard result: the official protocol is split `pretrain`, seed 7 and 50 sequential resets per task ([below](#official-sequential-protocol)). The condition lists each task's success conditions to the model, restated from RoboCasa's `_check_success` source ([Public task rules](#public-task-rules)); no run of the same condition without them is reported, so 62.0% stands only for the condition with them.

### Stack of the reported run

| Part | Version |
| --- | --- |
| Auriga | this repository. Compared with the revision that produced the result, what the model reads (the startup payload and the continuation turns), the stage receipts of the fixture scenarios, the effective configuration apart from the keys of settings this tree no longer has, and the worker command lines are byte-identical; the goldens of [Verifying a reproduction](#verifying-a-reproduction) pin the first two. |
| RPent (`backend.root`) | RLinf/RPent at `d903f38175736acfda8f45aa237745e1737fff39` (2026-10-23), Apache-2.0 |
| RoboCasa interpreter (`backend.python`) | Python 3.10 with robosuite 1.5.2, MuJoCo 3.3.1, numpy 2.2.5 and torch 2.7.0; RoboCasa whose dataset-registry horizons equal the pinned [`horizons.json`](../../auriga/robot/backends/robocasa/horizons.json) (RoboCasa 1.0.1; the worker refuses another table) |
| Model | `gpt-6-astra` requested by Codex and forwarded by the model relay as `gpt-6.2-astra` (`model.request_model_aliases`), effort `high`, 100 delivered completions per episode |
| Segmentation | SAM 3.1 (`services/vggt_height/sam31`, started with `--text-only`) at `robocasa.sam_endpoint` (default `http://127.0.0.1:8333`; the condition files leave it at the default) |

Every run records `capabilities.versions` (robocasa, robosuite and MuJoCo versions, the RPent commit) and the provider-reported served models (`robocasa_report.py` `process.served_models`). The stack check of the [official group](../../benchmarks/robocasa365-target50-official/README.md#stack-check) prints the installed RoboCasa's identity, including `robocasa_package_sha256`, which the worker also records in every trial snapshot of the official protocol; no check pins that digest, so record it with a reproduction.

## Conditions

| File | Condition |
| --- | --- |
| [`configs/robocasa-dev.json`](../../configs/robocasa-dev.json) | The development condition of the result: independent episodes, split `target`. |
| [`configs/robocasa-official.json`](../../configs/robocasa-official.json) | The same condition on the official sequential protocol: `robocasa.trial_protocol=official_sequential` and split `pretrain`. The actor sees exactly what the development condition shows. |
| [`configs/robocasa-sequential-dev.json`](../../configs/robocasa-sequential-dev.json) | The official condition on split `target`, for the protocol smoke of the [sequential development group](../../benchmarks/robocasa365-target50-sequential-dev/README.md), a precondition of an official run. |

What both conditions set:

| Setting | Value | Effect |
| --- | --- | --- |
| `robocasa.compliance` | `policy_observations_v2` | The fail-closed profile below; configuration load refuses every setting it forbids. |
| `robocasa.success_check`, `horizon` | `every_step`, `official` | One `env._check_success()` after every `env.step` (the official gym wrapper's order); the first success ends the episode; otherwise it ends after the task's registry horizon. |
| `robocasa.cameras`, `state_record` | `official_v1`, `observation_v1` | The official policy cameras `agentview`, `agentview_right`, `wrist`; the worker's own record (RGB, rendered depth, camera parameters, world map) behind `back_project_batch`, `query_world_map`, stage `target_px` and `object_table`. |
| `robocasa.episode_identity` | `instruction_only` | Only the language instruction identifies the episode; an exception's text reaches a reply only as one of the worker's request codes. |
| `robocasa.guidance`, `public_task_rules` | `true` | The RoboCasa365 domain guidance and the task's [public success conditions](#public-task-rules). |
| `robocasa.object_table` | `true` | SAM 3.1 text masks lifted on the observation record. |
| Execution switches | `true` | `stage_step_receipts`, `preview_step_estimates`, `speed_control`, `step_economy`, `carry_safety` ([below](#execution-switches)). |
| `features.sandbox_enabled`, `sandbox_package_egress` | `true`, `false` | The actor's Codex app-server and programs in the OS sandbox without a package index; no Harness source is mounted. |
| `model.*` | `gpt-6-astra`, `high`, 100 completions, aliases `gpt-5.6-terra=gpt-6-sol` and `gpt-6-astra=gpt-6.2-astra`, `http_503_provider_unavailable`, no compaction rewrite, no native memories | Kept exactly as run: the aliases are how the relay of the reported run served the model, so they are part of the evaluated condition. `gpt-6-astra=gpt-6.2-astra` applies to every request for the actor's model. `gpt-5.6-terra=gpt-6-sol` applies only to a request that names `gpt-5.6-terra`, which nothing in this tree asks for (the Codex model and its memory extraction and consolidation models are `gpt-6-astra`, and native memories are off); it can only rewrite a request the Codex binary makes for that model by itself. Every request through the actor's relay, whatever model it names, counts against the 100 completions, and a rewritten one's events carry `requested_model` and `model_alias_to`. A reproduction through another provider route is a different condition; record its served models. |

Both files also pin `rgb_proprio_v1`, completion guidance `none` with bounded continuation and recovery evidence, `robot_information` and `robot_policy_step` disabled, no wait, no self-briefing and no external perception. Machine paths (`backend.python`, `backend.root`, `robocasa.assets_path`, `robocasa.sam_endpoint`, `model.codex_home`) belong in a machine-local copy. A RoboCasa run needs the Codex agent backend.

### Compliance profile

`policy_observations_v2` keeps two parts of the RoboCasa365 leaderboard's agentic rule: no ground-truth success signal during the episode and no memory across episodes. Its observations go beyond the official RGB-only policy observation: the official RGB cameras and proprioception plus simulator-rendered metric depth and per-frame camera intrinsics and extrinsics, as world points behind `back_project_batch`, `query_world_map`, the `robot_action` stage field `target_px` and `object_table` (the `lift_masks` query), and SAM 3.1 masks. The profile name is kept for compatibility with the archives of `48f64ee`. A run's manifest lists the declared world-map queries under `actor_information_disclosure.world_map_queries`: `object_table` runs now list `lift_masks` too, where `48f64ee` runs list only `back_project_batch` and `query_world_map`, under the unchanged label `robocasa-rgb-proprio-world-map-no-task-truth-v1` ([Actor Information Boundary](actor-information-boundary.md)). Host side the profile adds:

- **Evaluator-field guard**: `task_progress`, `success`, `first_success_step`, `reward` and the other `EVALUATOR_FIELDS` are refused at any depth of capabilities, observations, receipts, query replies and program-readable artifacts.
- **Relay closure**: when the native terminal arrives, the model relay cancels calls in flight and refuses every later request before the episode is marked done; a closure it cannot confirm stops the run as an unscored infrastructure failure.
- **Durable verdict**: the terminal's success is stored at once and scores the episode when the evaluation is missing.
- **Fresh memory and opaque cases**: each attempt gets its own empty grasp-memory directory and a random case token as its directory name; a resumed thread, operator task notes, self-briefing and a visual review model are refused.
- **Pre-start relaunch rule**: only an attempt that provably executed no native step is relaunched after a declared native failure.

What the actor reads: the language instruction with the native step budget, the public task rules, the observation contract (the published cameras, the measured robot state, the world-point reads), the RoboCasa execution contract and guidance, and the tool contracts. None of it says when or why an episode ends. A turn that ends before the terminal is followed by the neutral continuation `请依据当前观察和工具回执继续。` with the neutral recovery wording.

### Episode end

The worker publishes the ended terminal on the running program's progress channel before the program returns and writes the private verdict record `native_verdict.json`. A terminal that latches after the host's reply deadline is not lost: the worker refuses every later request with the neutral `robot_request_refused`, which hands the Harness the terminal, and without a later request the episode summary and the queue read the verdict record.

## Public task rules

RoboCasa365 publishes no task rule pages. The public task rules shown to the model are **restated from RoboCasa's public `_check_success` source**: for each Target50 task its `_check_success` and every helper, fixture state update and setup step it depends on, read in robocasa 1.0.1 at upstream commit `425684d332f135f5b30a40b321f52d15a0fe9250` and reviewed independently against the same source. Every condition defined through a fixture joint names the moving part, its axis relative to the fixture's front, its travel and the threshold as a fraction of it, checked against the RoboCasa fixture model files, and the states the fixtures draw visibly are stated as evidence. The catalogue is [`robocasa_task_rules_v2.json`](../../auriga/cortex/context/robocasa_task_rules_v2.json); the Workbench appends the task's `public_rules` under `Task success conditions:` after the task text, and the guidance adds one sentence asking the actor to check each condition against measured evidence before it ends a turn as complete.

`robocasa.public_task_rules` is off in code; only the three shipped condition files turn it on, and the reported 62.0% was measured with it. The catalogue covers the 50 Target50 tasks, so other RoboCasa365 tasks run with `robocasa.public_task_rules=false`.

The text is static: the same for every episode of a task, fixed before the episode starts, with no pose, layout, seed, split or predicate value of the episode. The run archives the record (`public_task_rules` in the manifest: version, `catalog_sha256`, source commit and lines, text). The catalogue file also holds provenance the actor never reads (thresholds, source lines, notes, review records, earlier rule versions, fixture-model digests); its bytes are pinned by `catalog_sha256`, so it is kept as run. A benchmark run of a task without an entry is refused. Whether rules restated from the success-check source are admissible under a given leaderboard's "no ground-truth success signal" rule is for that leaderboard to decide; no evaluator output reaches the actor while the episode runs.

## Execution switches

Each defaults to `false`, is passed to the worker as a flag only when on, and changes how the arm moves or what receipts report, never what the actor may observe.

- **`stage_step_receipts`**: every execute stage row adds `native_steps` and `native_step_parts` (motion, holds, gripper, backoff, re-record hold, carry check, tuck, base calibration, wait); the rows sum to `executed_native_steps`.
- **`preview_step_estimates`**: a preview prices every stage with the data-fitted cost model of [`step_costs.py`](../../auriga/robot/backends/robocasa/step_costs.py) (`estimated_native_steps`, its range and terms, program totals, and with the horizon `native_steps_remaining` and `estimate_exceeds_remaining`, a mark that never refuses).
- **`speed_control`**: arm stages take `speed_preset` (`slow`, `normal`, `fast`, `faster`) or `speed_scale` (0.25–2.0), echoed as `effective_speed`. The OSC controller caps the Cartesian speed, so a scale s sets overhead terms only (`motion.speed_terms`); `normal` is the motion without the switch:

| Term | Rule | slow 0.8 | normal 1.0 | fast 1.25 | faster 1.5 |
| --- | --- | --- | --- | --- | --- |
| Joint-path waypoint spacing | 0.08 × s rad | 0.064 | 0.08 | 0.1 | 0.12 |
| Control steps per waypoint, at most | ceil(6 / s) | 8 | 6 | 5 | 4 |
| Convergence, share of the tolerance | min(0.8, 0.5 × s) | 0.4 | 0.5 | 0.625 | 0.75 |
| Post-motion hold steps | 2 / s, halves up | 3 | 2 | 2 | 1 |
| Stall window (move / press / sweep / probe) | default / s, at least 3 | 31/15/19/13 | 25/12/15/10 | 20/10/12/8 | 17/8/10/7 |
| Arc/twist waypoint spacing | 4 × s deg | 3.2 | 4 | 5 | 6 |

- **`step_economy`**: savings that change no stage target, each reported where it applies: no steps for an open of a gripper already open, opens that end once the fingers settle, one final hold per program instead of a hold per arm motion, the constant base command map instead of the calibration probe until a drive contradicts it, and the carry profile and tuck only while the jaws hold something.
- **`carry_safety`**: rules that keep a held object in the jaws, from the robot's own measurements only: the carry gate before a base stage drives with an insecure grasp (`insecure_grasp_for_carry` unless `accept_insecure_grasp`), a carry check that fails on a grip shift, a stop on the first grip-shift warning while carrying, a carry yaw-rate cap, guard readings in every control step, partial losses, grasp reports, and twists that never ratchet a held object open. `robot_action` declares `api_version` `2.2`.

## Official sequential protocol

`robocasa.trial_protocol=official_sequential` runs the official openpi RoboCasa loop one trial per run. The loop seeds numpy once, builds one environment per task with `gym.make("robocasa/<task>", split="pretrain", seed=7)` and runs 50 trials, trial k being `env.reset()` #k+1 stepped until the first success or the horizon. Here trial k is its own worker process: it seeds numpy, builds the environment as the loop does ([`environment.py`](../../auriga/robot/backends/robocasa/environment.py) `OfficialKitchen`, with the one declared override `use_camera_obs=False`), restores the random state trial k-1 left after its last `env.step` (`env.rng`, the numpy global state, `random`) from the snapshot [`trial.py`](../../auriga/robot/backends/robocasa/trial.py) writes, and makes the trial's single reset. A successor refuses a missing, altered, mismatched or foreign-stack snapshot; it never draws a fresh seed. When the actor stops before the terminal, the observer steps the hold action until the terminal, which is scored.

The stack must be the official one: RoboCasa 1.0.1 with its own construction files (sha256 in `trial.OFFICIAL_SOURCES` and in the group's `group.json`), numpy 2.2.5, MuJoCo 3.3.1, `PYTHONHASHSEED=0`, and the counter fixture's insertion-ordered geom list (`list(dict.fromkeys(valid_geoms))` where RoboCasa 1.0.1 has `list(set(valid_geoms))`, whose order changes between processes). That last item modifies the RoboCasa 1.0.1 source, so an "official scenes" claim reads "RoboCasa 1.0.1 plus the order fix".

Each task's trials are one queue chain (trial k `depends_on` trial k-1 and inherits its snapshot). The [official group](../../benchmarks/robocasa365-target50-official/README.md) holds the 2,500 trials and the commands; [`robocasa_official_report.py`](../../scripts/robocasa_official_report.py) reports per-task first-launch success, the category means as the leaderboard fields, chain integrity, and the leaderboard JSON only for the complete protocol. It also reports the actor-only success, which counts a success during the hold steps after the actor stopped as a failure: per task `actor_successes` and `actor_success_rate`, per category `actor_successes` and `actor_task_mean_success_rate`, and in aggregate `actor_successes`, `actor_success_rate` and `actor_weighted_success_rate`. The leaderboard fields and `--leaderboard-json` keep the official loop's count, which includes such a success. No official-protocol result is reported yet. Nothing of the protocol reaches the actor: the trial index, reset ordinal, snapshots and hold steps live only in private records.

### The scene-equality check

[`robocasa_scene_equality.py`](../../auriga/apps/replay/robocasa_scene_equality.py) is the model-free evidence that a trial draws the official loop's scene: per task, the literal official loop in one process against one fresh worker process per trial, comparing the scene fingerprint (episode metadata, object poses, `qpos`/`qvel`, the model XML digest), `env.rng` before the reset and after scripted hold steps, the physics after them, the step count and success. Run it on the official stack before an official run ([commands](../../benchmarks/robocasa365-target50-official/README.md#scene-equality-check-on-the-gpu-host)). Because stepping consumes `env.rng`, trial k > 0 of two agents is a different scene; only per-task rates compare.

## Running

1. Prepare the RoboCasa interpreter (stack above), an RPent checkout at the recorded commit as `backend.root`, the RoboCasa assets, and a SAM 3.1 service with `--text-only` ([services README](../../services/vggt_height/README.md)).
2. Meet the [sandbox host requirements](configuration.md#host-requirements-and-the-queue-preflight); the queue preflight refuses a host without them.
3. Write a machine-local copy of the condition with the machine paths and `model.codex_home`; change nothing else.
4. Development panel: generate the manifest from `robocasa365-target50-dev` with `partition-t340.json`, launch it with the evaluation queue and report with `scripts/robocasa_report.py` (`first_launch_strict`), as the [group README](../../benchmarks/robocasa365-target50-dev/README.md) shows.
5. Official protocol: the stack check, the scene-equality check, the sequential development smoke, then the official run, its continuation after a queue restart and the report, as the [official group README](../../benchmarks/robocasa365-target50-official/README.md) shows. Start and finish a chain set on one frozen tree.

## Verifying a reproduction

Run from the checkout under test with `PYTHONPATH=.:tests`; none of these needs a simulator, model or GPU.

```sh
python scripts/robocasa_identity_render.py render --condition dev --ignore-local-config --out /tmp/dev.json
python scripts/robocasa_identity_render.py compare /tmp/dev.json --render tests/fixtures/robocasa_dev_startup.json
python scripts/robocasa_identity_render.py render --condition official --ignore-local-config --out /tmp/official.json
python scripts/robocasa_identity_render.py compare /tmp/official.json --render tests/fixtures/robocasa_dev_startup.json
python scripts/robocasa_continuation_render.py --config configs/robocasa-dev.json --ignore-local-config --out /tmp/continuation.json
python -m unittest test_robocasa_identity_render test_robocasa_continuation test_robocasa_stages test_robocasa_trial_protocol
```

- **Startup payload**: the prompt, thread settings, developer instructions, dynamic tools, registry catalogue, `thread/start`, first turn and a full `robot_capabilities` read of the fixture cell equal [`robocasa_dev_startup.json`](../../tests/fixtures/robocasa_dev_startup.json) with 0 differences, key order included; the official condition renders the same bytes (trial 0 on the fixture's trial kitchen). Against an archived run, `compare --codex-raw <run>/codex-raw.jsonl` with that cell's `--task`, `--seed` and `--instruction`.
- **Continuation turns**: the scripted episode's continuation turns equal [`robocasa_dev_continuation.json`](../../tests/fixtures/robocasa_dev_continuation.json) for both conditions.
- **Stage receipts**: the executor's receipts with every switch off and with the development switches on equal [`robocasa_stage_receipts.json`](../../tests/fixtures/robocasa_stage_receipts.json) and [`robocasa_dev_stage_receipts.json`](../../tests/fixtures/robocasa_dev_stage_receipts.json) (`tests/robocasa_dev_receipts.py`).
- **Cases**: `derive_cases.py` reproduces `cases.csv` and `partition-t340.json` byte for byte from the in-tree protocol grid [`source/target50-2500.json`](../../benchmarks/robocasa365-target50-dev/source/target50-2500.json) (2,500 cells as task, seed, category and layout, no outcomes; `test_benchmark_group` checks it). The official and sequential-development `group.json` files are unchanged since the reported run. The development `group.json` was reworded afterwards, with identical cases: the reported run's manifests recorded `group_definition_sha256` `a14b743b06e1a0a218ddc12722297e489862a052d9c344db44ceb29d93062b10` for the earlier wording, and a manifest generated from this tree records `e385ff1bcbea0c4029737be4d74d6a47fc54f4c400a329fa1eb6b04dd496e8be` ([group README](../../benchmarks/robocasa365-target50-dev/README.md)). The grid's `cases` are the same bytes as those of the grid file the earlier wording pinned (sha256 `a741a49b22ab834989226ffb06d384cf818dfe40efe2f686163663dfff24ea62`); only the descriptive fields before them differ.
- **Tool replay** (needs the simulator stack): [RoboCasa Tool Replay](robocasa-tool-replay.md) replays a recording's tool calls through a tree; replaying one recording with two trees back to back on one host compares their native execution. The recordings of the reported run are not published.

## Limits

- Development numbers are not leaderboard numbers; this page reports no result of the official protocol.
- RoboCasa can draw a different scene for the same task and seed in another process; compare per-cell outcomes only with scene fingerprints (`robocasa_report.py --scene-fingerprints`), otherwise compare rates.
- The model route is part of the condition (relay aliases above); served models can differ by provider.
- The execution switches are tested on CPU stand-ins. The step-cost model was fitted on the `robot_action` motion receipts of one earlier Target50 development run of 340 episodes, under a parity condition this tree no longer has, with the v1 executor at speed 1 and without step economy. Only control steps against measured travel were fitted; no task outcome enters the fit. The run's cells were not recorded with the constants, so it may be the t340 panel itself. Its spreads are estimates.
- No check pins the RoboCasa package digest; record it.
- Run archives of earlier revisions can carry configuration keys this tree no longer has: `Config.from_dict` refuses them (`unknown_config_keys`), so resuming, replaying in the Workbench or continuing such a queue needs the revision that wrote it. The report scripts read archives directly and do not depend on it. Conversely, this tree's queue refuses a RoboCasa queue on a frozen checkout whose `RoboCasaConfig` declares a setting this tree does not have (`unified_config_incompatible:robocasa.<setting>`): that checkout would fill the setting with its own default, which the configuration sent from here can neither set nor record. The check reads the configured environment's own section, so a gateway-launched RoboColiseum case is refused the same way (`unified_config_incompatible:robocoliseum.<setting>`).
- The native audit (`audit_run.py --profile native`) expects planned, dispatched and actual trace references that RoboCasa receipts do not carry.
