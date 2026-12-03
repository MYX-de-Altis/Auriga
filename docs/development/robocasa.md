# RoboCasa365 Reproduction

Auriga runs RoboCasa365 kitchen episodes with a PandaOmron mobile manipulator through the same physical path as RoboDojo: an Auriga-owned MuJoCo worker behind `Harness.execute`. This page gives the two reported results (the technical-report condition and the leaderboard-compliant development condition) and how their step limits differ, says how to reproduce each, how to run the official sequential protocol, and how to check that a tree still gives the model the bytes each evaluated condition gave it. Field-level details are in [Configuration](configuration.md#robocasa-kitchen-backend-robocasa).

## Result

Two results are reported, measured under different conditions. They are **not directly comparable**: the conditions
differ in the step limit, in the task feedback the actor receives during the episode, and in more ([Step
limits](#step-limits), [Why the two results differ](#why-the-two-results-differ)).

| | Technical-report condition | Leaderboard-compliant development condition |
| --- | --- | --- |
| Condition file | [`configs/robocasa-report.json`](../../configs/robocasa-report.json) | [`configs/robocasa-dev.json`](../../configs/robocasa-dev.json) |
| Measured by | the frozen v1 package of the technical report, which is not published; this condition reproduces its model-visible behaviour ([parity evidence](#parity-evidence-of-the-technical-report-condition)) | the development run's code; this tree gives the model the bytes of revision `48f64ee` (that code plus one later step-economy fix to the base calibration; [Verifying a reproduction](#verifying-a-reproduction)) |
| Cells | all 2,500 cells of [`robocasa365-target50-dev`](../../benchmarks/robocasa365-target50-dev/README.md): 50 tasks × seeds 1–50, split `target`, layout 0 | `partition-t340`: 18 atomic tasks × seeds 1–10 and 32 composite tasks × seeds 1–5 (340 cells) |
| Step limit | none | the official per-task horizon H |
| Success signal during the episode | the live task predicates and the success flag on every result, the success check's source on request; the episode ends at the first success read at the end of a stage program | none; the task's success conditions restated from RoboCasa's public `_check_success` source in the prompt |
| Result | **71.8%** (1,794 / 2,500) | **62.0%** task-weighted (220 / 340 cells) |
| Atomic / Composite-Seen / Composite-Unseen | 836/900 (92.9%) / 484/800 (60.5%) / 474/800 (59.25%) | 72.2% / 53.8% / 58.8% |

### Technical-report result

| Item | Value |
| --- | --- |
| Cells | 50 Target50 tasks × environment seeds 1–50 on split `target`, layout 0, one fresh worker process per episode: 2,500 episodes, every cell of `robocasa365-target50-dev` |
| Condition | the technical-report condition ([below](#technical-report-condition)): `gpt-6-astra` with reasoning effort `high` (forwarded unchanged), 100 completed model responses per episode, no native step limit, no wall-clock cap, the live task predicates on every result, RGB from `agentview`, `wrist` and `navview` with RPent's world maps and the SAM 3.1 object table, fresh memory per episode and no native memories, no sandbox |
| Result | **71.8%** (1,794 / 2,500; 95% interval 70.4–73.0, seed-cluster bootstrap with 20,000 resamples). As recorded with the evaluation, 98 designated Composite-Seen cells (14 tasks × seeds 6–12) use the outcome of their reruns |
| Per category | Atomic 836/900 (92.9%), Composite-Seen 484/800 (60.5%), Composite-Unseen 474/800 (59.25%). On this balanced panel the episode rate equals the 18/16/16 task-weighted rate |

One episode stopped by the evaluation framework counts as a failure. The frozen v1 package that measured
these numbers ran on a different simulator stack (MuJoCo 3.9.0) than the development result below (MuJoCo 3.3.1), and
open-loop trajectories differ between the two, so an outcome reproduction needs that stack as well as the served model
`gpt-6-astra`. RoboCasa can also draw a different scene for the same seed in another process: compare a reproduction
with these numbers by per-task rates, never cell by cell.

### Leaderboard-compliant development result

| Item | Value |
| --- | --- |
| Panel | [`partition-t340.json`](../../benchmarks/robocasa365-target50-dev/partition-t340.json) of [`robocasa365-target50-dev`](../../benchmarks/robocasa365-target50-dev/README.md): the 18 atomic tasks on seeds 1–10 and the 32 composite tasks on seeds 1–5, split `target`, one fresh worker process per cell |
| Condition | [`configs/robocasa-dev.json`](../../configs/robocasa-dev.json) |
| Rule | `first_launch_strict`: each cell's first launch; an unscored or missing cell counts as a failure |
| Successes | 220 of 340 cells |
| Task-weighted score | **62.0%** = (18 × 72.2 + 16 × 53.8 + 16 × 58.8) / 50 over the category means of per-task success rates: Atomic 72.2%, Composite-Seen 53.8%, Composite-Unseen 58.8% |

This is a development measurement on the `target` split under the official per-task horizon, **not** a RoboCasa365 leaderboard result: the official protocol is split `pretrain`, seed 7 and 50 sequential resets per task ([below](#official-sequential-protocol)). The condition lists each task's success conditions to the model, restated from RoboCasa's `_check_success` source ([Public task rules](#public-task-rules)); no run of the same condition without them is reported, so 62.0% stands only for the condition with them.

### Stack of the reported run

The stack of the development result (the technical-report result's stack is described [above](#technical-report-result)):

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
| [`configs/robocasa-report.json`](../../configs/robocasa-report.json) | The technical-report condition: the model-visible behaviour of the frozen v1 package that measured the technical report's result, with ground-truth task feedback and no native step limit; independent episodes, split `target` ([below](#technical-report-condition)). |

What the development and official conditions set:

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

The development and official files also pin `rgb_proprio_v1`, completion guidance `none` with bounded continuation and recovery evidence, `robot_information` and `robot_policy_step` disabled, no wait, no self-briefing and no external perception. Machine paths (`backend.python`, `backend.root`, `robocasa.assets_path`, `robocasa.sam_endpoint`, `model.codex_home`) belong in a machine-local copy. A RoboCasa run needs the Codex agent backend.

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

`robocasa.public_task_rules` is off in code; only the development and official condition files turn it on (the technical-report condition refuses it), and the reported 62.0% was measured with it. The catalogue covers the 50 Target50 tasks, so other RoboCasa365 tasks run with `robocasa.public_task_rules=false`.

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

## Step limits

**The official per-task horizon.** RoboCasa365's dataset registry gives every task a horizon H in control steps, the
calls of `env.step` at 20 Hz: from 450 to 4,350 for the Target50 tasks (OpenDrawer 750). The official policy
evaluation (the openpi RoboCasa loop through the RoboCasa gym wrapper) steps the environment until the first success or
until H steps have run; the wrapper reads `env._check_success()` after every step, so a success at step H counts. This
tree pins the Target50 horizons in [`horizons.json`](../../auriga/robot/backends/robocasa/horizons.json); the worker
reads the installed RoboCasa's registry and refuses a horizon that differs from the pinned table.

**How the leaderboard-compliant conditions enforce it** (`robocasa.horizon=official`, which needs
`robocasa.success_check=every_step`): every `env.step` the worker makes goes through one wrapper
([`termination.py`](../../auriga/robot/backends/robocasa/termination.py)). It refuses every step once the episode is
over, counts the step, reads `env._check_success()` exactly once after it and nowhere else, ends the episode right after
the first step whose check succeeds, and otherwise ends it after exactly H steps. The steps a stage program spends
outside its motions (holds, backoffs, gripper ramps, the base calibration) count like any other step; a program the end
interrupts stops between two steps, and its receipt reports the steps it ran. The actor sees how many steps remain (the
task prompt's native execution budget and `native_steps_remaining` in every execute result), never a success signal.

**What the technical-report condition does instead** (`robocasa.horizon=none`, `robocasa.success_check=action_end`):
RPent's facade runs RoboCasa with `ignore_done`, so there is no native step limit; the worker declares
`action_budget.native_step_limit: null` with the source `robocasa_ignore_done`. The worker reads `env._check_success()`
when it builds a result or the evaluation, that is at the end of every stage program, and the task-feedback tools and
RPent's world-map record read it again on request and after every action. A success read at the end of a stage program
ends the episode. Otherwise the episode ends when the actor's 100 completed model responses are used up or when the
actor stops after its continuation turns (`任务还没完成，请继续。`); there is no wall-clock cap. A success reached in the
middle of a stage program and lost again before its end does not count, and a success reached after more than H steps
does.

### Why the two results differ

Neither number can be converted into the other:

- **Step limit**: none against H. An episode under the technical-report condition can spend more control steps than the
  official horizon allows.
- **Task feedback**: the technical-report condition shows the live task predicates and the success flag after every
  action, offers the success check's source on request and ends the episode at the first success read at the end of a
  stage program, so the actor knows when it has succeeded. The development condition gives no success signal; its prompt restates the task's
  success conditions from the public source.
- **Observations**: `agentview`, `wrist` and the non-official `navview` camera with RPent's world maps, against the three
  official policy cameras with the worker's own depth-derived world points; both have the SAM 3.1 object table.
- **Sandbox**: none (the actor's shell can read host files) against the OS sandbox without a package index.
- **Model route**: `gpt-6-astra` forwarded unchanged against `gpt-6-astra` forwarded as `gpt-6.2-astra`; which model
  the provider served for the technical-report run is not checked here.
- **Simulator stack**: MuJoCo 3.9.0 against MuJoCo 3.3.1.
- **Panel and aggregation**: all 2,500 cells against the 340 cells of `partition-t340`, task-weighted.
- **Selection rule**: the technical-report result uses the rerun outcomes of 98 designated cells; the development result
  takes the first launch of every cell.
- **Code**: the frozen v1 package against the development run's code (reproduced by revision `48f64ee`).
  `configs/robocasa-report.json` reproduces the v1 package's model-visible behaviour on this tree, not its outcomes.

### Running each

- **Leaderboard-compliant development result**: [Running](#running) steps 1–4 with `configs/robocasa-dev.json` and
  `partition-t340.json`; report `first_launch_strict`.
- **Technical-report result**: [Running](#running) steps 1 and 3 with `configs/robocasa-report.json` (no sandbox host
  requirement: the condition has no sandbox), and generate the manifest from `robocasa365-target50-dev` **without**
  `--partition`, which gives all 2,500 cells ([group README](../../benchmarks/robocasa365-target50-dev/README.md#the-technical-report-condition));
  report with `robocasa_report.py`: `first_launch_strict`, and with `--queue` the `first_verdict` view.

## Technical-report condition

[`configs/robocasa-report.json`](../../configs/robocasa-report.json) reproduces the model-visible behaviour of the frozen
v1 package that measured the technical report's RoboCasa365 result. It is the v1-parity condition of revision
`48f64ee`, which was checked against that package, restored as the six `robocasa.legacy_*` switches (names kept from
`48f64ee`, so its archives load). Each switch defaults to `false`, is documented in
[Configuration](configuration.md#robocasa-kitchen-backend-robocasa) and is refused by every compliance profile:

| Setting | What it gives the actor | Requires; refused with |
| --- | --- | --- |
| `robocasa.legacy_worker_contract` | Capabilities with `task`, `split`, `seed` and `native_evaluator`, without `observer_video` and `versions`; robot state without the torso height | `legacy_observation_contract`; refused with `episode_identity=instruction_only` |
| `robocasa.legacy_task_queries` | The tools `success_criteria` (the source of the task's `env._check_success`) and `task_progress` (its live predicates, floats rounded to 4 decimals, and whether it passes now), and `task_progress` on every executed result | `legacy_observation_contract`; refused with `success_check=every_step` |
| `robocasa.legacy_navview_camera` | The base-mounted camera `navview` (`mobilebase0_navview`), not an official policy camera | `cameras=rpent_v1` |
| `robocasa.legacy_world_maps` | RPent's EnvState world maps (25 records kept) behind RPent's own `back_project_batch` and `query_world_map`, stage `target_px` and the object table; RPent's record reads RPent's success check after every action | `cameras=rpent_v1`; excludes `state_record`; refused with `success_check=every_step` |
| `robocasa.legacy_observation_contract` | The v1 package's texts, frozen byte for byte: its observation contract, the shared ARX execution text and handoff policy, the robot-information briefing first, the task prompt's sentence that the environment ends execution on its terminal condition, the report guidance and the frozen tool definitions | `legacy_navview_camera` and `legacy_world_maps`; refused with `public_task_rules` and every execution switch |
| `robocasa.legacy_continuation` | The continuation turn `任务还没完成，请继续。` with the recovery advice without native-step budgets | none |

The file also states every other setting that decides the condition, including those at their defaults: `compliance`
`none`, `success_check` `action_end`, `horizon` `none`, `trial_protocol` `independent`, `cameras` `rpent_v1`,
`state_record` `none`, `episode_identity` `full`, `public_task_rules` and every execution switch `false`, `object_table`
and `guidance` `true`, `sam_timeout_s` 30 and `object_table_max_rows` 20; the model block `gpt-6-astra`, `high`, 100
completed responses, the alias `gpt-5.6-terra=gpt-6-sol` only, `http_503_provider_unavailable`, no compaction rewrite
and no native memories; `rgb_proprio_v1`, completion guidance `none` with bounded continuation and recovery evidence, no
sandbox, no wait, `robot_information` and `robot_policy_step` disabled, no self-briefing and no external perception.
`robocasa.sam_endpoint` belongs in the machine-local configuration, as for the other conditions.

**What it discloses.** The condition hands the actor evaluator internals and the episode identity: the live task
predicates and the success flag in every result, the source of the success check, the task class, split and seed in the
startup capabilities, and the statement that the episode ends when the task's `_check_success()` passes. Its run label
is `robocasa-rgb-proprio-world-map-privileged-task-predicates-v1` ([Actor Information
Boundary](actor-information-boundary.md)). Without a sandbox the actor's shell can also read the host's files, the run's
private worker directory included. It exists only to reproduce the technical-report measurement; no compliance profile
admits any of its switches, and it is not a leaderboard condition.

**Frozen texts.** The definitions are data, not generated text: [`robocasa_report_tools.json`](../../auriga/runtime/tools/plugins/robocasa_report_tools.json)
holds the v1 `robot_action`, `success_criteria`, `task_progress` and `object_table` definitions as `48f64ee` rendered
them, [`robocasa_tools.json`](../../auriga/robot/backends/robocasa/robocasa_tools.json) RPent's two world-map contracts
(RPent `d903f38`, Apache-2.0), and [`robocasa_guidance.py`](../../auriga/cortex/context/robocasa_guidance.py) the
observation contract and guidance (`REPORT_*`). Their handlers are the current ones. The tests check that the frozen
`robot_action` schema accepts exactly what the current stage contract accepts and that every executor constant its text
states is still the executor's value; the frozen schemas leave 103 bounds unstated in prose (`robot_action` 87), a pinned
exemption of the prose-bounds rule. Two defects of the measured condition are kept, not fixed: the observation contract
says `robot_action` is not available for this backend although it is the physical tool, and the execution text,
handoff policy and `stage_execution` record are the ARX ones although the PandaOmron has a single arm.

**Known differences from the v1 package**, none of them in what the model reads except the first:

- The Codex working directory is the run directory, which the queue names `<task>__target__g<seed>__l0`; the v1 package
  named it differently, and Codex shows the path to the model in its environment context.
- The model aliases are the v1 package's (`gpt-6-astra` forwarded unchanged); `48f64ee`'s parity file also forwarded
  `gpt-6-astra` as `gpt-6.2-astra`, the route of a later rerun. Aliases are not model-visible.
- The v1 worker refused a program-level `clearance` field (an executor feature that was off in the condition); this tree
  has no such feature, and the frozen `robot_action` schema cannot send the field.
- Observer records: `public_task_rules` is `null`, `backend.query` events are internal and carry a status, a failed
  native close is reported as `environment_close_error`, a retry gets a fresh memory directory, and the relay records
  `retryable: true` on its HTTP 503 path.
- More read-only tools are marked safe to run in parallel than in the v1 package; this changes how concurrent calls are
  scheduled, not their results (every RoboCasa tool still runs in arrival order).
- `Harness.backend_query` checks every query reply with the privileged-field filter of the observation policy, and the
  run's manifest lists `lift_masks` among the world-map queries.

### Parity evidence of the technical-report condition

The v1 package is not published, so these checks compare this tree with revision `48f64ee`, whose v1-parity condition
was checked against the v1 package itself (its startup render, its continuation loop, its worker on the same fixture
inputs and the recorded effective configuration of a run of it). The goldens hold this tree's renders:

| Gate | What is compared | Where |
| --- | --- | --- |
| Startup payload | Prompt, thread settings, developer instructions, dynamic tools, catalogue, complete `thread/start`, first turn and a full `robot_capabilities` read of the fixture cell: 0 differences, key order included, against `48f64ee`'s render of its parity condition (and the 6 fields of its v1 render) | [`robocasa_report_startup.json`](../../tests/fixtures/robocasa_report_startup.json), `test_robocasa_identity_render.ReportPayloadTests` |
| Continuation turns | Every turn and recovery context of the scripted episode, equal to `48f64ee`'s parity render and its v1 golden | [`robocasa_report_continuation.json`](../../tests/fixtures/robocasa_report_continuation.json), `test_robocasa_continuation` |
| Worker contract | Capabilities, queries, robot state, observation shape, privileged replies, receipts and progress messages, equal to `48f64ee`'s v1 worker golden apart from the `clearance` scenario above | [`robocasa_report_worker.json`](../../tests/fixtures/robocasa_report_worker.json) ([`tests/robocasa_report_worker.py`](../../tests/robocasa_report_worker.py)), `test_robocasa_worker.ReportConditionTests` |
| Effective configuration | Every effective value, equal to `48f64ee`'s parity condition except `robocasa.sam_endpoint` (machine-local), the model aliases (above) and the three settings this tree does not have (`continuation`, `public_task_rules_catalog`, `motion_early_stop`, which `48f64ee` left at their defaults) | [`robocasa_report_effective_config.json`](../../tests/fixtures/robocasa_report_effective_config.json), `test_config.RoboCasaConfigFileTests` |
| Worker command line | `--object-table --legacy-worker-contract --legacy-task-queries --legacy-navview-camera --legacy-world-maps`, in `48f64ee`'s order | `test_robocasa_backend` |

What the condition reproduces is the model-visible behaviour (startup payload, continuation turns, worker replies on CPU
fixtures). An outcome reproduction of 71.8% also needs the v1 simulator stack and the served model `gpt-6-astra`; the
physical tool replay ([RoboCasa Tool Replay](robocasa-tool-replay.md)) needs that stack, a GPU and recordings that are
not published.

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
   Technical-report condition: the same group with `configs/robocasa-report.json` and no partition (all 2,500 cells), on the simulator stack and served model of the [technical-report result](#technical-report-result); its case directories are named by their case identity, as the condition has no compliance profile.
5. Official protocol: the stack check, the scene-equality check, the sequential development smoke, then the official run, its continuation after a queue restart and the report, as the [official group README](../../benchmarks/robocasa365-target50-official/README.md) shows. Start and finish a chain set on one frozen tree.

## Verifying a reproduction

Run from the checkout under test with `PYTHONPATH=.:tests`; none of these needs a simulator, model or GPU.

```sh
python scripts/robocasa_identity_render.py render --condition dev --ignore-local-config --out /tmp/dev.json
python scripts/robocasa_identity_render.py compare /tmp/dev.json --render tests/fixtures/robocasa_dev_startup.json
python scripts/robocasa_identity_render.py render --condition official --ignore-local-config --out /tmp/official.json
python scripts/robocasa_identity_render.py compare /tmp/official.json --render tests/fixtures/robocasa_dev_startup.json
python scripts/robocasa_continuation_render.py --config configs/robocasa-dev.json --ignore-local-config --out /tmp/continuation.json
python scripts/robocasa_identity_render.py render --condition report --ignore-local-config --out /tmp/report.json
python scripts/robocasa_identity_render.py compare /tmp/report.json --render tests/fixtures/robocasa_report_startup.json
python scripts/robocasa_continuation_render.py --config configs/robocasa-report.json --ignore-local-config --out /tmp/report-continuation.json
python tests/robocasa_report_worker.py --out /tmp/report-worker.json
python -m unittest test_robocasa_identity_render test_robocasa_continuation test_robocasa_stages test_robocasa_trial_protocol test_robocasa_worker
```

- **Startup payload**: the prompt, thread settings, developer instructions, dynamic tools, registry catalogue, `thread/start`, first turn and a full `robot_capabilities` read of the fixture cell equal [`robocasa_dev_startup.json`](../../tests/fixtures/robocasa_dev_startup.json) with 0 differences, key order included; the official condition renders the same bytes (trial 0 on the fixture's trial kitchen). Against an archived run, `compare --codex-raw <run>/codex-raw.jsonl` with that cell's `--task`, `--seed` and `--instruction`.
- **Continuation turns**: the scripted episode's continuation turns equal [`robocasa_dev_continuation.json`](../../tests/fixtures/robocasa_dev_continuation.json) for both conditions.
- **Technical-report condition**: its startup payload, continuation turns, worker outputs and effective configuration equal their goldens ([parity evidence](#parity-evidence-of-the-technical-report-condition)); `compare` exits 1 on any difference.
- **Stage receipts**: the executor's receipts with every switch off and with the development switches on equal [`robocasa_stage_receipts.json`](../../tests/fixtures/robocasa_stage_receipts.json) and [`robocasa_dev_stage_receipts.json`](../../tests/fixtures/robocasa_dev_stage_receipts.json) (`tests/robocasa_dev_receipts.py`).
- **Cases**: `derive_cases.py` reproduces `cases.csv` and `partition-t340.json` byte for byte from the in-tree protocol grid [`source/target50-2500.json`](../../benchmarks/robocasa365-target50-dev/source/target50-2500.json) (2,500 cells as task, seed, category and layout, no outcomes; `test_benchmark_group` checks it). The official and sequential-development `group.json` files are unchanged since the reported run. The development `group.json` was reworded afterwards, with identical cases: the reported run's manifests recorded `group_definition_sha256` `a14b743b06e1a0a218ddc12722297e489862a052d9c344db44ceb29d93062b10` for the earlier wording, and a manifest generated from this tree records `e385ff1bcbea0c4029737be4d74d6a47fc54f4c400a329fa1eb6b04dd496e8be` ([group README](../../benchmarks/robocasa365-target50-dev/README.md)). The grid's `cases` are the same bytes as those of the grid file the earlier wording pinned (sha256 `a741a49b22ab834989226ffb06d384cf818dfe40efe2f686163663dfff24ea62`); only the descriptive fields before them differ.
- **Tool replay** (needs the simulator stack): [RoboCasa Tool Replay](robocasa-tool-replay.md) replays a recording's tool calls through a tree; replaying one recording with two trees back to back on one host compares their native execution. The recordings of the reported run are not published.

## Limits

- Development numbers are not leaderboard numbers; this page reports no result of the official protocol.
- RoboCasa can draw a different scene for the same task and seed in another process; compare per-cell outcomes only with scene fingerprints (`robocasa_report.py --scene-fingerprints`), otherwise compare rates.
- The model route is part of the condition (relay aliases above); served models can differ by provider. The technical-report condition forwards `gpt-6-astra` unchanged; whether a provider still serves that model is not checked here.
- The technical-report result was measured by a package this repository does not publish; its condition here reproduces that package's model-visible behaviour, checked against `48f64ee`, and an outcome reproduction needs the package's simulator stack.
- The execution switches are tested on CPU stand-ins. The step-cost model was fitted on the `robot_action` motion receipts of one earlier Target50 development run of 340 episodes, under the v1-parity condition of `48f64ee`, which presents the model what the technical-report condition (`configs/robocasa-report.json`) presents (its model route may have differed), with the v1 executor at speed 1 and without step economy. Only control steps against measured travel were fitted; no task outcome enters the fit. The run's cells were not recorded with the constants, so it may be the t340 panel itself. Its spreads are estimates.
- No check pins the RoboCasa package digest; record it.
- Run archives of earlier revisions can carry configuration keys this tree no longer has: `Config.from_dict` refuses them (`unknown_config_keys`), so resuming, replaying in the Workbench or continuing such a queue needs the revision that wrote it. The report scripts read archives directly and do not depend on it. Conversely, this tree's queue refuses a RoboCasa queue on a frozen checkout whose `RoboCasaConfig` declares a setting this tree does not have (`unified_config_incompatible:robocasa.<setting>`): that checkout would fill the setting with its own default, which the configuration sent from here can neither set nor record. The check reads the configured environment's own section, so a gateway-launched RoboColiseum case is refused the same way (`unified_config_incompatible:robocoliseum.<setting>`).
- The native audit (`audit_run.py --profile native`) expects planned, dispatched and actual trace references that RoboCasa receipts do not carry.
