# RoboColiseum integration

The RoboColiseum backend consumes official Genie Sim CoRobot requests. Genie Sim owns the simulator, task
progression and scores; Auriga supplies policy replies through the same Harness admission boundary used by actor
and program tools. This page covers the backend, the switches of the Season II submission configuration, the local
runner and the Season II case builder. Serving robocoliseum.ai jobs is [hosted mode](robocoliseum-hosted.md); what
the model may see is [submission compliance](../design/robocoliseum-submission-compliance.md).

## Environment and configuration

Use the pinned Auriga environment ([`environment.yml`](../../environment.yml),
[`requirements.lock.txt`](../../requirements.lock.txt)). The G2 arm solver is an external native prerequisite: the
`ik_solver` CPython 3.12 wheel and the `IK-SDK` directory of the Genie Sim checkout. Its IK-only URDF does not
certify gripper contact geometry, and it is never downloaded during import. The native Isaac interpreter and assets
stay separate from the Auriga interpreter. The CoRobot wire needs `msgpack` (`pip install -e '.[robocoliseum]'`,
or `requirements.lock.txt`, which pins it); RoboDojo and RoboCasa never import it.

The submission configuration is [`configs/robocoliseum-submission-s2.json`](../../configs/robocoliseum-submission-s2.json)
(the G2 OmniPicker robot) with one `robocoliseum` overlay per robot in
[`configs/robocoliseum-submission-s2-profiles.json`](../../configs/robocoliseum-submission-s2-profiles.json). It
selects `backend.environment=robocoliseum`, `gpt-6.2-astra` with effort `high`, no model completion cap, no episode
wall budget and the [pose-goal IK objective](../../third_party/robocoliseum/README.md); the solver still checks joint
limits and FK residuals. Deployment bindings (bridge host and port, `ik_sdk`, `control_binding`,
`ik_solver_config`, `ik_urdf`) come from the local case or the hosted embodiment overlay. Set
`robocoliseum.sam_endpoint` to a SAM 3.1 `/segment` service for object measurements; the public tool reports
unavailable when the service or formal geometry is absent.

### Backend facts

The RoboColiseum `RobotBackend` ([`backend.py`](../../auriga/robot/backends/robocoliseum/backend.py)) declares
the facts that shared modules read through [`factory.py`](../../auriga/robot/backends/factory.py) instead of
comparing `backend.environment`. RoboDojo and RoboCasa declare their own startup facts (`benchmark_name`,
`arx_operation_notes`, `public_task_rules`, `native_failures`, `actor_harness_source`) and none of the others,
which keep their RoboDojo defaults, so their runs are unchanged by them.

| Fact | RoboColiseum value | Effect |
| --- | --- | --- |
| `actor_harness_source`, `actor_harness_source_files` | `True`; the four G2 files `runtime/actions/robocoliseum.py`, `robot/backends/robocoliseum/contract.py`, `robot/backends/robocoliseum/kinematics.py`, `perception/depth/segmented_surface.py` | The actor's `/harness` snapshot is `actor_source.published_files("robocoliseum")`: the shared `actor_source.SOURCE_FILES` followed by these files. |
| `run_provenance` | `("robocoliseum_runtime", "robocoliseum-native-v1")` | The manifest's `data_origin` and `runtime_protocol`. The episode summary's `runtime_protocol` is the same value (the evaluated revision wrote `robodojo-native-v1` there), so an ended RoboColiseum terminal is attributed to `robocoliseum_environment`; archives of `59e0cb8` keep `robodojo_environment`. The authority is a label only: outcome, score and success do not read it. The capabilities still name the CoRobot wire protocol. |
| `model_budget_frozen_before_requests` | `True` | A Codex run records its model-request ledger before the first request, so a zero-call resume keeps the budget it started with. |
| `per_robot_frames` | `True` | Each robot reports its own calibrated frame (RoboDojo `env_origin`, G2 `base_link`), so `geometry_query` and `depth_query` publish the per-robot-frame texts. Other environments get the `env_origin` texts. |
| `relay_transport_evidence`, `relay_pinned_status_retry` | `True`, `True` | The Codex relay sends one POST per counted attempt with private transport diagnostics, and keeps the pinned status classifier's retry verdict for provider configuration errors. |
| `native_count_after_unconfirmed` | `"unknown"` | After an unconfirmed dispatch or stop, `Harness.execute` reports the native step count as unknown. |
| `benchmark_name`, `arx_operation_notes`, `public_task_rules`, `native_failures` | `"RoboColiseum"`, `True`, `False`, `(GPU_OOM,)` | Workbench startup facts and the retryable native failure. |

`robot/model/geometry.py` is byte-identical to the evaluated revision `59e0cb8`, so every geometry result's
`implementation_digest` (the file's sha256) and `build_scene` `builder_digest` match that tree. The
`env_origin` geometry help of RoboDojo and RoboCasa runs is produced in `runtime/tools/handlers.geometry_query`
from the owner's reply. A `geometry_query` batch reply labels its outer `frame_id` `env_origin` for every robot, as
the evaluated revision did, while each G2 per-query result is in `base_link`
([submission record](../submission/robocoliseum-season2-984582cd.md#evaluated-code)).

A non-default `robocoliseum.*` setting outside `backend.environment="robocoliseum"` is refused
(`robocoliseum_settings_require_robocoliseum_backend`), as `robocasa.*` is outside RoboCasa; this includes
`submission_compliance` and `contact_geometry`. `Config.load` validates each layered file on its own, so RoboColiseum
settings belong in a file that also sets `backend.environment` (a copy of the condition file), not in
`configs/auriga.local.json`.

RoboColiseum's own tools with new names, `object_table`
([`segmented_surface.py`](../../auriga/perception/depth/segmented_surface.py)) and `robot_base_move` (with
`chassis_control`), are appended after the built-in tools and replace none; `tool_specs` plugins come after them. Its
`robot_action` replaces the built-in of that name (`replaces_builtin`) and keeps its position.

## Observation and motion contracts

`robot_observe` publishes the RGB cameras, measured arm/waist/head state and the available official depth and
calibration. RGB/depth/calibration snapshot identities are checked. `capture_id` identifies a formal request
bundle, never a fabricated Isaac tick; unavailable physics time remains null. Withheld or mismatched camera geometry
remains unavailable, while RGB and arm control remain usable.

`robot_action` keeps preview/direct/execute/inspect modes and the program approval flow. Its schema comes from the
backend contract. Pass a CoRobot `command`, or `stages` containing moves, joint targets and gripper operations. A
sequence uses one arm coordinate kind; dependent manipulation can use `program_run` with observation-based branches
between sequences.

- Positions are metres in `base_link`; EEF orientations are unit xyzw quaternions at the native flange. Joint targets
  are radians.
- Gripper commands are signed native radians on G2: -0.785 open, 0 closed. Measurements remain measured radians; no
  uncalibrated aperture in metres is invented.
- `grasp_position_m` requires an explicit `tool_offset_local_m`, a verified flange-to-contact vector.
- `hold_steps` explicitly repeats a target. A jaw command on a move is applied during the movement; a following
  gripper stage applies it after arrival.
- Position, orientation and joint tolerances, maximum joint increment and IK iteration count have documented public
  controls. Preview reports effective settings and the exact joint sequence. Collision checking is unavailable.

Preview moves nothing. Execution consumes the reviewed route without another IK solve, waits for the next formal
request to confirm each control row and checks measured residuals. An old plan cannot execute after its observation
changes. Replaying a consumed plan returns its stored receipt. Disconnects and missing acknowledgements retain
unknown/partial execution and forbid automatic replay.

An action deadline or cancellation while a row is on the wire makes the action unknown and closes motion admission,
but does not fail the native session: the bridge late-acknowledges that row privately. When the policy stops before
the official terminal request, the gateway stops the actor and answers every remaining native request with one frozen
hold row until `episode_done`, so the episode is scored by the official evaluator. Bounds are SIGTERM, 1800 s
without native traffic and `robocoliseum.terminal_hold_max_rows` (20000 rows). Shutdown, GPU OOM and disconnect or
protocol faults never hold.

Deadline handling: `ack_grace_s` waits that many seconds past the deadline for the request that confirms the row on
the wire, dispatching nothing new; a confirmation inside the grace ends the action as a confirmed `partial` with
exact row counts. `confirm_loop_head_stop` would record a deadline reached between rows as a confirmed stop when the
native loop waits with physics paused; whether the simulator pauses physics is unknown
(`requires_pause_physics_during_inference` is null), so no stop is confirmed that way. `default_timeout_policy=rows`
makes an omitted `timeout_s` equal to the planned native rows times `timeout_s_per_row`, clamped to 60-300 s
(model-visible through the `timeout_s` description); the native Newton and MuJoCo profiles use it.

## Chunk dispatch

With `chunk_dispatch` every `robot_action` or `robot_wait` is sent to the simulator as one chunk of at most 256 rows
and costs one policy dispatch; settling rows still needed after the route cost one more. Tracking is checked after
the whole chunk has run. An idle native request gets a one-row keepalive hold after `keepalive_hold_s`
(`keepalive_hold_gripper=commanded` keeps the last commanded gripper value). Finalization holds go out as
`hold_chunk_rows`-row chunks; with `finalize_episode_done` the finalization chunk also carries `episode_done`, so
Genie ends the episode once it has run. The dispatch paragraph of the developer
instructions (`robot/backends/robocoliseum/dispatch_budget.py`) states these rules, with the keepalive deadline when
`keepalive_notice` is on. `dispatch_accounting` writes a private `dispatch.counters` event per action (never model
input). `hosted_keepalive_control` lets the hosted relay ask the episode for its keepalive hold.

## Switches of the submission configuration

All of these default to off in `RoboColiseumConfig` and are on in the submission configuration or its profiles:

| Switch | Effect |
| :--- | :--- |
| `forward_segments` | The public step texts (`params.segments`) are appended to the task text in order. |
| `s2_manipulation_guidance` (`_version` v3) | One generic manipulation-preferences paragraph (`s2_guidance.py`). |
| `inference_physics_note` | The physics-while-thinking sentence after the dispatch paragraph. |
| `program_run_libraries_note` | The numpy/scipy availability note for `program_run`. |
| `w34_profile=v4a`, `ik_seeds=multi`, `ik_alternatives` (G2 arms) | `motion_extensions.py`: an EEF target that is not admissible from the chain seed is re-solved from the measured, episode-start and joint-limit-centre seeds; `max_alternatives` searches nearby poses (`ik_alternative_*` lists). A call that uses no option produces the same action, preview and replies as with the switch off. |
| `contact_geometry=registered` (OmniPicker) | `contact_geometry.py`: the registered G2 OmniPicker finger geometry in `robot_information`, `depth_query` grasp/place candidates and `geometry_query`. |
| CTEK 90d motion block | `grasp_settle_rows`, `grasp_outcome_receipts` (v2), `motion_risk_report` (`motion_risk_near_reference=descent`), `ik_jaw_symmetry=report` (`_after_preview`), `jaw_axis_report`, `blocked_contact_receipts`, `pinch_point`: measured receipts of `motion_report.py` and the pinch-point EEF reference. |
| `embodiment_profile` | The Season II robots (below). |
| `chassis_control`, `chassis_engage_hold` (wbc) | `robot_base_move` and the mobile-base paragraph; chassis planning limits `chassis_*`. |
| `s2_robot_notes_scope=all` | The base note of the wbc robot in `robot_information`. |
| `storage.scene_blob_links`, `storage.progress_frames=exposed_only`, `storage.reuse_depth_conversion` | Run storage: hard links instead of copies, removal of progress-only frames the actor never saw, reuse of identical depth conversions. No model-visible byte, receipt or native row changes ([configuration](configuration.md)). |
| `model.compaction_tool_namespaces` | The repair below. |

## Season II robots

`robocoliseum.embodiment_profile` (`robot/backends/robocoliseum/embodiments/`) selects the robot. `g2_omnipicker`
(default) is the G2 OmniPicker. The others:

- `g2_crsb_90d`: the CTEK 90d jaw (`zhiyuan_gripper_ctek90d`, finemanip and wbc). The jaw is 0 open and -0.91
  closed on the wire, the reverse of Auriga's G2 convention; the policy keeps its convention and maps linearly at the
  wire (`gripper_wire_open_rad`, `gripper_wire_closed_rad`). IK uses the native robot configuration's URDF
  (`ik_urdf`); the TCP is `gripper_*_center_link` = flange + [0, 0, 0.185] m. The wbc robot (`G2_crsB_90d_wbc.json`)
  adds base control.
- `g1_omnipicker`, `arx`, `agilex`: the G1 OmniPicker and the dual 6-DOF ARX-One and Agilex Aloha arms, with their
  own joint names, effector wires, solvers and robot notes.
- `g2_crsb_wuji`: the Wuji hands (20 values per hand, `hand_synergy_preset=power`) on Isaac and the native libuipc,
  Newton and MuJoCo runtimes (`native_runtime`, `native_episode_rows`). The native runtimes send no depth and never
  send `episode_done`.

Each robot's control limits come from `third_party/robocoliseum/native-control-*.json`, generated from the native
robot USD ([third_party/robocoliseum](../../third_party/robocoliseum/README.md)); the vendor IK-only URDF is used
for arm solving only. `robocoliseum.native_robot_config` names the native robot configuration, and the native
selector verifies it before creating the environment.

## Local runner

`python -m auriga.apps.robocoliseum --case <case.json> [--gpu N]` runs one frozen case: it starts the policy listener
(`python -m auriga.apps.gateway` with a private configuration and an empty grasp memory), then the official native
process, owns both lifecycles and binds the official score to the case. `--check` verifies the case's bindings and
starts nothing. A case (`apps/robocoliseum/protocol.validate_case`) pins the native task identity (preset, sub task,
layout, instruction), the Genie and Auriga source revisions, the deployment files (control binding, solver
configuration, URDFs; sha256) and the frozen policy configuration. `case.budgets` equals the frozen `auriga`
condition, except that `budgets.model` may name the served model (default `gpt-6-astra`); the runner sets
`model.name` from it. With `policy.model_route=environment` the endpoint and key come from the named environment
variables; only the endpoint is written, the key is read at request time. The native process runs with
`pause_physics_during_inference=true`. The model-visible physics note (`inference_physics_note`) describes the
simulator's default (physics not paused during inference) and says the hosted setting is unknown; it does not
describe this runner.

## Local Season II cases

`python -m auriga.apps.robocoliseum.season2` builds the local cases of the Season II task list
([`benchmarks/robocoliseum/season2-tasks.json`](../../benchmarks/robocoliseum/season2-tasks.json): the 50 tasks,
their Genie presets, sub tasks, families and runtimes; instances 0, 1 and 2). For each task it chooses the robot the
hosted agent routes it to (the preset prefixes and runtimes of `apps/robocoliseum_hosted/embodiments.py`), renders
the submission base section with that robot's profile, `submission_compliance` and the local-estimation waiver
`submission_allow_unsandboxed_actor` (`--no-waiver` on a host where the actor sandbox starts), and writes:

- `DIR/configs/<case>.json`: the policy configuration (the submission file's sections, the robot's section with
  absolute deployment paths, `model.name`);
- `DIR/cases/<case>.json`: the case, validated against the Genie checkout (Isaac tasks);
- `DIR/manifest.json`: the plan.

```bash
python -m auriga.apps.robocoliseum.season2 --plan-only                      # JSON lines, nothing written
python -m auriga.apps.robocoliseum.season2 --out "$CASES" --genie-root "$GENIE" \
  --genie-python <Genie application wrapper> --assets-root <Genie assets> \
  --model gpt-6.2-astra --endpoint-env MODEL_BASE_URL --api-key-env MODEL_API_KEY [--task g2op-hang ...]
for case in "$CASES"/cases/*.json; do python -m auriga.apps.robocoliseum --case "$case" --gpu 0; done
```

The local runner drives the Isaac application only. The 15 jobs of the native Wuji runtimes (libuipc `fold_cloth`,
`cloth_hanger`, `drawstring_bag`; Newton `wok_flip`; MuJoCo `rubik_cube_solve`) get a configuration but no case;
run them with the native runtime's own launcher against that configuration, one Newton episode at a time
(concurrent Newton engines on one host read each other's task progress). VLM-scored tasks take the scorer's key,
URL and model from `--vlm-*`.
`tests/test_robocoliseum_season2_cases.py` checks the plan against a 150-job reference list: instances 0, 1 and 2 of
the 50 Season II tasks, as an external launcher wrote them from an earlier development revision. The suite checks ten
of these jobs (one per robot) and the integration gate run checks all 150: task, instance, robot and model match, and
so does the `robocoliseum` section, apart from the rows timeout (`default_timeout_policy: "rows"`) that the Newton and
MuJoCo profiles gained after that list was written (6 jobs). The list's `features` and `model` sections came from the
launcher's case template and are not compared.

## Acceptance and evidence

`auriga.apps.robocoliseum_acceptance` runs scripted joint/EEF, jaw, body, camera and lifecycle probes through the
Harness with zero control-model calls. Private native diagnostics (`apps/robocoliseum/native_diagnostics.py`) read
independent renderer matrices, the active OpenCV lens, mechanical limits and the physics clock; they never enter the
policy observation, and missing independent evidence remains unverified rather than passing a self-consistency
check. SAM surface lifting inverts the stored OpenCV distortion model for original RGB pixels before applying
optical-axis depth.

The native SDK terminates Python inside its framework-release method: cleanup receipts record that checkpoint with
the owned container's exit and removal facts. When the native wrapper exits before recording its container
identity, the runner inspects the deterministic container name, removes a never-started container and writes
`private/native-container/reconcile.json`; only that case fails. Scripted acceptance failures control attempt status
and cannot be hidden by an official task score of zero.

CPU regressions cover the registry/Harness/bridge/storage path, malformed and missing geometry, coordinate frames, IK
rejection, partial execution, disconnections, plan replay and official score binding. Movement, projection accuracy,
pause semantics and cleanup need native evidence.

## Compaction tool namespaces

Codex local auto-compaction sends `/responses` with no tools while its input keeps the `tool_search_output` that
discovered the `auriga` namespace and later calls of deferred tools. Some providers reject that with HTTP 400
`Missing namespace for function_call ...`. Request shape cannot tell compaction from normal requests, so
`model.compaction_tool_namespaces=true` repairs on the explicit rejection only: the model relay forwards every
request unchanged, and when the upstream answers that error and the request holds a deferred-tool call or an
`auriga` discovery output, the request is rebuilt (the `auriga` namespace appended to `tools`, `tool_choice`
forced to `"none"`, `namespace="auriga"` added to deferred-tool calls without one) and resent once as a further HTTP
attempt of the same call. The repost is recorded as one `model_request_tool_namespaces_repaired` event. Accepted
requests, other errors, `/responses/compact` and every request with the switch off are never modified.
