# RoboCasa365 and RoboColiseum integration

## What this change is

This change adds two benchmark backends to `lose4578/Auriga` `main` (`dc22d90`):

- **RoboCasa365**: the code of the reported RoboCasa365 Target50 development result (220 of 340 cells,
  [RoboCasa365 Reproduction](../robocasa.md#result)), from revision `48f64ee`: the run's code plus one later
  step-economy fix to the base calibration ([stack of the reported run](../robocasa.md#stack-of-the-reported-run)).
  It also carries `48f64ee`'s v1-parity condition as the technical-report condition
  ([`configs/robocasa-report.json`](../../../configs/robocasa-report.json)): the model-visible behaviour of the frozen
  v1 package that measured the technical report's RoboCasa365 result (71.8% on 2,500 episodes), so
  that the published number has a condition in this repository. The v1 package itself is not
  published.
- **RoboColiseum 2.0 Season II**: the code of the robocoliseum.ai Season II hosted evaluation `984582cd`, from its
  evaluated revision `59e0cb8` ([submission record](../../submission/robocoliseum-season2-984582cd.md)), with the
  host deploy scripts of that evaluation's launch.

Both were developed in private repositories. The source revisions and their histories stay private: they hold
internal research records and operator details. The code archive of `59e0cb8` was provided to the RoboColiseum
leaderboard reviewers. Revision hashes in this repository (`48f64ee`, `59e0cb8`, and `a74e905`, the private
integration commit that merged the RoboCasa code into `main` with a tree equal to `48f64ee`) name those private
trees; they do not resolve here.

Each backend is published in its reproduction form: the code paths the reported run used, without the research
options, conditions and records that run left off. The integration was done on a private branch as real merges,
then reduced to that form, and is published as one squashed commit on `dc22d90`. Codex stays the default agent
backend and RoboDojo the default environment. The package version stays `0.2.0`, and no CHANGELOG entry is added:
release notes are written per release.

Reference behaviour:

| Runs | Must present the model what this presented | Checked by |
| --- | --- | --- |
| RoboDojo (`backend.environment=robodojo`, the default) | `main` `dc22d90` | the RoboDojo gate below |
| RoboCasa365, development and official conditions | `48f64ee` | the RoboCasa goldens and render scripts |
| RoboCasa365, technical-report condition | `48f64ee`'s v1-parity condition (itself checked against the v1 package) | the report goldens and the same render scripts |
| RoboColiseum, Season II submission configuration and its robot profiles | `59e0cb8` | `scripts/s2_identity_render.py` and the in-suite goldens |

## How the two code bases were unified

Both source code bases had generalized the same RoboDojo hardcodes in different ways. Each overlap is resolved
onto one mechanism, never by keeping two:

| Area | Resolution |
| --- | --- |
| Backend facts | RoboCasa's class-returning registry in [`robot/backends/factory.py`](../../../auriga/robot/backends/factory.py). `robocoliseum` registers its `RobotBackend`, which declares its facts as class attributes; the Workbench, Harness, Codex session, queue, audit and scoring read them instead of branching on the environment name. An undeclared fact keeps the RoboDojo behaviour. The full list with RoboColiseum's values is in [RoboColiseum Integration](../robocoliseum.md#backend-facts). |
| Model budget | One `model.max_completed_responses: int \| None`, default 180. `null` means no cap and needs the Codex backend (`uncapped_model_budget_requires_codex_backend`). RoboDojo benchmarks still require 180, RoboCasa requires a positive budget, and `ModelRequestProxy` keeps "unset" and "explicitly uncapped" apart. |
| Configuration | The `robocasa` and `storage` sections and `model.route_failover` (the one field RoboColiseum adds to a shared section) are omitted from `to_dict()` at their defaults in every environment; the `robocoliseum` section is omitted at its default outside RoboColiseum and always exported by RoboColiseum runs. The two RoboColiseum `policy-config.json` writers keep `storage` and `model.route_failover` at their defaults (`POLICY_CONFIG_KEPT_DEFAULTS`), with the bytes the evaluated revision wrote. `Config.default_document()` restores omitted entries. A non-default `robocasa.*` or `robocoliseum.*` setting outside its own environment is refused (`robocasa_settings_require_robocasa_backend`, `robocoliseum_settings_require_robocoliseum_backend`). Codex-only environments and model settings are table-driven (`CODEX_ONLY_ENVIRONMENTS`, `CODEX_ONLY_MODEL_SETTINGS`). `features.wall_oss` requires `backend.environment=robodojo`. |
| Codex session and relay | One `compaction_tool_namespaces` repair. RoboColiseum's transport evidence and its rule against a silent re-POST on a stale keep-alive run only under the relay options its backend declares, so the RoboDojo and RoboCasa wire goldens are unchanged. The live Codex `_prepare` and the offline G2 replay build the relay arguments and the actor snapshot through the same `CodexSession` helpers (`_model_proxy_arguments`, `_publish_actor_source`). |
| Contracts and observations | `contracts.validate_action` uses per-action-type early-return gates (RoboCasa's `BackendPrimitiveAction` and the RoboColiseum actions are disjoint). `observation_policy.actor_robot_state` has one union allowlist (`mobile_base`, `torso`, `opening_m`; `waist`, `head`, `chassis`, `capture_id`, `q_rad`, `pinch_point`). |
| Harness and programs | Optional backend ports are read with RoboDojo defaults; `ProgramServices.default_timeout` comes from the registered tool schema. |
| Tools | A built-in is replaced only through `ToolSpec.replaces_builtin`; `create_registry` refuses a backend-built tool without the flag (`backend_tool_must_replace_builtin`), and a backend implementation of a built-in name (RoboColiseum's `robot_action`) keeps the built-in's position. Backend tools with new names (RoboColiseum's `object_table` from `perception/depth/segmented_surface.py`, and `robot_base_move` under `robocoliseum.chassis_control`) are appended after the built-ins and replace none; no built-in is named `object_table`. `tool_specs` plugins come after them. Definition text that depends on the condition comes from keyword-only `public_definitions` variants chosen in `create_registry`. The catalogue order is unchanged for every environment. |
| Gateway | `actor_instructions(execution=...)` carries backend execution contracts. `serve()` has one native-terminal completion step, chosen by what the robot declares. The continuation policy is chosen per environment (the G2 text without the home reminder for RoboColiseum). |
| Evaluation and library | One `max_cases_per_gpu` implementation, a `runner_case()` predicate for RoboColiseum runner cases in the queue, and one `terminal_authority()` resolver. |

Shared code that one source had changed for its own backend is gated on that backend, so the other environments
keep their reference behaviour:

- `geometry_query` help and the `depth_query` frame schema, help and limits are selected by the backend fact
  `per_robot_frames`. The RGB-D observation text (`depth_runtime.INSTRUCTIONS`) is the RoboDojo text for every
  environment; RoboColiseum runs replace it with their own observation contract in the Workbench, as at `59e0cb8`.
  `robot/model/geometry.py` keeps its `59e0cb8` bytes, so RoboColiseum's geometry digests match that tree, and
  `runtime/tools/handlers.geometry_query` produces the `env_origin` help of RoboDojo and RoboCasa runs from the
  owner's reply.
- The actor's `/harness` source files: `actor_source.SOURCE_FILES` is the RoboDojo/RoboCasa list, and RoboColiseum
  adds its four G2 files through `actor_harness_source_files`.
- The model-request ledger is recorded before the first request only for RoboColiseum
  (`model_budget_frozen_before_requests`) and for uncapped runs.
- Gripper-relative geometry is attached only for RoboColiseum.
- The episode summary's `runtime_protocol` comes from `factory.run_provenance`, as the manifest's does. For
  RoboColiseum that is `robocoliseum-native-v1`, where `59e0cb8` wrote `robodojo-native-v1`. The terminal authority
  is derived from it, so new RoboColiseum summaries record `robocoliseum_environment`, while `59e0cb8` archives
  (`robodojo-native-v1`) and intermediate ones (`robocoliseum-corobot-request-v1`) still read
  `robodojo_environment`. The authority is a label (`termination_authority`, `failure_reason.authority`);
  `classify_episode_result`'s outcome, score and success do not read it. The hosted evaluation `984582cd` was scored
  by the platform and wrote no episode summaries.

Files that merged without a textual conflict but were wrong are fixed: `pyproject.toml` had two
`[project.optional-dependencies]` tables (now one, with `claude`, `robocoliseum` and `hosted`), `auriga/core/config.py` imported
`re` twice, and a terminal-policy test fixture lacked `Workbench.flush_frame_retention`, which RoboColiseum's run
storage calls at stop. `AGENTS.md`, the README header and the README badges are `main`'s.

## What was removed

The published tree keeps the RoboCasa and RoboColiseum code that the reported runs used and removes, from both
sources:

- research options, conditions, profiles and text versions that the reported runs left off, with the modules,
  branches, tests, scripts, configurations and documentation that existed only for them (the RoboColiseum keepalive
  notice `v1` and manipulation guidance `v1`/`v2` included: those two options now accept only the evaluated `v2`
  and `v3`);
- earlier protocol packages and the research conditions no reported result used (the compliant, rules and horizon
  conditions of `48f64ee`), development partitions other than the evaluated panels, and the switches only they used
  (`robocasa.continuation`, `public_task_rules_catalog`, `motion_early_stop`). The v1-parity condition is kept as the
  technical-report condition, because the technical report's result was measured under it; its six
  `robocasa.legacy_*` switches keep their `48f64ee` names, default off and are refused by every compliance profile;
- internal experiment records, run-by-run figures, incident notes and iteration ledgers;
- operator details: host names, personal paths, relay providers and domains, loopback ports and platform job ids.
  The RoboColiseum deploy scripts take operator paths and route base URLs from the environment, map any route label
  `<label>` (lower-case letters, digits, `_`) to `<LABEL>_BASE_URL` and `<LABEL>_API_KEY` (`primary`:
  `OPENAI_API_KEY`, so `relay1`, `relay2` and `primary` keep their variables), and take the job state and agent
  directories from `AURIGA_JOBS_DIR` and `AURIGA_HOSTED_DIR` (defaults `~/jobs`, `~/hosted`). The RoboCasa condition
  files leave `robocasa.sam_endpoint` at its default; the evaluated `48f64ee` files set the SAM port of the
  evaluation host, a service address that is not part of the condition and reaches no model.

A few default-off options remain because the evaluated code paths carry them; the
[submission record](../../submission/robocoliseum-season2-984582cd.md#evaluated-code) lists the RoboColiseum ones.
Results are reported in one place per benchmark: the RoboCasa guide's [Result](../robocasa.md#result) and the
RoboColiseum [submission record](../../submission/robocoliseum-season2-984582cd.md#results). The protocol data the
reported runs used (`cases.csv`, the evaluated partition, the official and sequential-development `group.json`, the
Season II task list) is unchanged; the development `group.json` was reworded with identical cases
([Verifying a reproduction](../robocasa.md#verifying-a-reproduction)).

## Identity gates and their scope

| Gate | What it compares | Scope |
| --- | --- | --- |
| RoboDojo: `Workbench.actor_tools` and `Config.to_dict()` | The registry actor catalogue and the configuration snapshot of `Config()`, `configs/auriga.json`, `configs/auriga.example.json`, `configs/rgbd-numeric-v1.json` and `configs/rgbd-skills-v3.json`, against `main` `dc22d90` | The catalogue must be byte-identical. The snapshots may differ only by nine keys RoboCasa added at values that reproduce `main`: `features.sandbox_bwrap=null`, `features.sandbox_package_egress=true`, `model.compaction_tool_namespaces=false`, `model.http_503_provider_unavailable=false`, `model.max_completed_responses=180`, `model.request_model_aliases=[]`, `run.inherited_artifact=null`, `run.inherited_artifact_sha256=null`, `run.trial_index=null`. |
| RoboCasa goldens: [`robocasa_identity_render.py`](../../../scripts/robocasa_identity_render.py), [`robocasa_continuation_render.py`](../../../scripts/robocasa_continuation_render.py), `tests/fixtures/robocasa_dev_startup.json`, `robocasa_dev_continuation.json`, `robocasa_dev_stage_receipts.json`, `robocasa_stage_receipts.json` | Against what `48f64ee` renders: the development condition's startup payload (prompt, thread settings, developer instructions, dynamic tools, registry catalogue, `thread/start`, first turn, a full `robot_capabilities` read of the fixture cell; the official condition renders the same bytes), all 50 catalogue tasks, the continuation turns, and the stage receipts with the execution switches on and off | Model-visible text and the receipts of fixture scenarios. `derive_cases.py` re-derives `cases.csv` and the evaluated partition byte for byte ([Verifying a reproduction](../robocasa.md#verifying-a-reproduction)). |
| Technical-report goldens: `tests/fixtures/robocasa_report_startup.json`, `robocasa_report_continuation.json`, `robocasa_report_worker.json`, `robocasa_report_effective_config.json` | Against `48f64ee`'s v1-parity condition: the startup payload of the fixture cell (all eight fields), the continuation turns, the worker outputs of its v1 worker golden (without one unreachable scenario), and the effective configuration apart from the audited `robocasa.sam_endpoint` and model aliases | Model-visible text and worker replies on CPU fixtures; the link to the unpublished v1 package rests on `48f64ee`'s own checks ([parity evidence](../robocasa.md#parity-evidence-of-the-technical-report-condition)). |
| [`s2_identity_render.py`](../../../scripts/s2_identity_render.py) | The session start of every served Season II robot and task name under the hosted and the local configuration (task prompt, developer instructions, tool definitions, self-briefing text, the `robot_capabilities` and `robot_information` replies, the native runtimes' robot note, the rendered `features`/`model`/`robocoliseum` sections and the hold-only policy), against `59e0cb8` | The session start only; tool replies after it are not rendered ([submission record](../../submission/robocoliseum-season2-984582cd.md#evaluated-code)). |
| [`test_geometry_depth_contract.py`](../../../tests/test_geometry_depth_contract.py) | For `Config()`, `configs/auriga.json`, `rgbd-numeric-v1` and `robocasa-official` against `a74e905`, and for `robocoliseum-submission-s2` against `59e0cb8`: the `geometry_query` and `depth_query` catalogue entries, the default public definitions, the geometry help and the depth help and `skill_help`, byte for byte including key order (goldens rendered read-only from those revisions with [`geometry_depth_contract_render.py`](../../../tests/geometry_depth_contract_render.py)) | Also checks that the backend fact, not the environment name, selects the variant. |
| [`test_actor_source.py`](../../../tests/test_actor_source.py) with [`actor_source_trees.json`](../../../tests/fixtures/actor_source_trees.json) | The file list of the actor's Harness source snapshot per environment: RoboDojo and RoboCasa publish the `a74e905` list, RoboColiseum the `59e0cb8` list | File lists; a snapshot of one environment is refused for another. The RoboColiseum file contents differ where shared files changed after its fork ([submission record](../../submission/robocoliseum-season2-984582cd.md#evaluated-code)). |
| [`test_config.py`](../../../tests/test_config.py) `RoboColiseumSharedFieldSnapshotTests` with [`config_snapshot_keys_a74e905.json`](../../../tests/fixtures/config_snapshot_keys_a74e905.json) | The key structure of RoboDojo and RoboCasa configuration snapshots against `a74e905`; every snapshot omits `storage` and `model.route_failover` at their defaults, and a RoboColiseum `policy-config.json` keeps them in place, equal to the document `59e0cb8` wrote (`test_a_policy_config_keeps_them_in_place_with_the_previous_bytes`) | Key paths, not values. |
| [`test_episode_summary_provenance.py`](../../../tests/test_episode_summary_provenance.py), [`test_backend_selection.py`](../../../tests/test_backend_selection.py), [`test_codex_requests.py`](../../../tests/test_codex_requests.py) | The summary's `runtime_protocol` per environment and the terminal authority derived from it (including `59e0cb8`-era archives); every backend-class fact per environment; the model-request ledger of a zero-call run (at the first relay event for RoboDojo and RoboCasa, before the first request for RoboColiseum) | Unit level. |
| Wire goldens (`test_wire_golden`) | The Codex relay bytes of RoboDojo and RoboCasa runs | Unchanged by RoboColiseum's relay options. |
| Season II case builder ([`test_robocoliseum_season2_cases.py`](../../../tests/test_robocoliseum_season2_cases.py)) | The cases `python -m auriga.apps.robocoliseum.season2` plans against a 150-job reference list (instances 0, 1 and 2 of the 50 Season II tasks): ten jobs in the suite (one per robot), all 150 in the integrator's gate run | Task, instance, robot, model and `robocoliseum` section. |

None of these runs a simulator or a model. Task performance needs native episodes.

These byte-identity gates against `dc22d90`, `48f64ee` and `59e0cb8` are a one-time migration check: they show that
the merged tree presents the model what the evaluated revisions presented, and every fix made during review keeps
them green. The same lifecycle applies to the technical-report condition's goldens. The merge commit will be tagged
as the reproduction point of both results. Later changes may re-baseline the goldens, explicitly and in the change
that alters the bytes, stating the effect on reproduction.

## Known global changes

Relative to `dc22d90`, these changes reach RoboDojo runs or every host, not only the new environments:

- **Interpreter paths keep their symlinks.** `backend.python` and `policy.python` are made absolute but no longer
  resolved, because a virtualenv's `bin/python` is a symlink to the base interpreter. Other path settings still
  resolve. On a conda host the configuration snapshot and the manifest therefore record `bin/python` where `dc22d90`
  recorded the resolved `bin/python3.X`; the same binary and prefix run.
- **Bounded programs.** `unshare` and `setns` join the bounded-program deny list, so a seccomp profile that admits
  user namespaces for the agent sandbox does not let a program enter one. On Landlock ABI 1–3 the launcher leaves
  socket denial to seccomp instead of failing every program, and records the ABI and the effective network
  isolation.
- **Queue sandbox preflight.** Before it admits a case with the sandbox on, the evaluation queue checks the
  bubblewrap version, the system `python3`, the user-namespace probe, Landlock ABI >= 1, a real actor sandbox and a
  bounded program, and refuses the manifest with a message naming the host fix
  ([host requirements](../configuration.md#host-requirements-and-the-queue-preflight)). Strict admission
  (bubblewrap >= 0.8, the unprivileged probe, the rootful `sudo` fallback refused because it cannot disable nested
  user namespaces) applies only to compliance conditions (`robocasa.compliance`, `robocoliseum.submission_compliance`),
  so the RoboCasa reproduction conditions are admitted exactly as at `48f64ee`. Other sandboxed queues (RoboDojo's
  opt-in `features.sandbox_enabled=true`) accept `AgentSandbox`'s rootful fallback, as `dc22d90` ran them, and record
  it in the report (`rootful_fallback`). The paths the probes must find unreadable include the path-valued settings of
  the environment's own section: RoboCasa's `assets_path` and RoboColiseum's `ik_sdk`, `ik_solver_config`,
  `control_binding` and `ik_urdf`.
- **Completion-hook transport preflight.** Before the native notification CLI runs, the completion process waits up
  to 120 s (the default) for its `unix://`, `ws://` or `wss://` endpoint to answer a WebSocket upgrade
  ([Experiment Completion Hook](../experiment-completion-hook.md)). The queue option
  `--wake-transport-ready-timeout-s` takes seconds in `(0, 120]` or `off`; `off` invokes the CLI once without the
  wait, as `dc22d90` did. The value is recorded in `completion-hook/command.json` and the receipt. A malformed
  endpoint (scheme, user info, fragment, port, control characters) fails at once, at queue start or before anything
  is claimed, instead of being retried for 120 s. A bare `unix://` is probed at
  `~/.codex/app-server-control/app-server-control.sock`, the socket the pinned CLI uses (one constant).
- **Geometry implementation digest.** `robot/model/geometry.py` is RoboColiseum's file (registered-frame checks,
  `flange_relative` for robots without registered contact geometry). Every geometry result's
  `implementation_digest` is therefore that file's sha256, also for RoboDojo and RoboCasa runs. Their geometry help
  is byte-identical to the reference (gate above).
- **Dependencies.** The core dependency list equals `dc22d90`'s. `msgpack==1.2.4` (the CoRobot wire; RoboDojo and
  RoboCasa never import it) is in the `robocoliseum` and `hosted` extras, and `hosted` also pins
  `websockets>=15,<16`. `requirements.lock.txt` still pins `msgpack==1.2.4`, since CI, `environment.yml` and the
  hosted image install from it. Without `msgpack` the hosted test modules skip.
- **Not global:** the model-relay transport evidence (one POST per counted attempt, private transport diagnostics,
  the pinned status classifier's retry verdict) runs only under the relay options the RoboColiseum backend
  declares; it is listed here because it lives in the shared relay.

## Review fixes

The maintainers' review of this change led to these fixes besides those above. None changes what the two
reproductions show the model or do at run time, and the RoboDojo actor catalogue stays byte-identical to `dc22d90`
([gates](#identity-gates-and-their-scope)):

- **Technical-report condition.** The README reports the technical report's RoboCasa365 result next to the
  development result, so its condition is restored from `48f64ee` as `configs/robocasa-report.json` with the six
  `robocasa.legacy_*` switches, each default off, documented as a contract and refused by every compliance profile.
  The condition file states every setting that decides it. Its tool texts are frozen data
  (`robocasa_report_tools.json`, RPent's `robocasa_tools.json`) behind the current handlers, not text patched at run
  time, and combinations that would need text no reported condition has (the v1 worker contract, task queries,
  RPent's record, `navview` or the v1 continuation turn under the current texts, the current execution switches or
  public task rules under the frozen ones) are refused instead of kept as dead branches. The development and official conditions set the six switches to `false` explicitly; their
  effective configurations, worker command lines and model-visible bytes are unchanged, and the queue omits the
  switches at their defaults for a frozen checkout without them.
- **RoboCasa.** The backend declares `lift_masks` as a world-map query, so `object_table` runs also list it in the
  manifest's `actor_information_disclosure.world_map_queries` (archive only; the information-policy label is
  unchanged). [`robocasa_official_report.py`](../../../scripts/robocasa_official_report.py) adds actor-only success
  fields next to the official-loop fields; the leaderboard fields are unchanged.
- **Evaluation and library.** The queue's refusal of a target checkout whose schema declares a setting this tree
  lacks reads the configured environment's own section (RoboCasa or RoboColiseum). The experiment library takes
  `model_request_limit` from the runs' own manifests. The Web library labels RoboCasa runs `RoboCasa 仿真环境`.
- **RoboColiseum.** `object_table` ([`segmented_surface.py`](../../../auriga/perception/depth/segmented_surface.py))
  still answers `unavailable` for every failure up to its SAM-endpoint check, as evaluated; after it only a
  malformed SAM reply (`segmentation_reply_malformed`) or a documented lift refusal is `unavailable`, and internal
  errors raise. The evaluated configuration has no SAM endpoint, so its replies are unchanged. The `grasp_outcome`
  label `still_moving` follows `grasp_settle_rows` (60 rows when it is `0`; both evaluated profiles set 60). The five
  contact-geometry rewrite entries that match no current text, the unused `frames` list of the `geometry_query`
  batch branch and the unused ARX/Agilex sub-task helpers are deleted.
- **Hosted export.** It leaves out the 42 RoboDojo task recipes of the vendored RoboProbe client and lists them under
  `removed` in `SUBMISSION_TREE.json`; the host guard refuses any recipe it can reach
  ([submission compliance](../../design/robocoliseum-submission-compliance.md#without-the-sandbox)). The `59e0cb8`
  image of `984582cd` contained them; the records of that evaluation show no actor reading them
  ([submission record](../../submission/robocoliseum-season2-984582cd.md#evaluated-code)).

## Validation

Run on a Linux test host (CPU only) on the revision with the technical-report condition: the change with its
[review fixes](#review-fixes), the [technical-report condition](../robocasa.md#technical-report-condition) included,
on `dc22d90`, checked out as a fresh git worktree, so tests that read git metadata ran as well. Interpreter: a Python
3.12.14 environment with `requirements.lock.txt` (which now includes `msgpack==1.2.4`),
`requirements-claude.lock.txt` (`claude-agent-sdk==0.2.180`), `websockets==15.0.1` (the `hosted` extra) and Node
22.23.5. Model credentials and Auriga configuration variables were unset, and no test reached a real model.

| Check | Command | Result |
| --- | --- | --- |
| CPU suite | `PYTHONPATH=tests python -m unittest discover -s tests` | 4661 tests, 4 failures, 165 skipped |
| CPU suite, baseline | the same command on `main` `dc22d90` | 3139 tests, 4 failures, 163 skipped |
| RoboDojo gate | `Workbench.actor_tools` and `Config.to_dict()` on `main` and on this tree, for `Config()`, `configs/auriga.json`, `configs/auriga.example.json`, `configs/rgbd-numeric-v1.json` and `configs/rgbd-skills-v3.json` | Actor tool catalogue byte-identical in all five. Config snapshots identical apart from the nine keys listed under [Identity gates](#identity-gates-and-their-scope); the queue projection lists them as omittable. |
| RoboCasa gate | `scripts/robocasa_identity_render.py`, `scripts/robocasa_continuation_render.py` and the stage-receipt goldens on `48f64ee` and on this tree; `derive_cases.py` from the in-tree grid | The development and official startup payloads (fixture cell included), all 50 catalogue tasks, the continuation turns and the stage receipts with the execution switches on and off: 0 differences. `cases.csv` and `partition-t340.json` re-derive byte for byte. The three conditions' effective configurations and worker command lines equal `48f64ee`'s apart from the three removed settings and `robocasa.sam_endpoint`, which the condition files leave at its default ([What was removed](#what-was-removed)). The six restored `robocasa.legacy_*` switches are `false` in these three files and in their effective configurations, at `48f64ee`'s positions. The technical-report condition against `48f64ee`'s v1-parity condition: the startup payload of the fixture cell (all eight fields and the cell) and of all 50 catalogue tasks, the continuation turns, the worker outputs, the tool replies and stage actions of scripted `robot_action` previews and executes (`task_progress` in the execute display), the task queries and the world-point reads: 0 differences. Its frozen tool definitions equal `48f64ee`'s v1 texts and RPent's contracts byte for byte; its effective configuration differs only in the audited `robocasa.sam_endpoint` and model aliases, and its worker command line is identical. The four report goldens and the `a74e905` key fixture regenerate byte for byte. The queue projects the development, official and sequential-development configurations onto a checkout without the six switches with them omitted at their defaults, and refuses the technical-report configuration there. |
| RoboColiseum gate | `scripts/s2_identity_render.py --out` on `59e0cb8` and on this tree, then `--compare-all` | 131 renders (19 configurations, hold-only policy), 0 differing (config, field) pairs, 0 errors. Every compliant text the tree keeps (the dispatch paragraph without a keepalive hold and with keepalive `v2` at 45 s and 85 s, the physics note, `robot_wait` and guidance `v3`) has its `59e0cb8` sha256; the entries without a match are exactly the removed keepalive `v1` and guidance `v1`/`v2`, which the submission configuration does not select. The Season II case builder plans all 150 jobs of the 150-job reference list (instances 0, 1 and 2 of the 50 Season II tasks) with the same task, instance, robot, model and name. |
| In-suite identity gates | `tests.test_geometry_depth_contract`, `tests.test_actor_source`, `tests.test_agent_source_snapshot`, `tests.test_config` (snapshot key fixtures), `tests.test_episode_summary_provenance`, `tests.test_backend_selection`, `tests.test_wire_golden`, `tests.test_robocoliseum_season2_cases` | pass (part of the CPU suite) |
| Genie-gated RoboColiseum modules | `AURIGA_GENIE36_ROOT=<Genie Sim v3.7 checkout>` with `test_robocoliseum_hosted_mode`, `test_model_route_failover`, `test_robocoliseum_emb_arxagx`, `emb_g1`, `emb_wuji`, `hosted_route_health`, `submission_host_guard`, `wbc`, `embodiment_base`, `finemanip`, `motion_report` | 300 tests, OK, 5 skipped |
| Hosted end to end with the official tunnel scripts | `AURIGA_RC_OFFICIAL_SCRIPTS=<challenge-route-inference/scripts>` with `tests.test_robocoliseum_hosted_e2e` | 6 tests, OK; the module also passed 5 further runs with cold imports (`PYTHONDONTWRITEBYTECODE=1`, no `__pycache__`) |
| Web | `npm ci --prefix web && npm run check --prefix web && npm run build --prefix web` | pass; built 5 assets and 2 pages |
| Wheel | `python scripts/build_package.py --output dist && python scripts/check_package.py dist/auriga_harness-0.2.0-py3-none-any.whl` | pass; the wheel ships `robocasa_tools.json` and `robocasa_report_tools.json` |
| Whitespace | `git diff --check dc22d90 HEAD` | clean |
| Markdown links | relative links and anchors of the 121 tracked Markdown files | 0 broken |

The CPU failures are not caused by this change:

- `test_agent_claude_code_conformance` `test_budget_denial_single_attempt` and `test_usage_accumulates`, and
  `test_agent_claude_session_smoke` `test_tool_turn_interrupt_and_close` (the pinned Claude Code binary on this host)
  fail the same way on `main`.
- `test_read_models` `test_streamed_digest_cache_detects_same_size_mutation_and_scope` is timing-dependent: it
  rewrites a stored file with content of the same size, and the store's digest cache, keyed by the file's size and
  timestamps, misses the change when both writes fall within one file-system timestamp tick. It failed in the suite
  run, and alone it fails the same way on `main` (5 of 8 runs) as on this tree (6 of 8); the test and the digest
  cache are unchanged from `main`.
- The fourth `main` failure, `test_isolation` `test_children_cannot_read_hidden_files`, passed on this tree.

`test_agent_opencode_session_unit` `test_steer_written_while_a_reconcile_holds_the_final_snapshot_keeps_the_turn` is
also timing-dependent (a 5 s wait for the fake server's snapshot): it passed in this suite run and in 2 of 3 runs of
its test class alone, and fails the same way on `main` (9 of 12 runs alone passed; the test file is unchanged).

Not run: native simulator episodes (RoboDojo, RoboCasa or Genie Sim), the official RoboCasa protocol, any
leaderboard submission and the tool replay of recorded technical-report episodes, which needs the recordings and the
simulator stack. In the suite run the Genie-gated modules skipped themselves; they ran separately (rows above). Tests
that need the pinned OpenCode binary, the Genie IK SDK, a USD interpreter or the RoboCasa Python 3.10 interpreter
were skipped and are counted among the skips ([Validation Guide](../validation.md)). The published commit differs
from the validated one only in documentation and code comments: this report, the READMEs, `docs/README.md`,
`robocasa.md`, `configuration.md` and `actor-progress.md`, two `RoboCasaConfig` field comments in
`auriga/core/config.py`, the `_continuation_policy` docstring in `auriga/apps/gateway/workbench.py` and the
`step_costs.py` module docstring. After them `tests.test_config`, `tests.test_robocasa_workbench`,
`tests.test_robocasa_continuation`, `tests.test_robocasa_identity_render`, `tests.test_robocasa_step_estimates`,
`tests.test_tool_registry_prose_bounds` and `tests.test_actor_source` (131 tests, OK, 1 skipped) were run again.
A last change after the run reports the technical-report condition with its reported result only and refuses
`robocasa.legacy_world_maps`, `legacy_navview_camera` and `legacy_continuation` without
`legacy_observation_contract` (`robocasa_legacy_reads_and_continuation_require_legacy_observation_contract`; no
reported condition runs them under the current contracts, and the condition files are unchanged). After it
`tests.test_config`, `tests.test_queue_config`, `tests.test_tool_registry`, `tests.test_wire_golden`,
`tests.test_backend_selection` and the 29 `tests.test_robocasa_*` modules, the startup, continuation, worker and
receipt goldens of both RoboCasa conditions included, were run again (620 tests, OK, 6 skipped).
