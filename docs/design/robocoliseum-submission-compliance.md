# RoboColiseum submission compliance

`robocoliseum.submission_compliance` (default `false`) makes a configuration compliant with the hosted
RoboColiseum rules (Season II board `v2`). This page records the rule, how every model-visible RoboColiseum text is
classified, the non-text channels the mode closes, and what the shipped submission configuration contains.

The mode governs content only. Connecting to a robocoliseum.ai job (tunnel warmup, `session_open`/`session_close`,
`drain`, reconnect, one fresh episode per platform session, robot routing from `robot_type`/`ee_type`) is the
hosted mode (`auriga/apps/robocoliseum_hosted`, [hosted mode](../development/robocoliseum-hosted.md)). It takes the
submission file as its `--config` and refuses any rendered episode configuration without this mode.

## The rule

The official route-inference protocol (Genie Sim `skills/robocoliseum/challenge-route-inference/references/protocol.md`,
"Runtime extensions") says:

> Preserve the complete request from the selected simulator client. Checker requirements, `task_evaluation`, live
> score progress, and step budgets remain local to evaluation and must not be added to these inference requests.

Two further facts from the same skill set bound what a submitted policy may assume:

- The hosted task inventory "can differ from this checkout" (`benchmark-task-suite.md`): text keyed on a local task
  name, or read from a local task folder, may describe a task the hosted job does not run.
- The policy receives only what the official client sends: the instruction `prompt`, optional public `segments`,
  images, robot state and the runtime extensions of the selected runtime. The Auriga bridge keeps only those fields
  (`auriga/robot/backends/robocoliseum/protocol.py`).

Every text the actor or an auxiliary model can read falls in one of three classes:

| Class | Meaning | Allowed |
| :--- | :--- | :--- |
| (a) | Derived only from the task instruction, the public step texts, the observation, the official protocol documents or the robot description (URDF, robot configuration, measured state). | yes |
| (b) | Generic physics, motion or tool-use advice that names no task, object or checker value. | yes |
| (c) | Numbers or rules from a task's problem files or `llm_task` folder, task asset releases, checker code or other evaluator internals (check cadence, step limits, score formula), or any note selected by the local task name. | no |

## Mechanism

Every RoboColiseum text in this tree is of class (a) or (b), whatever the configuration (inventory below); the
tree has no option that adds a class (c) text. With the mode on, `Config` additionally:

- refuses launcher-supplied `run.task_notes` / `run.task_notes_source` (free operator text that no check can
  classify): `ConfigError('submission_compliance_forbids:run.task_notes,...')`. A resumed compliant run refuses
  archived launcher notes too (`submission_compliance.archived_notes_violations`), since resume resends them.
  `features.default_task_notes` (generic versioned notes, not keyed on a task) is allowed;
- requires closed file access and fresh per-episode state (below);
- bounds `keepalive_hold_s` by `HOSTED_ANSWER_BUDGET_S` = 85 s
  (`ConfigError('submission_compliance_keepalive_hold_s_above:85')`). The hosted simulator waits at most 120 s per
  answer including the frame download (`challenge-run-agent` A.6), and the keepalive timer starts only when the
  request has reached Auriga.

### Non-text channels

Two further channels would let task or checker files reach the model. The mode closes both with
`ConfigError('submission_compliance_requires:<names>')` (`Config.__post_init__`, `submission_compliance.REQUIRED_SETTINGS`):

| Channel | Without the requirement | Requirement | With it |
| :--- | :--- | :--- | :--- |
| File access | The Codex app-server runs with `sandbox_mode="danger-full-access"` and the shell tool (`cortex/session/codex.py`); with `features.sandbox_enabled=false` the actor's shell and `program_run` read the whole host, including a local Genie checkout's problem files and checker source and earlier runs. | `features.sandbox_enabled=true`, or one alternative below | The app-server and every shell command run in bubblewrap with a minimal root (`cortex/session/codex_sandbox.py`): the run's own directories, the system runtime and the read-only `/harness` snapshot of `cortex/session/actor_source.published_files("robocoliseum")` (the shared `SOURCE_FILES` plus the backend's `actor_harness_source_files`). `program_run` jobs run under the Landlock allow-list and seccomp filter of `runtime/programs/isolation.py`. |
| Cross-episode state | `features.grasp_memory_dir` defaults to the persistent `~/.local/share/auriga/grasp-memory`, and `operation_memory` scope `shared` reads every earlier episode's lessons there. | `model.native_memories=false`; `Workbench` refuses a fresh run whose `grasp_memory_dir` is a non-empty directory (`submission_compliance_requires_fresh_grasp_memory`) | Every compliant episode starts with empty operation memory and no native Codex memories. A resumed episode keeps its own directory. |

The sandbox needs bubblewrap on `PATH`, unprivileged user namespaces that pass `CodexSandbox`'s probe (otherwise
password-less `sudo`, which the evaluation queue's strict preflight refuses), and Landlock ABI 1 or later for
`program_run` (below ABI 4 the launcher leaves TCP denial to seccomp). A host without them fails a sandboxed run at
session start or at the first `program_run` instead of running unsandboxed.

#### Without the sandbox

Two `robocoliseum` options replace `features.sandbox_enabled=true` (`submission_compliance.FILE_ACCESS_ALTERNATIVES`;
at most one, only under compliance, never together with the sandbox: `submission_file_access_exclusive:<names>`,
`submission_file_access_options_require_submission_compliance`). `Workbench` records which applied in the run
manifest (`submission_file_access`: `{"mode": "sandbox" | "host_guard" | "unsandboxed_waiver", ...}`).

| Option | Meaning | Use |
| :--- | :--- | :--- |
| `submission_host_guard` (+ `submission_host_guard_paths`, `submission_host_guard_runs_root`) | At `Workbench` start (after `credential_environment.seal`) and in the hosted agent before every launch, `auriga/core/submission_host_guard.py` lists everything this user can reach that a policy host does not need; the run is refused (`submission_host_guard_refused:<count>:<paths>`) unless the list is empty. | Hosted submission without the sandbox (`--host-file-guard`): the simulator runs on the platform, so the host needs no task or checker file. The episode tree and the native root come from `scripts/rc2_submission_tree.py`. |
| `submission_allow_unsandboxed_actor` | The actor runs unsandboxed with the host's file access; nothing is checked. Recorded in the run manifest and the hosted session record. | Local score estimation only, where the simulator's own files are on the host. The hosted `agent` refuses it; `check` needs `--allow-unsandboxed-actor`. |

The host guard's groups ("reachable": a file this user may read, a directory it may enter; a directory it may enter
but not list is a finding wherever it is met):

| Group | Refused while reachable |
| :--- | :--- |
| `native_root` | In `backend.root`, anything but `app/robot_cfg`, `utils/IK-SDK` and preset `config/*.yaml` files that hold only `task_name`/`sub_task_name` lines; inside the allowed trees, `GENIE_FILE_NAMES` files and links that leave the tree. |
| `benchmark` | The walk starts at `/` and skips only `SYSTEM_TREES` (`/usr` but `/usr/local`, `/etc`, `/var` but `/var/tmp`, `/proc`, `/sys`, `/dev` but `/dev/shm`, `/run`, `/boot`, `/snap`, `/root`), following editable installs, without a depth limit (at most 2,000,000 directories and 900 s, else `discovery_incomplete`). Every other Genie checkout and `geniesim_benchmark` package gets the native-root allow-list. Also: Genie asset releases, problem and checker files anywhere, RoboDojo task recipes (`*.md` in a `RoboDojo_Agent_L3_Inspect/recipes` directory) anywhere, archives (unverifiable), earlier run records, agent conversation homes and every configured path. |
| `harness` | The Auriga tree the episode runs must be an unmodified export: its `SUBMISSION_TREE.json` lists every file's sha256 and nothing else is reachable in it; the `HARNESS_PRIVATE` directories (`.git`, `docs`, `tests`, `results`, `benchmarks`, ...) are absent, and so are the RoboDojo task recipes of the vendored RoboProbe client (`vendored_task_recipe`, listed even when the tree record lists them). Also any other Auriga tree that is not such an export or that holds those recipes, the persistent default grasp memory, and in `submission_host_guard_runs_root` every entry but this episode's directory and the agent and session records. |
| `credentials` | Credential files and directories (`~/.simubotix-challenge.env`, `*.env`, `.ssh`, `.netrc`, cloud and token files) and every readable `/proc/<pid>/environ` of this user that defines a credential-like name. |

The export (`scripts/rc2_submission_tree.py --out`) carries only `EXPORT_PATHS` (the package, the deployment files of
`third_party/robocoliseum`, the submission configuration, the hosted launcher, and `third_party/roboprobe`, the
vendored RoboDojo reference client whose failure classification and retry delays every episode's model proxy imports)
and strips comments and docstrings from every Python source outside the actor snapshot and `third_party/roboprobe`,
keeping code, string literals and line numbers.

The export leaves out the 42 RoboDojo task recipes of that client
(`third_party/roboprobe/source/policy/RoboDojo_Agent_L3_Inspect/recipes/*.md`; `recipes/__init__.py` stays, since the
client's `policy.py` imports it). Each holds one RoboDojo task's capability dimension, description and scoring ladder
from the RoboDojo wiki; six add a `Notes` section that is not from the wiki. Two of them, `match_and_pick_from_conveyor`
and `stack_bowls`, carry the name of a Season II task. Only the client's planner reads them (`task_recipe()`, with
`L3_INSPECT_USE_RECIPE` on), and no RoboColiseum path runs that planner. `SUBMISSION_TREE.json` lists each left-out
recipe under `removed`. `apps/reference/reference_api.upstream()` accepts exactly those files as missing, and only in a
tree that `verify_tree` finds unmodified; it still checks the sha256 of every vendored file present, and a checkout or
a wheel still needs all of them. The host guard lists every recipe it can reach (`vendored_task_recipe`). An export
of an older revision whose reference client checks every vendored file is refused, because its model proxy would fail
at start.

Evaluation `984582cd` ran from the `auriga-rc-hosted` image of 59e0cb8, whose export carried `third_party/roboprobe`
whole. That image contained the 42 recipe files, readable by the unsandboxed actor under `--host-file-guard`: the
guard accepted them, since the tree record listed them. Rebuilding the 59e0cb8 image with that revision's own scripts
(in a checkout of 59e0cb8, `deploy/robocoliseum-hosted/prepare_context.sh --rev 59e0cb8`) reproduces that, recipes
included; an image built from this revision or a later one has none. The recipes are not part of any rendered prompt,
tool definition or receipt, and the Season II renders of this revision and of 59e0cb8
(`scripts/s2_identity_render.py`) are identical.

After the evaluation the actors' own session records were checked: those of `984582cd` and of the first Season II
submission, an earlier revision whose image carried the same recipe files under the same export rule. Every archived
hosted session was scanned (166 and 191 sessions; 1,184 and 1,203 Codex actor rollouts with 870,861 lines, all of
which parsed), together with the raw app-server streams, the Auriga event stores, the Codex thread-history, state and
log databases, the helper-program sources and logs, and the process logs. No actor command or helper program names
the vendored RoboProbe tree, a `recipes` directory, the L3 Inspect policy, the image's install path or any Markdown
file; no tool output names the first four; and none of the text every recipe file contains (for example
`Official RoboDojo wiki capability dimension`) appears in any record. No actor searched or listed recursively outside
its own session directory. Outside it, the actors' shell commands listed `/opt` four times without recursion (each
listing showing its three directory names), listed `/usr/bin` for interpreter names (13 times) and the first lines
of `/tmp` (3 times), and ran the system `python3`; the helper programs of one episode found their own working
directory with a one-level glob of their agent's runs directory. The few tool outputs that mention `roboprobe` or
`RoboDojo` come from the actor reading its session's copy of Auriga's own source (the module
`robot/model/roboprobe_pose.py` and tool-description text), not from the vendored tree. Recipe content and recipe
paths entered no recorded actor context in either evaluation; the harness reads these files only to check their
digests and never sends them to a model. Limits: no actor started in the 15 hold-only sessions of each evaluation
or in 7 episodes that failed at simulator start; the files the actors wrote to their working directories were mostly
not kept, though the commands and programs that wrote them are recorded; one rollout ends mid-turn, and its
thread-history database shows no further command. The records show what the actors did through their tools (shell,
interactive input, programs, image views), their only file access paths; they are not an operating-system
file-access audit.

Credentials: under the host guard the episode process moves credential-like variables out of its environment
(children do not inherit them; the model relay reads them through `credential_environment.get`) and makes itself
non-dumpable, so its `/proc/<pid>/environ` and memory are closed to the actor. The hosted agent takes the model key
from `--api-key-file` and keeps the job state file and the key file at mode 0 while it runs.

The host guard is a launch attestation, not an OS boundary: the actor keeps this user's rights, could change file
modes back, read files created after the scan, and reach the system trees the walk skips. The hosted image adds the
OS boundary (one container per agent, [deploy/robocoliseum-hosted](../../deploy/robocoliseum-hosted/README.md)).

## Inventory

"Source" paths are relative to `auriga/`. Every entry is rendered as listed whatever the configuration, unless an
option is named.

### Always-on texts

| Text | Source | Class |
| :--- | :--- | :--- |
| Benchmark task prompt header | `apps/gateway/workbench.py` `start` | (a) |
| Native instruction | request `params.prompt` | (a) |
| `Current native execution budget` line (confirmed rows only, `native_steps_limit` null) | `runtime/harness.py` `action_budget` | (a) |
| robot_wait description (rows, budget, timeout) | `robot/backends/robocoliseum/wait_contract.py` `WAIT_DESCRIPTION` | (b) |
| robot_capabilities (`requires_pause_physics_during_inference` null, since whether the hosted simulator pauses physics is unknown) | `robot/backends/robocoliseum/backend.py` | (a) |
| G2 execution contract, robot_action `hold_steps` | `runtime/actions/robocoliseum.py` | (a)/(b) |
| CTEK 90d robot note | `robot/backends/robocoliseum/embodiment.py` `model_note` | (a) |
| G1 robot note | `robot/backends/robocoliseum/embodiments/g1.py` `NOTE` | (a) |
| ARX-One / Agilex robot notes | `robot/backends/robocoliseum/embodiments/arx_agilex.py` | (a) |
| Wuji robot note (hand synergy, palm frames, runtime facts, "the simulator never sends an episode_done request") | `robot/backends/robocoliseum/embodiments/wuji.py` `note` | (a) |
| wbc robot note | `robot/backends/robocoliseum/embodiments/wbc.py` `robot_note` | (a) |
| Generic operation notes (`features.default_task_notes`) | `cortex/context/task_notes.py` | (b) |
| Self-briefing (`features.self_briefing`) | `cortex/context/self_briefing.py` | (a) |

### Option texts of the submission configuration

| Text | Option | Source | Class |
| :--- | :--- | :--- | :--- |
| Public step texts | `forward_segments` | `apps/gateway/workbench.py` `_season2_task_text` | (a): `params.segments` is sent by the official client |
| Dispatch paragraph (one chunk = one dispatch, keepalive rows, receipts, planning advice) | `chunk_dispatch` | `robot/backends/robocoliseum/dispatch_budget.py` `instructions` | (a)/(b): the dispatch count is public |
| Keepalive notice (v2) | `keepalive_notice` | `dispatch_budget.KEEPALIVE_CLAUSES` | (a)/(b): the 120 s reply limit is public |
| Physics-while-thinking note | `inference_physics_note` | `dispatch_budget.PHYSICS_NOTE` | (b): says the hosted setting is unknown |
| Manipulation preferences (v3) | `s2_manipulation_guidance` | `robot/backends/robocoliseum/s2_guidance.py` `TEXTS` | (b): generic advice; object categories and goal kinds, no task, checker value or budget |
| Mobile-base paragraph | `chassis_control` | `embodiments/wbc.py` `instructions` (`_BASE_NAVIGATION`) | (a)/(b) |
| Grasp-outcome, motion-risk, jaw-axis, blocked-contact, pinch-point, grasp-settle receipts | motion block switches | `robot/backends/robocoliseum/motion_report.py` | (b): measured robot facts |
| Multi-seed IK and alternatives | `ik_seeds`, `ik_alternatives`, `w34_profile` | `robot/backends/robocoliseum/motion_extensions.py` | (a)/(b) |
| Contact geometry | `contact_geometry` | `robot/backends/robocoliseum/contact_geometry.py` | (a): robot geometry |
| Rubik rows timeout | `timeout_s_per_row` (hosted `--mujoco-timeout-s-per-row`) | `runtime/actions/robocoliseum.py` `_timeout_description` | (b): transport timing |
| numpy/scipy note | `program_run_libraries_note` | `runtime/actions/robocoliseum.py` | (b) |
| Launcher task notes | `run.task_notes` | `cortex/context/task_notes.py` | refused under compliance |

### Launch-time and runtime reads

| Read | Source | Under compliance |
| :--- | :--- | :--- |
| `instructions.json`, `eval_tasks/<task>.json` | `apps/robocoliseum/protocol.read_native_case` | local evaluation only: the local runner pins a case; nothing of it reaches the policy beyond the instruction the simulator itself sends. Hosted jobs do not use it. |
| Request fields | `robot/backends/robocoliseum/protocol.py` | only images, state, `prompt`, `segments`, `task_name`, `episode_idx`, `episode_done` are kept |
| `native_episode_rows` (Wuji native runtimes) | operator configuration | finalization hold length only, not model-visible. libuipc sends one hold chunk of the remaining rows and repeats it until the native ends the episode; Newton and MuJoCo finalize with a terminal-only reply. |
| Keepalive hold | `keepalive_hold_s` | at most 85 s (above) |

## Shipped configuration

- [`configs/robocoliseum-submission-s2.json`](../../configs/robocoliseum-submission-s2.json): Season II (board `v2`)
  base, the G2 OmniPicker robot, with `submission_compliance: true`, `features.sandbox_enabled: true`,
  `model.native_memories: false`, model `gpt-6.2-astra` (effort `high`). On: `chunk_dispatch`, `hold_chunk_rows`
  60, `finalize_episode_done` (not on libuipc), `dispatch_accounting`, `keepalive_hold_gripper` commanded,
  `keepalive_notice` v2, `forward_segments`, `inference_physics_note`, `program_run_libraries_note`,
  `s2_manipulation_guidance` v3, `ack_grace_s` 5, `confirm_loop_head_stop`, `w34_profile` v4a, `ik_seeds` multi
  and `ik_alternatives` (G2 arms), `contact_geometry` registered (OmniPicker). Deployment bindings stay unset or
  local defaults (`sam_endpoint` null, ports, `ik_sdk`, `codex_home`; the launcher passes a fresh per-episode
  `grasp_memory_dir`).
- [`configs/robocoliseum-submission-s2-profiles.json`](../../configs/robocoliseum-submission-s2-profiles.json): one
  `robocoliseum` overlay per robot (G2 OmniPicker, G1, ARX-One, Agilex, CTEK 90d finemanip, CTEK 90d wbc with base
  control, Wuji Isaac/libuipc/Newton/MuJoCo) without deployment paths: the CTEK 90d motion block and pinch point,
  base control on the wbc robot, `s2_robot_notes_scope` all on the Season II robots, the native runtimes'
  `native_episode_rows` and rows timeouts. Merge the overlay of the robot the official client routes over the base
  file's `robocoliseum` section; the hosted agent does this with `--profiles`, and the case builder for local
  cases. The Newton profile also carries the hosted hold-only policy keys (never merged into the Auriga
  configuration).

## Hosted operation

| Hosted requirement (official skills) | Where it is handled |
| :--- | :--- |
| Tunnel dial, warmup, `ready`, `queued`, `session_open`/`session_close`, `drain`, 30 s reconnect window, unsolicited pongs (`challenge-run-agent` A.1-A.6) | hosted mode, through the official `tunnel_client.py` |
| One episode per platform session | hosted mode starts a fresh Auriga process, run directory and grasp-memory directory per session |
| Robot routing: the profile must match the robot the client routes, or the bridge refuses with `g2_end_effector_mismatch` | hosted mode selects the overlay from `robot_type`/`ee_type`, runtime fields and the task preset |
| `host`/`port` (local simulator binding) | replaced per episode by hosted mode with its own loopback port |
| 120 s per answer including transfer | this mode bounds `keepalive_hold_s` (85 s); hosted mode asks for the keepalive hold at its answer budget and clamps `keepalive_hold_s` to it |
| Actor file access on the agent machine | the sandbox, or `--host-file-guard` with a pruned episode tree (no RoboDojo task recipes) and a stripped native root |

Evaluation `984582cd` ran from the `auriga-rc-hosted` image with `configs/robocoliseum-submission-s2.json` and
`--host-file-guard`. Every launched session recorded `submission_compliance: true`, `file_access: host_guard`,
`waived: []` and a passing host guard with 0 findings. Sessions of the Newton `wok_flip` robot (hold-only, see
[hosted mode](../development/robocoliseum-hosted.md#hold-only-policy-newton-wok_flip)) launch no episode and call no
model, so they record no launch guard.

## Local score estimation

The local runner (`python -m auriga.apps.robocoliseum --case`) runs compliant episodes on a host that holds the
simulator's files, with the local-estimation waiver. `python -m auriga.apps.robocoliseum.season2` writes the cases:
per task and instance, the submission base section plus the robot's profile, `submission_compliance: true` and
`submission_allow_unsandboxed_actor: true` (`--no-waiver` on a host where the sandbox starts), the served model in
`case.budgets.model`, and a fresh grasp-memory directory per episode (the runner passes `<run>/memory`). See
[RoboColiseum integration](../development/robocoliseum.md#local-offline-estimate).

## Validation

- `tests/test_robocoliseum_submission_compliance.py`: launcher task notes are refused (also archived ones on
  resume); the sandbox and native-memories requirements and the keepalive bound are enforced and every shipped
  profile is within it; a non-empty grasp-memory directory is refused; the shipped configuration and all profiles
  load; the dispatch paragraph, physics note, manipulation preferences and robot_wait definition are byte-identical
  to the evaluated revision; and every Season II task name renders, under the base configuration and under its own
  robot's profile, without any of a short list of generic checker, scoring and step-budget words in the prompt,
  developer instructions, tool definitions or the `robot_capabilities detail='full'` read; the two auxiliary model
  calls carry none of them.
- `tests/test_robocoliseum_submission_host_guard.py`: the file-access options and their exclusivity, every guard
  group on temporary host layouts (RoboDojo task recipes in the episode tree, in another export and in a separate
  RoboProbe checkout included), the Workbench record and refusal, and the pruned-tree export: no recipe in it, each
  recorded under `removed`, the model proxy's `upstream()` imports from it, and a revision whose reference client
  checks every vendored file is refused.
- `tests/test_reference_api.py`: `verify_vendored_sources` accepts a missing recipe only in a verified export that
  records it, never `recipes/__init__.py`, an unrecorded recipe or a modified export, and still checks every file
  present.
- `scripts/s2_identity_render.py`: the evaluated renders of every served robot and Season II task name are
  identical to the evaluated revision.
