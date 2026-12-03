# RoboCasa Tool Replay (model-free)

`auriga.apps.replay.robocasa_tool_replay` replays a recorded RoboCasa run through the tools, Harness and RoboCasa worker of the checkout it runs from. It needs the RoboCasa simulator stack and a GPU, but no model, agent session, SAM service or network. Every actor tool call of the recording is fed again, in recorded order, and each reply is compared with the reply the run sent to Codex. Use it to show that a tree, under the condition the recording ran, returns the recorded replies for the recorded calls (and so executes the recorded native actions identically), or, as an A/B check, that two trees return the same replies for the same recording: replay it once with each tree on the same host, back to back, and compare the two replays' `replies.jsonl` call by call (replay against replay, not against the recording, because RoboCasa can draw a different scene for the same seed in another process). It cannot score a change that alters physics: the recorded calls are open loop (see Limits).

The recordings of the reported development result (each run's `codex-raw.jsonl`) are not published, so outside reviewers can run this replay only on recordings of their own runs; the identity, continuation and receipt gates of the [reproduction guide](robocasa.md#verifying-a-reproduction) need no recording.

## Usage

```sh
# Replay one recorded run on this checkout.
python -m auriga.apps.replay.robocasa_tool_replay \
  --run    <archive>/runs/<case token> \
  --work   replays/<label>/<case token> \
  --config configs/robocasa-dev.json \
  --backend-root <RPent checkout> --robocasa-python <RoboCasa env>/bin/python --assets <robocasa assets> \
  --gpu <GPU index> [--max-calls N]

# One JSON line per replay directory (a replay directory, or a directory of them).
python -m auriga.apps.replay.robocasa_tool_replay summarize replays/<label> > <label>.summary.jsonl
```

Run it with the project interpreter and the checkout under test on `PYTHONPATH` (the worker itself runs under `--robocasa-python`, as in a run).

| Option | Meaning |
| :--- | :--- |
| `--run` | Recorded run directory: `codex-raw.jsonl` (required), `manifest.json`, `summary.json`, `effective_config.json`. Only read; see Write guard. |
| `--work` | New or empty output directory. It must not be the recording, lie inside it or contain it. |
| `--config` | Configuration file of the recorded condition, normally `configs/robocasa-dev.json`; `configs/robocasa-report.json` for a recording of the technical-report condition (on that condition's simulator stack). It is loaded as the gateway loads a run's configuration: defaults, `configs/auriga.json`, `configs/auriga.local.json` when present (recorded as `config.local_config` in `result.json`), then this file. |
| `--backend-root`, `--robocasa-python`, `--assets` | Host paths: `backend.root` (the RPent checkout), `backend.python` (the RoboCasa interpreter) and `robocasa.assets_path`. Each comes from its option, else from the recording's effective configuration, else from the loaded configuration. |
| `--gpu` | Physical GPU of the worker (`run.gpu`); default the recorded one. |
| `--max-calls` | Replay at most this many compared calls (skipped calls do not count). |

The episode comes from the recording: `task`, `seed` and `layout_id` from `manifest.json` (else its effective configuration's `run`), the split from the effective configuration (`robocasa.split`) or the recorded capabilities, the run identity (`run_id`, `episode_id`, `env_instance_id`, `env_generation`) and the actor thread (`thread_id`) from `manifest.json`. Every path the replay's run writes is placed in `--work`: `run.run_dir` (`<work>/run`), `features.grasp_memory_dir` (`<work>/memory`, empty) and `scene.root`.

Exit codes: 0 when the replay completed (divergences are reported, not failures), 2 when it failed or the recording changed while it ran, 4 when it refused to start (nothing written).

## What runs

The replay builds what a Workbench builds for the configuration, without an agent session (`apps/gateway/workbench.py`):

1. the tool specs of `_configured_tool_specs` (for RoboCasa: the native `robot_action`, the world-point queries and `object_table`, per `robocasa` switch), after the Workbench's calibration override (`motion_review`, `robotic_view` and `stereo_guide` off without calibration);
2. the run Store, the RoboCasa backend from `robot.backends.factory.create_backend` (worker directory `<work>/run/private/robot`), the stored image settings, the grasp-memory Store and the `Harness` with the Workbench's arguments (`task_plan_required=True`) and the Codex delivery channels;
3. the Harness steps of `Workbench.start` before the first actor turn, in its order: the program runner, `harness.start()` (worker start and first observation), the startup `robot_capabilities` read and robot-information read through the actor delivery path, the actor catalogue the session starts with (its deferred tools), the recorded actor thread, and the projection of the delivered capabilities onto that thread's context.

The calls come from `codex-raw.jsonl`. A call is an `item/tool/call` request received from the app-server; its reply is the later sent message with the same JSON-RPC id and a `result`. Client requests and their responses, which may reuse the same ids, never pair with a call. Calls are fed in arrival order, each with its recorded parameters (thread, turn and call ids included), through the Codex session's dispatch and the reply path of the tree's Codex client (`RecordedClient._approval`): the native namespace check (a deferred tool of the session's actor catalogue is called in the dynamic-tool namespace, every other tool in none), `Harness.handle_tool`, the tool error reply when either raises, then the actor presentation. A call from another thread is refused by the Harness as it was in the run. A call the run never answered is listed in `result.json` (`unanswered_calls`) and not fed. A native `contextCompaction` item of the actor thread moves the image-context epoch at its recorded position, as the Codex session does, so the image and metadata delivery after it matches the run.

These recorded calls are listed in `replies.jsonl` (`skipped: true`) and never fed:

| Tool | Why |
| :--- | :--- |
| `object_table` | It calls the SAM 3.1 segmentation service; the recording does not hold its masks. Its worker query (`lift_masks`) never steps physics. |
| `program_run` | It runs model-written code in a subprocess. Programs cannot call the RoboCasa `robot_action` (actor only), so skipping them changes no physics. |
| `program_status` | It reads a `program_run` job, which is not replayed. |

## Outputs

| File | Content |
| :--- | :--- |
| `replies.jsonl` | One line per recorded call in arrival order: `call` (position among answered calls), `compared` (position among compared calls), `rpc_id`, `tool`, `same_as_recorded`, `media_items` (recorded and replayed image counts), and the compared forms `recorded` and `replay`. A skipped call has `skipped: true` and the reason. |
| `result.json` | Status and error, the tree (root, git revision, whether tracked files differ), configuration path and local configuration, episode, GPU, worker module, `calls`, `identical_calls`, `first_divergent_call`, `skipped_calls`, `unanswered_calls`, `harness_episode_done`, `replay_native_steps` (the Harness count from the receipts), `replay_episode_end`, the recorded native steps, success and termination from `summary.json`, `worker_close` (the worker's close evidence: the close acknowledgement, `environment_close_completed` and, when the native environment's close raised, its exception type `environment_close_error`, process and reader exit, forced termination, exit mode, return code and errors; a failed environment close is reported, not a replay failure), `model_calls` (always 0), `recording_unchanged`, `normalisation` and `wall_s`. |
| `effective_config.json` | The replay's configuration. |
| `run/`, `memory/` | The replay's own run Store and worker directory, and its grasp-memory Store. |

The last line on stdout is the `summarize` line of the replay. `summarize` recomputes `calls`, `identical_calls`, `first_divergent_call` and `skipped_calls` from `replies.jsonl`, so an unfinished replay is summarized too (`status: incomplete`), and adds `replay_native_steps`, `recorded_native_steps` and `recorded_success`.

## Comparison

A reply is compared as its `success` flag and its text items in order. A JSON text item is parsed (object key order is ignored) and normalised; other text is compared verbatim. Image items are not compared: their bytes come from the renderer, and which views a reply attaches follows the image-delivery state; their counts are reported per call. Two compared forms must have the same canonical JSON text, so types count (`true` is not `1`, `1` is not `1.0`). Normalisation drops these keys at any depth of a JSON text item and rounds floats; nothing else changes. A key is split into lower-case tokens at `_`, `-`, `.` and camelCase boundaries:

| Rule | Keys dropped | Why |
| :--- | :--- | :--- |
| `wall_clock_instant` | last token `at`, or a token `timestamp` or `utc` (`captured_at`, `created_at`, `fetched_at`, `finished_at`) | UTC instants of the run's own clock. |
| `wall_clock_span` | a token `elapsed`, `wall`, `duration` or `latency`, a last token `ms`, or a token `time` unless the first token is `sim` (`elapsed_s`, `latency_s`, `build_ms`) | Wall-clock durations and budgets. `sim_time_s`, the simulated clock, and `timeout_s` are compared. |
| `generated_id` | last token `id` or `uuid` (`observation_id`, `action_id`, `frame_id`, `tool_call_id`, `plan_id`) | Identifiers minted per run. The stable ones (`camera_id`, `robot_model_id`) are fixed by the configuration, so dropping them hides nothing. |
| `digest` | a token `sha`, `sha256` (and other sizes), `md5`, `digest`, `hash`, `checksum` or `fingerprint`, and `byte_size` | Identities and sizes of encoded artifacts. |
| `ref` | last token `ref` or `refs` | Store artifact references. |
| `clock_domain` | `clock_domain` | The label embeds the environment instance id. |
| `float` | none; every float is rounded to 6 decimals (`-0.0` becomes `0.0`, a non-finite float its repr) | Last-bit differences of printed floats. |

`NORMALISATION` in the module holds the same rules and is copied into every `result.json`.

## Write guard

The replay never writes into the recorded run. It refuses (exit 4, nothing written) a work directory that is the recording, lies inside it (symbolic links are resolved first) or contains it, and a work directory that already holds anything. Every path its run writes (`run.run_dir`, `features.grasp_memory_dir`, `scene.root`, and the worker directory below the run directory) is checked to lie inside the work directory before anything starts. The recording's files are only opened for reading; its Store is never opened. A fingerprint of every file and directory below the recording (path, mode, size and modification time) is taken before and after the replay; `result.json` records `recording_unchanged`, and a change fails the replay. Replay sealed runs only: a run that is still being written changes the fingerprint.

## Limits

- **Open loop.** Recorded calls were chosen against the recorded observations. After the first call whose physics differs, later calls act on a different world, so later divergences say nothing more; a physical claim holds only up to `first_divergent_call`.
- **Same simulator stack.** Identity with the recording needs the recording's RPent, robocasa, robosuite and MuJoCo versions, asset tree and renderer. Some tasks draw a different scene for the same task and seed in a different process; compare the first observation (the first `robot_observe` reply) before reading anything else.
- **Skipped tools.** The SAM `object_table` chain and programs are not replayed, so this replay gives no identity evidence for them.
- **Images** are not compared (see Comparison).
- **Context epochs.** Native context compactions are replayed. Epoch changes that `codex-raw.jsonl` does not show (a relay-side `/responses/compact`, an uncertain tool-reply delivery) are not, so delivery after them can differ.
- **One session.** A recording with more than one environment generation (a resumed run) is not supported.
- **GPU admission.** The replay takes no evaluation-queue GPU lease (HD replay does); run it on GPUs to which no queue is admitting cases.
- **Startup only as far as the Harness.** The prompt, developer instructions, tool catalogue and manifest are not produced; `scripts/robocasa_identity_render.py` compares those.

Tests: `tests/test_robocasa_tool_replay.py` records runs through the real Workbench (fake agent session) on the real RoboCasa backend, whose worker command line runs the real worker protocol and adapter on the fixture kitchen of `tests/robocasa_fixture.py`, then replays them through the CLI; recording and replay both run `configs/robocasa-dev.json` unchanged. It covers call matching (arrival order, JSON-RPC ids shared with client requests, unanswered calls, broken lines), the session's namespace rule for deferred tools, each normalisation rule, the skip list, identity and the first divergent call, `--max-calls`, a native context compaction, the worker's close evidence (including a native environment close that raises), the write guard (inside, equal, around, symlinked, used work directory) and `summarize` (including a torn last line).
