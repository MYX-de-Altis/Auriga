# RoboCasa365 Target50 Development Protocol

Benchmark group name: **`robocasa365-target50-dev`**. It pins the development cells of the Target50 tasks: all **50 Target50 tasks** (18 `atomic`, 16 `composite_seen`, 16 `composite_unseen`) × environment **seeds 1–50** on the RoboCasa **`target`** split, **layout 0**, one fresh worker process per cell: **2,500 cells**. The partition [`partition-t340.json`](partition-t340.json) selects the evaluated 340-cell panel.

**This is not the official RoboCasa365 leaderboard protocol.** The official runner (`openpi` `examples/robocasa`) evaluates `split=pretrain` with `seed=7` and 50 sequential resets per task under the official per-task horizon. Results on this group are development measurements only and are never reported as leaderboard results (`reference_protocol.official_protocol_difference` in [`group.json`](group.json)). The official protocol is the [`robocasa365-target50-official`](../robocasa365-target50-official/README.md) group; the generator refuses the official cells (split `pretrain` with seed 7) in every other group.

A queue manifest records the sha256 of [`group.json`](group.json) as `group_definition_sha256`; a manifest generated from this tree records `e385ff1bcbea0c4029737be4d74d6a47fc54f4c400a329fa1eb6b04dd496e8be`. The manifests of the reported run recorded `a14b743b06e1a0a218ddc12722297e489862a052d9c344db44ceb29d93062b10` for an earlier wording of `group.json` with identical cases: only descriptive strings and the protocol grid's entry in `sources` (its location and digest) differ. The tasks, `cases_sha256`, the reporting rules and the adapter's required configuration are unchanged, and `cases.csv` and `partition-t340.json` are the same bytes.

## Cases and Identity

[`cases.csv`](cases.csv) has one row per cell with columns `case_id, task, category, split, seed, layout_id`, in the order of the protocol grid (seed-major, tasks alphabetical). [`derive_cases.py`](derive_cases.py) derives it and `partition-t340.json`, without any outcome-based filtering, from the protocol grid [`source/target50-2500.json`](source/target50-2500.json) named in `group.json` `sources` (sha256 `283f085adc14b4d3c5fc98d9a518525c608eab0fdba9967238b71d117a406c95`, pinned in the script): the 2,500 cells as task, seed, category and layout, with no outcomes. Its `cases` are the same bytes as those of the grid file the earlier `group.json` pinned (sha256 `a741a49b22ab834989226ffb06d384cf818dfe40efe2f686163663dfff24ea62`); only the descriptive fields before them differ. The cases checksum and the source digest are recorded in `group.json`.

| Field | Meaning |
| --- | --- |
| `case_id` | `<task>__<split>__g<seed>__l<layout_id>`, for example `OpenDrawer__target__g2__l0`. |
| `split` | RoboCasa dataset split (`target`); the library scene identity uses it as `variant`. |
| `seed` | RoboCasa environment seed of the episode; the library scene identity uses it as `eval_seed`. |
| `layout_id` | Always `0`: a case runs one seed of one task in a fresh process; there are no sequential resets. |
| `category` | `atomic`, `composite_seen` or `composite_unseen`; fixed per task and used for the 18/16/16 weighting. |

The generated queue manifest's `protocol_cases` carry `variant=split` and `eval_seed=seed`, so the Experiment Library pairs runs by `(task, target, seed, 0)`. RoboCasa can draw a different scene for the same seed on repeated runs: confirm scene identity (for example the first agent-view frame) before reading a paired difference as a method effect.

## Partition

| File | Cells | Selection | Use |
| --- | ---: | --- | --- |
| [`partition-t340.json`](partition-t340.json) | 340 | the 18 atomic tasks on seeds 1–10, the 32 composite tasks on seeds 1–5 | The evaluated panel of the reported development result ([RoboCasa365 Reproduction](../../docs/development/robocasa.md#result)). |

A RoboCasa partition is a list of `blocks`, each a cartesian product of `tasks` × `seeds`; blocks may not overlap or name cells outside `cases.csv`, and the selected rows keep the canonical `cases.csv` order. Other panels can be passed as partition files of the same shape.

## Generating Manifests

Run from the root of the checkout that will be frozen for the queue, with a fresh run root per batch that names no task, seed or split:

```sh
PANEL=robocasa365-target50-dev
CONFIG=/path/to/condition.json            # configs/robocasa-dev.json with the machine paths, see the reproduction guide
RUN_ROOT=/path/to/new-run-root
python scripts/benchmark_group.py \
  --group "$PANEL" \
  --partition "benchmarks/$PANEL/partition-t340.json" \
  --config "$CONFIG" \
  --run-root "$RUN_ROOT/runs" \
  --output "$RUN_ROOT/queue-manifest.json" \
  --max-parallel <n> --max-cases-per-gpu 2
python -m auriga.apps.evaluation.queue "$RUN_ROOT/queue-manifest.json" --output "$RUN_ROOT/queue"
```

(`python` is the project interpreter.) The RoboCasa adapter requires `backend.environment=robocasa` and `robocasa.split=target` in the resolved configuration (`auriga_adapter.required_config`, defaults included), so a configuration with another split cannot produce cases labelled `target`; it rejects the ARX-only `pi05` tool and validates every case with the queue's own command builder without starting anything. The group declares `grasp_memory_isolation: fresh_per_attempt`: every case receives its own grasp-memory directory under `--memory-root` (default `<run-root>/case-memories/<case_id>`), which must not exist yet. Under the compliance profile of `configs/robocasa-dev.json` every run and memory directory is a random case token (`case_naming: opaque_per_attempt`) and relaunches draw fresh ones, while titles, tags and `protocol_cases` keep the case identity for the report and the library. `--max-cases-per-gpu` writes the queue's per-GPU case cap into the manifest. Launch the manifest as the [Experiment Completion Hook](../../docs/development/experiment-completion-hook.md) describes.

## The Technical-Report Condition

The technical report's RoboCasa365 result (71.8%) covers **all 2,500 cells** of this
group. Its condition is [`configs/robocasa-report.json`](../../configs/robocasa-report.json) ([RoboCasa365
Reproduction](../../docs/development/robocasa.md#technical-report-condition)): generate the manifest as above with that
configuration and **without `--partition`**. The cells are the ones the frozen v1 package ran (`case_id`
`<task>__target__g<seed>__l0`; `run.seed` is the RoboCasa environment seed, split `target`, layout 0). The condition
has no compliance profile, so case directories are named by their case identity rather than by opaque tokens, and no
sandbox, so the sandbox preflight does not apply. Report with `scripts/robocasa_report.py` as below.
[`group.json`](group.json) is unchanged: its `known_differences` name the development condition, and its cells are the
same for both conditions. The two results are not comparable ([Step
limits](../../docs/development/robocasa.md#step-limits)).

## Retries and Reporting

The queue relaunches a case only after an infrastructure failure the RoboCasa backend declares retryable (a corrupted offscreen render, `robot_render_corrupted`, or a native GPU allocation failure) and, under the compliance profile, only when the attempt provably executed no native step ([Benchmark OOM Retries](../../docs/development/benchmark-oom-retries.md)). Results are reported on the **first launch only**: a relaunch never replaces the first launch's outcome, and unscored or missing cells stay in every denominator as non-successes. The weighted score is `(18 × atomic + 16 × composite_seen + 16 × composite_unseen) / 50` over the category means of per-task fixed-denominator success rates (`reporting` in `group.json`).

[`scripts/robocasa_report.py`](../../scripts/robocasa_report.py) computes these figures offline from the generated manifest and each case's first-launch `summary.json`, read through the shared scoring policy:

```sh
python scripts/robocasa_report.py \
  --manifest "$RUN_ROOT/queue-manifest.json" --queue "$RUN_ROOT/queue" \
  --output /path/to/new-report.json --cells-csv /path/to/new-cells.csv
```

The primary view is `first_launch_strict` (each cell's first launch); with `--queue` the report adds `first_verdict` (the first attempt with a scored verdict in launch order; a cell without one counts as a failure) and `relaunches` (counts by phase and by the native failure behind them, plus the relaunches the pre-start rule refused). The report keeps every protocol cell in the denominator (`success_rate`), adds `process` (termination reasons, delivered model completions per episode, budget exhaustion, actor continuations and the provider-reported `served_models`), and returns no weighted rate when a panel lacks one of the three categories. `--baseline` pairs the same `(task, seed)` cells with a per-cell CSV (`--baseline-success-column`) and gives the discordant cells, the net difference and an exact two-sided McNemar p-value; `--scene-fingerprints` restricts that pairing to cells whose two runs drew the same scene. The `--cells-csv` output is itself a valid baseline for the next comparison.

## Re-deriving the Cases

```sh
python -I benchmarks/robocasa365-target50-dev/derive_cases.py /path/to/new-directory
PYTHONPATH=.:tests python -m unittest test_benchmark_group
```

The script reads `source/target50-2500.json` unless another grid is given before the output directory, refuses a source whose sha256 differs from the pinned digest and never overwrites files. `test_benchmark_group` re-derives `cases.csv` and `partition-t340.json` from the in-tree grid and compares them byte for byte; its other checks verify coverage, identity, categories, the partition and memory isolation offline.
