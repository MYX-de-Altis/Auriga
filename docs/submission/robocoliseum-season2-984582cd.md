# RoboColiseum Season II leaderboard submission: evaluation 984582cd

This page records what the robocoliseum.ai Season II hosted evaluation
`984582cd-7504-4292-b762-01ea949aa6d9` ran, so that a reviewer can rebuild and rerun the same agent.

## Evaluated code

| Item | Value |
| --- | --- |
| Evaluation UUID | `984582cd-7504-4292-b762-01ea949aa6d9` |
| Source revision | `59e0cb84ab43b41914242d311d1ab85e903553f5` (tag `rc2-s2-eval-984582cd`), the evaluated revision: its code archive was provided to the reviewers; the tag is in the private repository |
| Docker image | `auriga-rc-hosted:59e0cb8`, built from that revision with [deploy/robocoliseum-hosted](../../deploy/robocoliseum-hosted/README.md) |
| Episode tree | every replay package of the run records `source.source_revision` = the revision above and `source.tree_record_sha256` = `7e8b87eaa86de3feae878b02aa8db8f15350da3bf4bc01070d4aa25efc266086` (`SUBMISSION_TREE.json` of the image) |
| Agents | 4 containers, one official `tunnel_client` agent each |

This repository keeps the RoboColiseum code paths the evaluation used; the RoboColiseum research options that the
evaluation left off are not part of it. The rest of Auriga (the shared framework, RoboDojo and RoboCasa365) is the
repository's own. These RoboColiseum options remain, all off in the evaluated configuration:

- hosted-agent flags that are off by default and were not passed by the evaluated launch: `--stale-frame-hold`,
  `--capture-clock`, `--downlink-mbps`, `--route-probe-429-down` and the check-only `--allow-unsandboxed-actor`;
- earlier text versions that no evaluated robot uses: `grasp_outcome_version` `v1` and `w34_profile` `v3` (the
  keepalive notice `v1` and the manipulation guidance `v1` and `v2` were removed, and those two options now accept
  only the evaluated `v2` and `v3`);
- values that no evaluated robot uses: `keepalive_hold_gripper` `measured`, `hand_synergy_preset` `pinch` and
  `motion_risk_near_reference` `route_end`.

`scripts/s2_identity_render.py` renders the session start of every served robot and every Season II task name on
in-memory robot fixtures (no simulator, model or network), under the hosted configuration and under the local one:
task prompt, developer instructions, tool definitions, self-briefing text, the `robot_capabilities` and
`robot_information` replies, the native runtimes' robot note, the rendered `features`/`model`/`robocoliseum`
sections and the hold-only policy. These renders are identical for this repository and `59e0cb8`
(`<59e0cb8 tree>`: the evaluated code archive or a checkout of the tag):

```bash
PYTHONPATH=<this repository>/tests:<59e0cb8 tree> python scripts/s2_identity_render.py \
  --configs <59e0cb8 tree>/configs --out base.json
PYTHONPATH=tests:. python scripts/s2_identity_render.py --configs configs --out clean.json
python scripts/s2_identity_render.py --compare base.json clean.json   # exit 1 on the first difference
```

The render covers the session start only; tool replies after it are not part of it. One reply label is kept as
evaluated: the outer `frame_id` of a G2 `geometry_query` batch reply is `env_origin`, as `59e0cb8` sent it, while
each per-query result is in `base_link` (the unused `frames` list left from an unevaluated option was removed; the
output is unchanged). The source snapshot the actor can read
(`cortex/session/actor_source.published_files("robocoliseum")`: the shared `SOURCE_FILES` plus the four
RoboColiseum files its backend declares) differs from `59e0cb8` in 17 files: the shared Harness, tool, presentation
and contract files that Auriga main and RoboCasa365 changed after the RoboColiseum fork;
`runtime/actions/robocoliseum.py` and `robot/backends/robocoliseum/contract.py`, where branches and comments of
removed options are deleted (`robot_action` also declares that it replaces the built-in tool); and
`perception/depth/segmented_surface.py`, whose `object_table` error handling after the SAM-endpoint check is
narrowed (a malformed SAM reply is `unavailable` with reason `segmentation_reply_malformed`, an internal error
raises). Under the evaluated `sam_endpoint` null every reachable `object_table` reply is byte-identical. An image
built from this repository has its own `SUBMISSION_TREE.json` and source revision.

The `auriga-rc-hosted:59e0cb8` image also contained the 42 RoboDojo task recipes of the vendored RoboProbe client
(`third_party/roboprobe/source/policy/RoboDojo_Agent_L3_Inspect/recipes/*.md`): each holds one RoboDojo task's
capability dimension, description and scoring ladder from the RoboDojo wiki, six add a `Notes` section that is not
from the wiki, and two, `match_and_pick_from_conveyor` and `stack_bowls`, carry Season II task names. The actor ran
unsandboxed under `--host-file-guard` and could read them; the `59e0cb8` guard accepted them because
`SUBMISSION_TREE.json` listed them. No rendered prompt, tool definition or receipt depends on them (the renders above
are identical), and no RoboColiseum code path reads them. A check of the actors' own session records of this
evaluation (166 hosted sessions, 1,184 Codex actor rollouts, the app-server streams, event stores, Codex thread and
state databases, helper programs and process logs) found no actor command or program that names the vendored tree,
a recipes directory or any Markdown file, no tool output that names the vendored tree or a recipes directory, and
none of the text every recipe contains; recipe content and paths entered no recorded actor context. The check
covers what the actors did through their tools, not an operating-system file-access audit
([details and limits](../design/robocoliseum-submission-compliance.md#without-the-sandbox)). An export of this
repository leaves the recipes out ([Rebuild and rerun](#rebuild-and-rerun)).

## Model and weights

Auriga trains no weights. Each episode is driven by a hosted large language model through an OpenAI-compatible
Responses API, with the tools, robot notes and action contracts in this repository:

| Item | Value |
| --- | --- |
| Model | `gpt-6.2-astra`, reasoning effort `high` |
| Route | the `relay1` route with in-episode failover to the `relay2` route, two OpenAI-compatible relay routes serving the same model ([route failover](../development/robocoliseum-hosted.md#in-episode-route-failover---failover-route-default-off)) |
| Weights | none. The only other solver is the IK solver (`ik_solver` 0.4.3 wheel from Genie Sim: Pinocchio + NLopt optimisation, no learned parameters) |

Every agent started on `relay1` with `relay2` as in-episode failover. During a `relay1` outage the supervisor
(`supervise_job.sh`) restarted one agent on `relay2`. Most sessions ran on `relay1`; some ran on `relay2` after
failover.

API keys are not part of the repository or the image. They are mounted at run time as a mode-0600 file.

## Run configuration

The configuration is the shipped Season II submission file
[configs/robocoliseum-submission-s2.json](../../configs/robocoliseum-submission-s2.json)
(`robocoliseum.submission_compliance` on, see
[submission compliance](../design/robocoliseum-submission-compliance.md)) with the per-robot overlays of
[configs/robocoliseum-submission-s2-profiles.json](../../configs/robocoliseum-submission-s2-profiles.json), plus
these agent settings:

| Setting | Value | Effect |
| --- | --- | --- |
| WBC robot | `g2_crsb_90d_wbc_chassis` | whole-body-control tasks command the chassis (`wheels`) as well as the arms |
| `--model-route` / `--failover-route` | `relay1`, `relay2` | in-episode switch when the episode's route stops answering; no episode is restarted |
| `supervise_job.sh` | on | restarts an agent that exits while the job runs (the restart on `relay2` above) |
| `--mujoco-timeout-s-per-row` | `2.5` | per-row chunk timeout of the MuJoCo (Rubik's cube) runtime |
| `--host-file-guard` | on (entry point) | the actor runs unsandboxed in the container behind the launch-time host guard |
| Newton `wok_flip` | hold-only policy of the profile | the agent answers every frame with a hold and launches no episode |
| `--replay-export`, `--replay-thumbnails first` | on (`start_job.sh`) | a debugging record of each episode's requests and replies, sent to a write-only host collector; not model-visible |

## Results

Evaluation `984582cd` completed all 50 tasks (status Completed, 50/50); its Overall score is the mean of the four
boards.

| Board | Evaluation 984582cd |
| :--- | ---: |
| Overall | **0.4231** |
| Precision Manipulation (finemanip) | 0.6067 |
| Cross-Embodiment Transfer (crsemb) | 0.3706 |
| Whole-Body Coordination (wbc) | 0.5146 |
| Dexterous Manipulation (dexmanip) | 0.2007 |

## Rebuild and rerun

On a host with docker and the official `challenge-route-inference` scripts, from this repository (the export leaves
out the 42 RoboDojo task recipes and lists each under `removed` in `SUBMISSION_TREE.json`):

```bash
deploy/robocoliseum-hosted/prepare_context.sh --out <build_dir> --rev HEAD \
  --genie <genie_sim checkout> --official <challenge-route-inference/scripts> --python <Auriga env python>
docker build --network host --build-arg AURIGA_REV=$(git rev-parse HEAD) -t auriga-rc-hosted:<tag> <build_dir>

# self-check of the image: host guard and compliance of every rendered configuration
docker run --rm --network none auriga-rc-hosted:<tag> check

# one job, 4 agents, relay1 route with relay2 failover, Rubik timeout
RELAY1_BASE_URL=<relay1 base URL> RELAY2_BASE_URL=<relay2 base URL> FAILOVER_ROUTES=relay2 \
  AGENT_ARGS="--mujoco-timeout-s-per-row 2.5" \
  deploy/robocoliseum-hosted/start_job.sh <job prefix> <tag> relay1 4
```

To rebuild the evaluated image's file set exactly, recipes included, run `59e0cb8`'s own
`deploy/robocoliseum-hosted/prepare_context.sh --rev 59e0cb8` from a checkout of `59e0cb8`; this repository's
`scripts/rc2_submission_tree.py` refuses `--rev 59e0cb8`, whose model proxy checks every vendored file at start.

[start_job.sh](../../deploy/robocoliseum-hosted/start_job.sh) documents the job state file and key files it
expects. Its defaults match the command above: the route label `relay1` reads `RELAY1_BASE_URL` and
`RELAY1_API_KEY` (any label `<label>` maps to `<LABEL>_BASE_URL` and `<LABEL>_API_KEY`; `primary` reads
`OPENAI_API_KEY`), and the job state and agent directories are `AURIGA_JOBS_DIR=~/jobs` and
`AURIGA_HOSTED_DIR=~/hosted`. [supervise_job.sh](../../deploy/robocoliseum-hosted/supervise_job.sh) restarts an agent that
exits while the job is still running. The build environment is described in
[deploy/robocoliseum-hosted/README.md](../../deploy/robocoliseum-hosted/README.md) and the Auriga environment in
[environment.yml](../../environment.yml) and [requirements.lock.txt](../../requirements.lock.txt). Local cases of
the Season II task list for the local runner are described in
[RoboColiseum integration](../development/robocoliseum.md#local-season-ii-cases).
