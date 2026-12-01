"""Submission-compliant mode (``robocoliseum.submission_compliance``, default off).

The official RoboColiseum route-inference protocol (``challenge-route-inference/references/protocol.md``,
section "Runtime extensions") states: "Checker requirements, ``task_evaluation``, live score progress, and step
budgets remain local to evaluation and must not be added to these inference requests." The hosted task inventory
"can differ from this checkout", and the policy only receives what the official client sends.

The model-visible texts of this tree contain no checker requirements, step budgets or task-keyed evaluator notes,
whatever the configuration; ``docs/design/robocoliseum-submission-compliance.md`` lists every text the model
receives. With the switch on, launcher-supplied ``run.task_notes`` (free operator text that no check can classify)
are refused (``ConfigError('submission_compliance_forbids:run.task_notes,...')``, checked by ``Config``).
``features.default_task_notes`` (the generic versioned operation notes of ``cortex/context/task_notes.py``, not
keyed on a task) and ``features.task_instruction_overrides`` (RoboDojo only) are allowed. Off, nothing changes.

The text rules cover only what Auriga sends. Two other channels are closed by requirements (``Config``,
``ConfigError('submission_compliance_requires:<names>')``):

- file access: ``features.sandbox_enabled`` must be true, or one explicit alternative must be set. Without the
  bubblewrap sandbox the actor's shell and ``program_run`` read the whole host, including a local Genie checkout
  (``problems.json``, checker source) and earlier runs; with it they see only the
  run's own directories and the ``/harness`` source snapshot (``cortex/session/actor_source.py``). The
  alternatives (``FILE_ACCESS_ALTERNATIVES``, at most one, never together with the sandbox) are
  ``robocoliseum.submission_host_guard`` (``submission_host_guard.py``: the launch refuses unless no benchmark or
  private file is readable) and ``robocoliseum.submission_allow_unsandboxed_actor`` (an explicit waiver for local
  score estimation). ``submission_host_guard.file_access_mode`` names the one that applied; the run manifest
  records it;
- cross-episode state: ``model.native_memories`` must be false, and ``Workbench`` refuses a fresh run whose
  ``features.grasp_memory_dir`` already holds records (``submission_compliance_requires_fresh_grasp_memory``), so
  operation_memory lessons of earlier episodes, possibly written under another configuration, cannot be read.

``keepalive_hold_s`` is bounded by ``HOSTED_ANSWER_BUDGET_S``: the hosted simulator waits at most 120 s per answer
including the frame download (``challenge-run-agent`` A.6), and a keepalive timer that starts only when the request
has reached Auriga needs the rest for transfer.
"""
from __future__ import annotations

# robocoliseum.keepalive_hold_s upper bound (s) under submission_compliance. The hosted simulator waits at most 120 s
# for an answer, including the download of its ~6.5 MB frame (challenge-run-agent SKILL.md A.6); the keepalive
# timer starts when the request reaches Auriga. 85 s leaves 35 s for transfer and relay queueing; it is also the
# per-answer budget at which the hosted agent (robocoliseum_hosted.episode answer_budget_s) asks
# for the keepalive hold. The official relay's own response_timeout (route_inference.py, default 90 s, at most
# 100 s) is above it.
HOSTED_ANSWER_BUDGET_S = 85.

# Cross-section settings submission_compliance requires (Config.__post_init__): (dotted name, required value).
# features.sandbox_enabled may be replaced by one of FILE_ACCESS_ALTERNATIVES (robocoliseum options).
REQUIRED_SETTINGS = (
    ("features.sandbox_enabled", True),
    ("model.native_memories", False),
)
FILE_ACCESS_ALTERNATIVES = ("submission_host_guard", "submission_allow_unsandboxed_actor")


def run_violations(run):
    """run.* names that submission_compliance forbids (Config.__post_init__)."""
    return [f"run.{name}" for name in ("task_notes", "task_notes_source") if getattr(run, name, None) is not None]


def archived_notes_violations(notes):
    """run.* names of launcher notes in a resumed run's archived task notes (Workbench resume path): a resume resends
    the archived text without Config's check, so launcher notes are refused there as on a fresh start."""
    config = (notes or {}).get("config") or {}
    return [f"run.{name}" for name, key in (("task_notes", "custom_text"), ("task_notes_source", "custom_source"))
            if config.get(key) is not None]


def missing_requirements(config):
    """REQUIRED_SETTINGS names whose value differs from the required one (Config.__post_init__)."""
    names = []
    alternatives = [name for name in FILE_ACCESS_ALTERNATIVES if getattr(config.robocoliseum, name, False)]
    for name, required in REQUIRED_SETTINGS:
        section, field = name.split(".")
        if name == "features.sandbox_enabled" and alternatives:
            continue
        if getattr(getattr(config, section), field) != required:
            names.append(f"{name}={str(required).lower()}")
    return names


def file_access_conflicts(config):
    """The file-access options set together although at most one applies (Config.__post_init__)."""
    names = [f"robocoliseum.{name}" for name in FILE_ACCESS_ALTERNATIVES if getattr(config.robocoliseum, name, False)]
    if config.features.sandbox_enabled and names:
        return ["features.sandbox_enabled"] + names
    return names if len(names) > 1 else []


def check(rc):
    """RoboColiseumConfig.__post_init__ hook: the keepalive bound."""
    from .config import ConfigError
    if float(rc.keepalive_hold_s) > HOSTED_ANSWER_BUDGET_S:
        raise ConfigError(f"submission_compliance_keepalive_hold_s_above:{HOSTED_ANSWER_BUDGET_S:g}")


def check_config(config):
    """Config.__post_init__ hook: launcher task notes, then the cross-section requirements."""
    from .config import ConfigError
    names = run_violations(config.run)
    if names:
        raise ConfigError("submission_compliance_forbids:" + ",".join(names))
    names = missing_requirements(config)
    if names:
        raise ConfigError("submission_compliance_requires:" + ",".join(names))
    names = file_access_conflicts(config)
    if names:
        raise ConfigError("submission_file_access_exclusive:" + ",".join(names))
    if config.robocoliseum.submission_host_guard_paths and not config.robocoliseum.submission_host_guard:
        raise ConfigError("submission_host_guard_paths_require_submission_host_guard")
    if any(not str(path).startswith(("/", "~")) for path in config.robocoliseum.submission_host_guard_paths):
        raise ConfigError("submission_host_guard_paths_must_be_absolute")
    runs_root = config.robocoliseum.submission_host_guard_runs_root
    if runs_root is not None and not config.robocoliseum.submission_host_guard:
        raise ConfigError("submission_host_guard_runs_root_requires_submission_host_guard")
    if runs_root is not None and not str(runs_root).startswith("/"):
        raise ConfigError("submission_host_guard_runs_root_must_be_absolute")
