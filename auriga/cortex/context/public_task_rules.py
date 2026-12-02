"""Frozen public task rules, never runtime evaluator state.

The RoboDojo sections, verbatim from the official task pages (``robodojo_task_rules.json``), and the RoboCasa365
success conditions of the Target50 tasks (``robocasa_task_rules_v2.json``), restated from the public RoboCasa source
(each task's ``_check_success``) at a pinned commit: every fixture-joint condition stated as the moving part, its axis
relative to the fixture's front, its travel and the threshold as a fraction of it, checked against the RoboCasa fixture
models, and the visible effects the fixtures draw. The actor receives only the rule text; the record archived with the
run also carries the catalogue version, its digest and the provenance.
"""

import hashlib
import json
from pathlib import Path

from ...core.public_task_rules import load_robocasa_public_task_rules


CATALOG_PATH = Path(__file__).with_name("robodojo_task_rules.json")
ROBOCASA_CATALOG_PATH = Path(__file__).with_name("robocasa_task_rules_v2.json")


def actor_task_rules_text(record):
    """Remove the historical citation heading, including when resuming a run."""
    text = (record or {}).get("text")
    if not text:
        return None
    heading, separator, body = text.partition("\n")
    if heading.startswith("Official RoboDojo public task rules ("):
        return "RoboDojo task rules:" + separator + body
    return text


def public_task_rules(task):
    data = CATALOG_PATH.read_bytes()
    catalog = json.loads(data)
    entry = catalog["tasks"].get(task)
    record = dict(task=task, version=catalog["version"],
                  catalog_sha256=hashlib.sha256(data).hexdigest(),
                  status="documented" if entry else "unavailable", text=None)
    if entry is None:
        return record
    rules = entry["public_rules"]
    if (not isinstance(rules, list) or not rules
            or any(not isinstance(rule, str) or not rule.strip() for rule in rules)
            or not entry["source_url"].startswith("https://robodojo-benchmark.com/")):
        raise ValueError("invalid_public_task_rules_catalog:" + task)
    record.update(source_url=entry["source_url"], public_rules=rules,
                  text="\n\n".join(rules))
    return record


def robocasa_public_task_rules(task):
    """The public success conditions of one RoboCasa365 task (robocasa.public_task_rules), as the record a run archives.

    The catalogue is ``robocasa_task_rules_v2.json`` (ROBOCASA_CATALOG_PATH, read at call time). ``text`` is what the
    actor reads: the catalogue's heading and one ``- `` line per rule, in catalogue order. The record adds the catalogue
    version and sha256, the RoboCasa source the rules were derived from (``derived_from``: package, version, repository,
    commit and the fixture models the rules were checked against) and the task's source lines (``source_lines``,
    ``<file>:<lines> (what)``); none of these reach the actor. A task without an entry is refused
    (``robocasa_public_task_rules_unavailable:<task>``): the switch never runs a task without its rules."""
    return load_robocasa_public_task_rules(task, catalog_path=ROBOCASA_CATALOG_PATH)
