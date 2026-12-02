"""纯 core 层公共任务规则目录读取与校验（不依赖 cortex 及更高层模块）。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

# 保持 JSON 目录文件原路径不动，仅按包内相对路径读取数据。
ROBOCASA_CATALOG_PATH = Path(__file__).resolve().parents[1] / "cortex" / "context" / "robocasa_task_rules_v2.json"


def load_robocasa_public_task_rules(task, catalog_path=None):
    """读取并校验单个 RoboCasa365 任务的公共规则条目，返回归档记录。"""
    path = ROBOCASA_CATALOG_PATH if catalog_path is None else Path(catalog_path)
    data = path.read_bytes()
    document = json.loads(data)
    entry = document["tasks"].get(task) if isinstance(task, str) else None
    if entry is None:
        raise ValueError(f"robocasa_public_task_rules_unavailable:{task}: the RoboCasa365 task-rule catalogue "
                         "documents no such task; run a task it documents or set robocasa.public_task_rules=false")
    rules, heading, source = entry.get("public_rules"), document.get("heading"), entry.get("source")
    if (not isinstance(rules, list) or not rules
            or any(not isinstance(rule, str) or not rule.strip() or "\n" in rule for rule in rules)
            or not isinstance(heading, str) or not heading.strip() or "\n" in heading
            or not isinstance(source, list) or not source
            or any(not isinstance(line, str) or not line.startswith("robocasa/") for line in source)):
        raise ValueError("invalid_public_task_rules_catalog:" + task)
    return dict(task=task, catalog="robocasa365", version=document["version"],
                catalog_sha256=hashlib.sha256(data).hexdigest(), status="documented",
                derived_from=document["derived_from"], source_lines=source, public_rules=rules,
                text=heading + "\n" + "\n".join("- " + rule for rule in rules))
