"""Frozen model-facing contracts of the RoboCasa world-map queries (RLinf/RPent ``robots/robocasa``, Apache-2.0).

``robocasa_tools.json`` keeps RPent's two read-only query entries (``back_project_batch``, ``query_world_map``) byte
for byte, as frozen from RPent d903f38; RPent's physical primitives are not ported. The technical-report condition
(``robocasa.legacy_observation_contract``, which needs ``robocasa.legacy_world_maps``: RPent's own world-map record and
tools) builds their ToolSpecs from this data, so the descriptions and schemas the model reads there are RPent's. The
current contracts of ``runtime/tools/plugins/robocasa.py`` describe the same queries on either world-point record.
"""
import json
from pathlib import Path

CONTRACTS = Path(__file__).with_name("robocasa_tools.json")


def load_contracts():
    """The frozen query entries, in file order: ``[{name, description, inputSchema, effect}]``."""
    return json.loads(CONTRACTS.read_text())["tools"]
