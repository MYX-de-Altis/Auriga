"""Season II local case builder: frozen local-runner cases for the Season II task list.

For every task of the task list (``benchmarks/robocoliseum/season2-tasks.json``) and instance, it chooses the robot's
embodiment the way the hosted agent routes it (the preset-name prefixes and runtimes of
``auriga/apps/robocoliseum_hosted/embodiments.py``), renders the ``robocoliseum`` section from the submission config
and that robot's profile (``configs/robocoliseum-submission-s2.json`` + ``-profiles.json``; deployment bindings from
the embodiment entry; ``submission_compliance`` and, unless ``--no-waiver``, the local estimation waiver
``submission_allow_unsandboxed_actor``), and writes one case per job for ``python -m auriga.apps.robocoliseum --case``:

    python -m auriga.apps.robocoliseum.season2 --plan-only                     # the job plan as JSON lines
    python -m auriga.apps.robocoliseum.season2 --out DIR --genie-root GENIE --genie-python GENIE_PY \\
        --assets-root ASSETS [--model gpt-6.2-astra] [--endpoint-env URL_VAR --api-key-env KEY_VAR] [--task SHORT ...]

``DIR/configs/<case>.json`` is the policy configuration, ``DIR/cases/<case>.json`` the case (validated with
``protocol.validate_case`` against the Genie checkout), ``DIR/manifest.json`` the plan. The case's
``budgets.model`` names the served model (default: the submission config's ``model.name``). Native Wuji runtimes
(libuipc, Newton, MuJoCo) get a configuration but no case: the local runner's native launcher drives the Isaac
application only. Nothing is started.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
TASKS = REPO / "benchmarks/robocoliseum/season2-tasks.json"
CONFIG = REPO / "configs/robocoliseum-submission-s2.json"
PROFILES = REPO / "configs/robocoliseum-submission-s2-profiles.json"
# Deployment bindings of the shipped files (relative paths); the embodiment entry supplies them per case.
DEPLOYMENT_KEYS = ("host", "port", "ik_solver_config", "control_binding", "ik_sdk")
WAIVER = "submission_allow_unsandboxed_actor"
PATH_KEYS = ("control_binding", "ik_solver_config", "ik_sdk", "ik_urdf")


def load_tasks(path=TASKS):
    return json.loads(Path(path).read_text())["tasks"]


def embodiment_for(task, runtime):
    """The hosted embodiment that serves ``task`` on ``runtime``: the entry whose preset prefixes name the task and
    whose runtime matches (routing.classify reads the runtime from the request; refine_by_task the preset)."""
    from ..robocoliseum_hosted.embodiments import EMBODIMENTS
    found = [name for name, entry in EMBODIMENTS.items()
             if entry["runtime"] == runtime and task.startswith(entry["task_prefixes"])]
    if len(found) != 1:
        raise ValueError(f"season2_embodiment_not_unique:{task}:{runtime}:{','.join(found)}")
    return found[0]


def robocoliseum_section(embodiment, *, waiver=True, config=CONFIG, profiles=PROFILES):
    """The ``robocoliseum`` section of one robot without deployment bindings (sorted keys)."""
    base = json.loads(Path(config).read_text())
    table = json.loads(Path(profiles).read_text())["profiles"]
    if embodiment not in table:
        raise KeyError(f"no submission profile for embodiment {embodiment!r}")
    rc = dict(base["robocoliseum"])
    rc.update(table[embodiment]["robocoliseum"])
    for key in DEPLOYMENT_KEYS:
        rc.pop(key, None)
    rc["submission_compliance"] = True
    if waiver:
        rc[WAIVER] = True
    return dict(sorted(rc.items()))


def plan(tasks, instances, *, model, batch="s2", waiver=True, config=CONFIG, profiles=PROFILES):
    """One job per (task, instance): name, task, sub, family, runtime, emb, instance, model, overrides."""
    jobs = []
    for item in tasks:
        embodiment = embodiment_for(item["task"], item["runtime"])
        overrides = robocoliseum_section(embodiment, waiver=waiver, config=config, profiles=profiles)
        for instance in instances:
            jobs.append(dict(name=f"{batch}-{item['short']}-i{instance}", short=item["short"], task=item["task"],
                             sub=item["sub_task"], family=item["family"], runtime=item["runtime"], emb=embodiment,
                             instance=int(instance), model=model, overrides=deepcopy(overrides)))
    return jobs


def deployment_paths(embodiment, *, auriga_root, genie_root):
    """Absolute control_binding/ik_solver_config/ik_sdk/ik_urdf of one embodiment (hosted embodiment overlay)."""
    from ..robocoliseum_hosted.embodiments import DEFAULTS, entry, fill
    from ..robocoliseum_hosted.routing import PACKAGE
    dev, pkg = str(Path(auriga_root).resolve()), str(Path(genie_root).resolve() / PACKAGE)
    paths = {key: fill(value, dev=dev, pkg=pkg, sdk="") for key, value in DEFAULTS.items()}
    for key, value in entry(embodiment)["rc"].items():
        if key in PATH_KEYS:
            paths[key] = fill(value, dev=dev, pkg=pkg, sdk=paths["ik_sdk"])
    return paths


def policy_document(job, *, auriga_root, genie_root, config=CONFIG):
    """The Auriga configuration document of one job (the submission config's sections, the job's section)."""
    document = json.loads(Path(config).read_text())
    rc = dict(job["overrides"], **deployment_paths(job["emb"], auriga_root=auriga_root, genie_root=genie_root))
    rc.update(host="127.0.0.1", port=8999)
    document["robocoliseum"] = dict(sorted(rc.items()))
    document["model"] = dict(document.get("model") or {}, name=job["model"])
    if rc.get(WAIVER):
        document["features"] = dict(document.get("features") or {}, sandbox_enabled=False)
    return document


def snapshot_source(root):
    """(source binding, patch bytes) of a git checkout: HEAD, the sha256 of ``git diff HEAD`` and untracked sources."""
    root = Path(root).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    patch = subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--binary"])
    untracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"])
    files = {}
    for item in untracked.split(b"\0"):
        if not item:
            continue
        name = item.decode()
        path = root / name
        if path.suffix in (".py", ".json", ".toml", ".yaml", ".yml", ".urdf", ".sh"):
            if path.is_symlink():
                raise ValueError("untracked_source_symlink_requires_explicit_snapshot")
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"root": str(root), "revision": revision, "patch_sha256": hashlib.sha256(patch).hexdigest(),
            "files": files}, patch


def _vlm_scoring(genie_root, sub_task, instance, args):
    from .protocol import PACKAGE
    info = Path(genie_root) / PACKAGE / "benchmark/config/llm_task" / sub_task / str(instance) / "instructions.json"
    if info.is_file() and json.loads(info.read_text()).get("eval_type") == "VLM":
        return dict(api_key_env=args.vlm_api_key_env, base_url_env=args.vlm_base_url_env, model=args.vlm_model)
    return None


def build_case(job, port, args, sources):
    """Write the configuration and the case of one Isaac job; returns the case path."""
    from auriga.core.config import Config
    from .protocol import CONDITIONS, auriga_control_files, read_native_case, validate_case
    out, auriga_root, genie_root = Path(args.out).resolve(), Path(args.auriga_root).resolve(), Path(args.genie_root).resolve()
    identity = read_native_case(genie_root, job["task"], job["family"], layout_id=job["instance"])
    if identity["sub_task_name"] != job["sub"]:
        raise ValueError(f"season2_sub_task_mismatch:{job['task']}:{identity['sub_task_name']}")
    document = policy_document(job, auriga_root=auriga_root, genie_root=genie_root, config=args.config)
    config_file = out / "configs" / (job["name"] + ".json")
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(json.dumps(document, indent=1) + "\n")
    data = config_file.read_bytes()
    policy = {"root": str(auriga_root), "python": str(args.auriga_python), "port": int(port),
              "command": [str(args.auriga_python), "-u", "-m", "auriga.apps.gateway", "--config", "{config_file}"],
              "config": str(config_file), "config_sha256": hashlib.sha256(data).hexdigest(),
              "config_snapshot": Config.from_dict(json.loads(data), base=config_file.parent).to_dict()}
    if args.endpoint_env:
        policy.update(model_route="environment", endpoint_env=args.endpoint_env, api_key_env=args.api_key_env)
    budgets = dict(deepcopy(CONDITIONS["auriga"]), model=job["model"])
    native = {"root": str(genie_root), "python": str(args.genie_python), "assets_root": str(Path(args.assets_root)),
              "pause_physics_during_inference": True, "idle_kit_during_inference": 0}
    vlm = _vlm_scoring(genie_root, job["sub"], job["instance"], args)
    if vlm:
        native["vlm_scoring"] = vlm
    case = {"version": 1, "case_id": job["name"], "condition": "auriga", **identity,
            "run_dir": str(out / "runs" / job["name"]), "cwd": str(auriga_root), "native": native,
            "policy": policy, "budgets": budgets, "sources": sources, "deployment_files": {},
            "native_robot_config": job["overrides"]["native_robot_config"]}
    case["deployment_files"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in auriga_control_files(case).values()}
    validate_case(case)
    path = out / "cases" / (job["name"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(case, indent=1) + "\n")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", default=str(TASKS), help="Season II task list (JSON)")
    parser.add_argument("--task", action="append", help="only these short names (repeatable)")
    parser.add_argument("--instances", default=None, help="comma list (default: the task list's instances)")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--profiles", default=str(PROFILES))
    parser.add_argument("--model", default=None, help="served model (default: the config's model.name)")
    parser.add_argument("--batch", default="s2", help="case-name prefix: <batch>-<short>-i<instance>")
    parser.add_argument("--no-waiver", action="store_true",
                        help="leave out submission_allow_unsandboxed_actor (a host where the actor sandbox starts)")
    parser.add_argument("--plan-only", action="store_true", help="print the job plan as JSON lines; write nothing")
    parser.add_argument("--out", help="new directory for configs/, cases/ and manifest.json")
    parser.add_argument("--genie-root", help="Genie Sim 3.6 checkout (git) the cases are bound to")
    parser.add_argument("--genie-python", help="interpreter (or wrapper) that runs the Genie application")
    parser.add_argument("--assets-root", help="Genie Sim assets directory")
    parser.add_argument("--auriga-root", default=str(REPO), help="Auriga checkout (git) the policy runs from")
    parser.add_argument("--auriga-python", default=sys.executable, help="interpreter of the policy process")
    parser.add_argument("--port", type=int, default=47100, help="first loopback policy port (one per case)")
    parser.add_argument("--endpoint-env", help="model endpoint variable name (model_route 'environment')")
    parser.add_argument("--api-key-env", help="model key variable name (with --endpoint-env)")
    parser.add_argument("--vlm-api-key-env", default="VLM_API_KEY", help="VLM-scored tasks: scorer key variable")
    parser.add_argument("--vlm-base-url-env", default="VLM_BASE_URL", help="VLM-scored tasks: scorer URL variable")
    parser.add_argument("--vlm-model", default="qwen3-vl-plus", help="VLM-scored tasks: scorer model")
    args = parser.parse_args(argv)
    task_file = json.loads(Path(args.tasks).read_text())
    tasks = task_file["tasks"]
    if args.task:
        unknown = sorted(set(args.task) - {item["short"] for item in tasks})
        if unknown:
            parser.error("unknown short names: " + ",".join(unknown))
        tasks = [item for item in tasks if item["short"] in args.task]
    instances = ([int(value) for value in args.instances.split(",")] if args.instances
                 else task_file.get("instances", [0, 1, 2]))
    model = args.model or json.loads(Path(args.config).read_text())["model"]["name"]
    jobs = plan(tasks, instances, model=model, batch=args.batch, waiver=not args.no_waiver, config=args.config,
                profiles=args.profiles)
    if args.plan_only:
        for job in jobs:
            print(json.dumps(job))
        return 0
    if not (args.out and args.genie_root and args.genie_python and args.assets_root):
        parser.error("--out, --genie-root, --genie-python and --assets-root are required (or --plan-only)")
    if bool(args.endpoint_env) != bool(args.api_key_env):
        parser.error("--endpoint-env and --api-key-env go together")
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} is not empty")
    sources = {"auriga": snapshot_source(args.auriga_root)[0], "genie": snapshot_source(args.genie_root)[0]}
    manifest = []
    for index, job in enumerate(jobs):
        entry = {key: job[key] for key in ("name", "task", "sub", "family", "runtime", "emb", "instance", "model")}
        if job["runtime"] == "isaac":
            entry["case"] = str(build_case(job, args.port + index, args, sources))
        else:
            document = policy_document(job, auriga_root=args.auriga_root, genie_root=args.genie_root,
                                       config=args.config)
            config_file = out / "configs" / (job["name"] + ".json")
            config_file.parent.mkdir(parents=True, exist_ok=True)
            config_file.write_text(json.dumps(document, indent=1) + "\n")
            entry.update(case=None, config=str(config_file), reason="native_runtime_not_driven_by_the_local_runner")
        manifest.append(entry)
    (out / "manifest.json").write_text(json.dumps({"version": 1, "jobs": manifest}, indent=1) + "\n")
    print(json.dumps({"out": str(out), "jobs": len(manifest), "cases": sum(bool(item["case"]) for item in manifest)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
