"""Check or install the L2 capture hooks in a matching Atom v2 source checkout."""
import argparse
import difflib
import hashlib
from pathlib import Path
import subprocess


# Line numbers refer to the unmodified sources identified by the digests below.
# Only our instrumentation ships with Auriga. Git builds/applies the complete
# change against the local checkout, without overwriting a different sampler.
MODEL_DIR = Path("wall_x/model/qact/qwen3_5")
HOOKS = {
    "qwen3_5_inference_mixin.py": (
        "04f8d7c25317f968224e0bdc0a821ec31791deb6247e03f80c00402f97cb4122",
        "a41f6f1ea8ad31fe4e704f914beecdb90c06a3db568692370a3c9680ae8dd4b1",
        {
            9: "from atom_confidence.wallx import begin_pass, finish_candidate",
            384: "        begin_pass(adarms_cond_0, attention_mask)",  # cached prefill
            415: "            begin_pass(adarms_cond, attention_mask)",  # cached postfix, original padding
            542: "        finish_candidate(predict_action_norm)",  # after optional refiner
            743: "            begin_pass(adarms_cond, attention_mask, rtc=use_rtc)",  # uncached full pass
            843: "        finish_candidate(predict_action_norm)",
        },
    ),
    "qwen3_5_vla_attention.py": (
        "c1501133a254394f05b3b245efd763031500d1195f60cc8d7c3078e2551b305b",
        "97d15d99dc6f7f0ee323184e8c2d76b4ce775cea382d8a6ce54618e8e0eba8bf",
        {
            7: "from atom_confidence.wallx import observe_kv",
            782: "        observe_kv(self, key_states, value_states)",  # after RoPE/cache, before dispatch
        },
    ),
}


def install(root, *, apply=False):
    root = Path(root).resolve()
    patch = []
    for filename, (original_digest, installed_digest, additions) in HOOKS.items():
        relative = (MODEL_DIR / filename).as_posix()
        source = (root / relative).read_text(encoding="utf-8")
        digest = hashlib.sha256(source.encode()).hexdigest()
        if digest == installed_digest:
            continue
        if digest != original_digest:
            raise ValueError(f"unsupported or locally modified Atom source: {relative}")
        lines = source.splitlines(keepends=True)
        updated = lines.copy()
        for line, content in reversed(list(additions.items())):
            updated.insert(line - 1, content + "\n")
        compile("".join(updated), relative, "exec")
        patch.extend(difflib.unified_diff(lines, updated, "a/" + relative, "b/" + relative))
    if not patch:
        return "Atom v2 capture hooks already installed"
    command = ["git", "apply"]
    data = "".join(patch).encode()
    subprocess.run(command + ["--check", "-"], input=data, cwd=root, check=True)
    if apply:
        subprocess.run(command + ["-"], input=data, cwd=root, check=True)
        return "Atom v2 capture hooks installed"
    return "Atom v2 sources match; hooks can be installed with --apply"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atom_checkout", type=Path)
    parser.add_argument("--apply", action="store_true", help="apply both hooks to the local Atom checkout")
    args = parser.parse_args()
    print(install(args.atom_checkout, apply=args.apply))
