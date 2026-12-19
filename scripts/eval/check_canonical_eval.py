"""Offline generation protocol guard for NEW primary MusicCaps evaluations.

The HARN supplies the approved command manifest. At registration call
check_command(manifest, proposed_argv). Immediately before GPU launch, pass
the actual resolved argv and use the returned tuple without shell expansion.
The CLI checks a manifest only and never starts a process. It does not verify
operator approval, checkpoint provenance, storage, locks or completion.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "docs/experiments/canonical_eval_cfg3_fidelity8_policy.json"
POLICY_SHA256 = "4fd9a1cddbe391efc1643446a0bfc67f2d12f66a26096f252319a93e2a329c5a"
# Existing 5,521-ID MusicCaps id/caption TSV, also pinned by 114.
MUSICCAPS_SHA256 = "de567b13c39b6e7f7b3666f257817322ea119bcdece82fb5e8700b4a7470e51f"


def check_command(manifest, argv):
    """Validate the generation subset of a contract and its concrete eval.py argv."""
    raw = POLICY.read_bytes()
    if hashlib.sha256(raw).hexdigest() != POLICY_SHA256:
        raise ValueError("canonical policy changed without a reviewed guard update")
    policy = json.loads(raw, object_pairs_hook=unique_keys)
    protocol = policy["protocol"]
    if manifest["protocol_id"] != policy["protocol_id"] or (
        json.dumps(manifest["protocol"], sort_keys=True) != json.dumps(protocol, sort_keys=True)
    ):
        raise ValueError("protocol must match the canonical policy")
    label = manifest["label"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", label) or not re.search(
        r"(?:^|_)cfg3_fidelity8(?:_|$)", label
    ) or len(re.findall(r"cfg[0-9]", label.lower())) != 1:
        raise ValueError("label must encode cfg3_fidelity8")
    if not isinstance(argv, (list, tuple)) or not all(isinstance(x, str) for x in argv):
        raise ValueError("expected argv array of strings")
    if list(argv) != manifest["argv"] or len(argv) < 3:
        raise ValueError("resolved command differs from registration")
    if not Path(argv[0]).is_absolute() or argv[1] != str(ROOT / "eval.py"):
        raise ValueError("expected absolute Python and repository eval.py paths")

    required = {
        "--num_steps": str(protocol["steps"]),
        "--cfg_strength": str(protocol["cfg_strength"]),
        "--negative_prompt": protocol["negative_prompt"],
        "--seed": str(protocol["generation_seed"]),
        "--tsv": manifest["tsv"],
        "--model_path": manifest["checkpoint"],
        "--output": manifest["output"],
    }
    switches = {"--use_meanflow", "--full_precision", "--no_text_attention_mask", "--no_q", "--use_rope"}
    values = set(required) | {"--quality_level", "--encoder_name", "--variant", "--text_c_dim"}
    args = {}
    tokens = iter(argv[2:])
    for flag in tokens:
        if flag in args or flag not in switches | values:
            raise ValueError(f"duplicate or unrecognized argument {flag}")
        value = True if flag in switches else next(tokens, None)
        if value is None or (isinstance(value, str) and (not value or value.startswith("--"))):
            raise ValueError(f"missing value for {flag}")
        args[flag] = value
    for flag in ("--use_meanflow", "--full_precision", "--no_text_attention_mask"):
        required[flag] = True
    for flag, expected in required.items():
        if flag not in args or args[flag] != expected:
            raise ValueError(f"missing or incorrect {flag}")
    if ("--no_q" in args) == ("--quality_level" in args):
        raise ValueError("specify exactly one conditioning mode")
    if "--quality_level" in args and not re.fullmatch("[0-9]", args["--quality_level"]):
        raise ValueError("quality_level must be 0..9")
    for key in ("tsv", "checkpoint", "output"):
        if not Path(manifest[key]).is_absolute() or ".." in Path(manifest[key]).parts:
            raise ValueError(f"{key} must be an absolute path")
    if label not in Path(manifest["output"]).parts:
        raise ValueError("output path missing registered label")
    if manifest["tsv_sha256"] != MUSICCAPS_SHA256 or (
        hashlib.sha256(Path(manifest["tsv"]).read_bytes()).hexdigest() != MUSICCAPS_SHA256
    ):
        raise ValueError("MusicCaps TSV does not match the registered reference")
    return tuple(argv)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key}")
        result[key] = value
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    options = parser.parse_args()
    try:
        data = json.loads(options.manifest.read_text(), object_pairs_hook=unique_keys)
        check_command(data, data["argv"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"HOLD: {exc}")
    print("Generation protocol matches. No authorization or launch.")
