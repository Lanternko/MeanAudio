"""Registration and child launch boundary for new canonical HARN phases.

Only the owning controller may use this adapter. It supplies a schema-validated
contract and authenticates the binding against its durable approval record.
The controller retains its resource lease through the child's lifetime.
There is deliberately no standalone launcher or automatic secondary fallback.
"""

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

from scripts.eval import check_canonical_eval as guard
from scripts.experiment_harness.runtime_binding import canonical, sha256_file


def _load(contract_path, manifest_path, action_id):
    contract_raw = Path(contract_path).read_bytes()
    manifest_raw = Path(manifest_path).read_bytes()
    contract = json.loads(contract_raw, object_pairs_hook=guard.unique_keys)
    manifest = json.loads(manifest_raw, object_pairs_hook=guard.unique_keys)
    commands = [c for c in contract["commands"] if c["action_id"] == action_id]
    if len(commands) != 1 or contract["schema_bundle_id"] != "harn-schema-v1":
        raise ValueError("expected a unique HARN v1 generation action")
    command = commands[0]
    if command["working_directory"] != str(guard.ROOT):
        raise ValueError("unexpected generation working directory")
    if not contract["experiment_id"] or not contract["run_id"]:
        raise ValueError("missing experiment or run identity")
    binding = {
        "experiment_id": contract["experiment_id"], "run_id": contract["run_id"],
        "action_id": action_id,
        "contract_sha256": hashlib.sha256(contract_raw).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "policy_sha256": sha256_file(guard.POLICY),
    }
    return hashlib.sha256(canonical(binding)).hexdigest(), manifest, command


def _verified_argv(manifest, command, resolved_argv):
    if not isinstance(resolved_argv, (list, tuple)) or list(resolved_argv) != command["argv"]:
        raise ValueError("resolved argv differs from HARN command")
    argv = guard.check_command(manifest, resolved_argv)
    if not Path(argv[0]).samefile(sys.executable):
        raise ValueError("generation must use the HARN Python interpreter")
    if sha256_file(Path(manifest["checkpoint"])) != manifest["checkpoint_sha256"]:
        raise ValueError("checkpoint digest mismatch")
    return argv


def register_generation(contract_path, manifest_path, action_id):
    """Return a binding for the controller to persist and submit for approval."""
    digest, manifest, command = _load(contract_path, manifest_path, action_id)
    _verified_argv(manifest, command, command["argv"])
    _targets(manifest, prelaunch=False)
    _environment(command)
    return digest


def _targets(manifest, *, prelaunch):
    root = Path(manifest["runtime_root"])
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("invalid runtime root")
    if prelaunch:
        info = root.lstat()
        if (root.resolve(strict=True) != root or not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700):
            raise ValueError("expected a private owned 0700 runtime root")
    output, report = Path(manifest["output"]), Path(manifest["report"])
    label = manifest["label"]
    if (output == report or output in report.parents or report in output.parents
            or (label not in report.parts and label not in report.name)):
        raise ValueError("expected separate, labeled output and report")
    for target in (output, report):
        if root not in target.parents or ".." in target.parts:
            raise ValueError("generation target outside the run root")
        if prelaunch and (target.resolve() != target or target.exists() or target.is_symlink()):
            raise ValueError("stale or unsafe generation target")


def _environment(command):
    env = command["environment"]
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", env.get("CUDA_VISIBLE_DEVICES", "")) or not set(env) <= {
        "CUDA_VISIBLE_DEVICES", "PYTHONUNBUFFERED", "OMP_NUM_THREADS", "MKL_NUM_THREADS"
    }:
        raise ValueError("missing GPU assignment or unexpected environment")
    return env


def launch_generation(contract_path, manifest_path, action_id, resolved_argv, *,
                      registered_digest, authorize):
    """Launch only after the host verifies this binding and all live gates.

    authorize(digest) must check the independently authenticated registration,
    preflight, resources, delivery and state machine, returning exactly True.
    Exceptions or denial propagate to the controller's normal HOLD handler.
    """
    # Freeze caller-owned argv before any callbacks can mutate it.
    resolved_argv = tuple(resolved_argv)
    binding, _, _ = _load(contract_path, manifest_path, action_id)
    if binding != registered_digest:
        raise ValueError("generation differs from registered binding")
    if authorize(binding) is not True:
        raise PermissionError("canonical generation not authorized")
    observed, manifest, command = _load(contract_path, manifest_path, action_id)
    if observed != binding:
        raise ValueError("registration changed during authorization")
    env = _environment(command)
    argv = _verified_argv(manifest, command, resolved_argv)
    _targets(manifest, prelaunch=True)
    return subprocess.Popen(argv, cwd=command["working_directory"], env=env,
                            shell=False, start_new_session=True)
