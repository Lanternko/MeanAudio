"""Controller entry point for the first generation phase of a new canonical run.

The queue owner supplies and persists approval, locks, live preflight checks,
event delivery and transitions. This module has no standalone launch mode.
"""

from dataclasses import dataclass
from pathlib import Path

from scripts import validate_experiment_harness_documents as schema
from scripts.experiment_harness import canonical_generation as generation
from scripts.experiment_harness.runtime_binding import sha256_file
from scripts.handoff_evidence import check_research_hold


@dataclass(frozen=True)
class CanonicalPhase:
    contract: Path
    preflight: Path
    ledger: Path
    queue: Path
    manifest: Path
    action_id: str

    def _verify(self, *, launching):
        paths = dict(contract=self.contract, preflight=self.preflight,
                     ledger=self.ledger, queue=self.queue)
        loaded = {k: schema.load_json_document_with_hash(p) for k, p in paths.items()}
        docs = {k: item.value for k, item in loaded.items()}
        hashes = {k: item.raw_sha256 for k, item in loaded.items()}
        issues = schema.validate_documents(**docs, raw_hashes=hashes, require_raw_hashes=True)
        if issues:
            raise ValueError(issues[0].render())

        contract = docs["contract"]
        check_research_hold(contract["experiment_id"], "launch" if launching else "register")
        entry = next(e for e in docs["queue"]["entries"]
                     if (e["experiment_id"], e["run_id"]) ==
                     (contract["experiment_id"], contract["run_id"]))
        if entry["status"] != ("active" if launching else "ready"):
            raise ValueError("queue entry is not eligible for this transition")
        by_id = {e["entry_id"]: e for e in docs["queue"]["entries"]}
        if any(by_id[key]["status"] != "completed" for key in entry["dependencies"]):
            raise ValueError("scientific dependency incomplete")
        events = [e["event_kind"] for e in docs["ledger"]["events"]]
        expected = ["contract_registered", "preflight_passed"]
        if launching:
            expected.append("resources_acquired")
        if events != expected:
            raise ValueError("expected a fresh generation ledger, never a replay or resume")

        phase = contract["phases"][0]
        if phase["action_id"] != self.action_id:
            raise ValueError("not the registered first phase")
        command = next(c for c in contract["commands"] if c["action_id"] == self.action_id)
        if launching:
            resource = entry["assigned_resource"]
            if (resource["resource_type"] != "gpu" or
                    resource["resource_id"] != command["environment"].get("CUDA_VISIBLE_DEVICES")):
                raise ValueError("assigned GPU differs from generation command")

        manifest = schema.load_json_document_with_hash(self.manifest)
        data = manifest.value
        inputs = {a["path"]: a["sha256"] for a in phase["input_artifacts"]}
        if (len(inputs) != len(phase["input_artifacts"])
                or inputs.get(str(self.manifest)) != manifest.raw_sha256
                or inputs.get(data["tsv"]) != data["tsv_sha256"]
                or inputs.get(data["checkpoint"]) != data["checkpoint_sha256"]
                or data["output"] not in phase["output_paths"]
                or data["report"] not in phase["output_paths"]):
            raise ValueError("manifest inputs or outputs differ from phase")
        return hashes, manifest.raw_sha256, tuple(command["argv"])

    def register(self):
        """Supply this digest to the controller's durable, authenticated store."""
        observed = self._verify(launching=False)
        digest = generation.register_generation(self.contract, self.manifest, self.action_id)
        self._check_snapshot(observed)
        return digest

    def _check_snapshot(self, observed):
        hashes, manifest_hash, _ = observed
        if (any(sha256_file(getattr(self, key)) != value for key, value in hashes.items())
                or sha256_file(self.manifest) != manifest_hash):
            raise ValueError("HARN bundle changed during verification")

    def launch(self, *, registered_digest, authorize):
        """Caller holds the lease and supplies the authenticated live gate."""
        observed = self._verify(launching=True)

        def check_live(binding):
            if authorize(binding) is not True:
                return False
            self._check_snapshot(observed)
            return True

        return generation.launch_generation(
            self.contract, self.manifest, self.action_id, observed[2],
            registered_digest=registered_digest, authorize=check_live,
        )
