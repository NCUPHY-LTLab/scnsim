"""Build the reviewed source-only transition for the Tutorial manifests.

Run from the repository root after the binding-script constants are final.
The prior binding is the current binding with every changed package file and
the binding script restored to their bytes at the prior published commit; it
must reproduce the publication record already in each manifest.
"""
import hashlib
import importlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
binding = importlib.import_module("engineer_publication_binding")
PRIOR = binding.PRIOR_PUBLISHED_GIT_COMMIT


def prior_hash(path):
    result = subprocess.run(["git", "show", f"{PRIOR}:{path}"], capture_output=True, cwd=ROOT)
    if result.returncode != 0:
        return None
    return hashlib.sha256(result.stdout).hexdigest()


def prior_tree_files():
    listing = subprocess.run(["git", "ls-tree", "-r", "--name-only", PRIOR, "src/scnsim"],
                             capture_output=True, text=True, cwd=ROOT, check=True).stdout.split()
    return {path: prior_hash(path) for path in listing
            if Path(path).suffix in {".py", ".jl", ".json", ".toml", ".cpp"}
            and not path.startswith("src/scnsim/_agent_knowledge/")}


tree = prior_tree_files()
transitions = {}
for chapter in range(1, 9):
    module = importlib.import_module(f"generate_engineer_chapter{chapter}")
    name = f"chapter-{chapter:02d}-artifacts.json"
    path = ROOT / "examples" / "engineer" / "figures" / name
    raw = path.read_bytes()
    manifest = json.loads(raw)
    current = module._binding()
    prior = deepcopy(current)
    prior["sources"] = {key: (prior_hash(key) or "absent") for key in current["sources"]}
    prior["source_tree"] = {"files": dict(tree), "sha256": binding._canonical_sha256(tree)}
    if binding._publication_record(prior) != manifest["publication_binding"]:
        raise SystemExit(f"{name}: reconstructed prior binding does not match the published record")
    artifacts = manifest["artifacts"]
    historical = binding._historical_execution(manifest, prior, prior_publication_artifacts=artifacts)
    transitions[name] = {
        "artifacts": dict(artifacts),
        "deltas": binding._transition_deltas(prior, current),
        "historical_execution": historical,
        "prior_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "prior_publication_binding_sha256": binding._canonical_sha256(prior),
        "prior_publication_rebind_sha256": binding._canonical_sha256(manifest["publication_rebind"]),
        "publication_binding_sha256": binding._canonical_sha256(current),
    }
document = {
    "prior_published_git_commit": PRIOR,
    "schema": "scnsim.engineer_publication_transitions.v1",
    "transition_id": binding.TRANSITION_ID,
    "transitions": transitions,
}
binding.TRANSITION_FILE.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(binding.TRANSITION_FILE)
for name, row in transitions.items():
    print(name, sorted(row["deltas"]["source_files"]), sorted(k for k, v in row["deltas"]["teaching_sources"].items()))
