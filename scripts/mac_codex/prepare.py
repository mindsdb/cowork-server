"""Apply the Mac policy change to a clean checkout of the pinned Codex release."""

import hashlib
import sys
import tomllib
from pathlib import Path

VERSION = "0.147.0"
BASE_SHA256 = "9a7a181ac5fab3e8fcecfeeec280f8b0d4fd60c852cf71cdf3b5c65d02401e0c"
RULES = """
; Cowork ENG-4914. Keep other processes' launch arguments and environment private.
(deny process-info* (target others))
(deny sysctl-read (sysctl-name-prefix "kern.procargs"))
"""


def prepare(source: Path) -> None:
    server = Path(__file__).resolve().parents[2]
    deps = tomllib.loads((server / "pyproject.toml").read_text())["project"]["dependencies"]
    rust = source / "codex-rs"
    manifest = tomllib.loads((rust / "Cargo.toml").read_text())
    if f"openai-codex=={VERSION}" not in deps or manifest["workspace"]["package"]["version"] != VERSION:
        raise ValueError("Recheck the Mac policy against the pinned SDK and Codex source")

    policy = rust / "sandboxing/src/seatbelt_base_policy.sbpl"
    original = policy.read_bytes()
    if hashlib.sha256(original).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected Codex base policy")
    # Upstream stamps Cargo.toml at release time. Bring only local workspace
    # versions in sync so cargo can enforce --locked for the entire build.
    lock = rust / "Cargo.lock"
    contents = lock.read_text()
    packages = tomllib.loads(contents)["package"]
    if any("source" in pkg for pkg in packages if pkg["version"] == "0.0.0"):
        raise ValueError("Unexpected external package with a workspace version")
    lock.write_text(contents.replace('version = "0.0.0"', f'version = "{VERSION}"'))
    policy.write_bytes(original + RULES.encode())


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
