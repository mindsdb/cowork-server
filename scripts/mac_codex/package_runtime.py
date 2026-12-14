"""Stage a private candidate wheel using the upstream Python runtime layout."""

import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

from codex_cli_bin import bundled_package_dir
from prepare import VERSION


def stage(source: Path, executable: Path, dest: Path) -> None:
    installed = bundled_package_dir()
    metadata = json.loads((installed / "codex-package.json").read_text())
    if version("openai-codex-cli-bin") != VERSION or metadata["version"] != VERSION:
        raise ValueError("The bundled runtime and the patch must target the same Codex version")
    if metadata["target"] not in {"aarch64-apple-darwin", "x86_64-apple-darwin"}:
        raise ValueError("Expected a macOS runtime")
    shutil.copytree(source / "sdk/python-runtime", dest)
    manifest = dest / "pyproject.toml"
    template = manifest.read_text()
    if template.count('version = "0.0.0-dev"') != 1:
        raise ValueError("Unexpected upstream wheel template")
    manifest.write_text(template.replace('version = "0.0.0-dev"', f'version = "{VERSION}+cowork.1"'))
    package = dest / "src/codex_cli_bin"
    for name in ("codex-resources", "codex-path"):
        shutil.copytree(installed / name, package / name)
    shutil.copy2(installed / "codex-package.json", package)
    (package / "bin").mkdir()
    shutil.copy2(executable, package / "bin/codex")
    shutil.copy2(source / "LICENSE", package / "LICENSE")
    shutil.copy2(source / "NOTICE", package / "NOTICE")
    (package / "COWORK_CHANGES.txt").write_text(
        f"Cowork modified Codex {VERSION} to restrict macOS process inspection (ENG-4914).\n"
    )


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
