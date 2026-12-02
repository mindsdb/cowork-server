"""The local computer identity shared by startup and Code mode."""

import os
import uuid
from pathlib import Path


def local_computer_id(root: Path) -> str:
    path = root / "control" / "local-computer-id"
    try:
        value = path.read_text(encoding="utf-8").strip()
        if value:
            return value
    except FileNotFoundError:
        pass
    value = f"computer-{uuid.uuid4().hex}"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        temp.write_text(value + "\n", encoding="utf-8")
        try:
            # Linking fails if the id already exists, so a concurrent
            # first start adopts the winner's id instead of minting a
            # second local computer.
            os.link(temp, path)
        except FileExistsError:
            existing = path.read_text(encoding="utf-8").strip()
            if existing:
                return existing
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return value
