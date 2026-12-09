"""Read which folder has each local branch checked out."""

from pathlib import Path


def checked_out_branches(listing: str) -> dict[str, list[Path]]:
    """Each local branch and its folders, from ``git worktree list --porcelain -z``.

    The ``-z`` form keeps a folder whose name holds a newline in one record.
    """
    branches: dict[str, list[Path]] = {}
    for entry in listing.split("\0\0"):
        fields = entry.split("\0")
        if not fields[0].startswith("worktree "):
            continue
        for field in fields[1:]:
            if field.startswith("branch refs/heads/"):
                branches.setdefault(field.removeprefix("branch refs/heads/"), []).append(Path(fields[0].removeprefix("worktree ")))
    return branches
