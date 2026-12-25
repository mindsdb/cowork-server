"""Read the folders of ``git worktree list --porcelain -z`` and which local branch each has checked out."""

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


def worktree_folders(listing: str) -> set[Path]:
    """Every folder Git lists in ``git worktree list --porcelain -z``.

    Compare them as paths, since Git on Windows writes a folder with forward slashes.
    """
    return {Path(entry.split("\0", 1)[0].removeprefix("worktree ")) for entry in listing.split("\0\0")
            if entry.startswith("worktree ")}
