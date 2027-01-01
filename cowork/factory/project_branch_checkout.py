"""Select an explicitly named Code task branch without taking another checkout's branch."""

from pathlib import Path

from cowork.coding.workspace import GitRunner, WorkspaceError


def ensure_project_branch(*, git: GitRunner, folder: Path, name: str) -> bool:
    """Create a missing ref before checkout so even a failing hook can be rolled back."""
    checked = git.run(folder, "check-ref-format", "--branch", name, check=False)
    if checked.returncode or checked.stdout.strip() != name:
        raise WorkspaceError("Enter a valid Git branch name")
    exists = git.run(folder, "show-ref", "--verify", "--quiet", f"refs/heads/{name}", check=False)
    if exists.returncode == 0:
        return False
    if exists.returncode != 1:
        raise WorkspaceError(exists.stderr.strip() or "Could not check the task branch")
    git.run(folder, "update-ref", "--no-deref", f"refs/heads/{name}", "HEAD", "")
    return True


def switch_to_task_branch(*, git: GitRunner, folder: Path, name: str) -> str | None:
    """Check out a task's named branch in its new worktree, making it at HEAD when it is missing.

    Return the head of a branch that already existed, so the task's diff starts there and leaves out
    the branch's earlier commits. Return None when this call made the branch.
    """
    start = git.run(folder, "rev-parse", "--verify", "HEAD").stdout.strip()
    created = ensure_project_branch(git=git, folder=folder, name=name)
    try:
        git.run(folder, "switch", "--no-guess", name)
    except Exception:
        if created:
            # A failing checkout hook leaves the new ref. This call made it, so this call removes it.
            git.run(folder, "update-ref", "-d", f"refs/heads/{name}", start, check=False)
        raise
    return None if created else git.run(folder, "rev-parse", "--verify", "HEAD").stdout.strip()
