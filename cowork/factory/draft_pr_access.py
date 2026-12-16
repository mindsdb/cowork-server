"""What a draft PR's push or PR lacks on GitHub, in the words its agent and the user read.

Two things can stop ``pr_create_draft`` that the agent can't fix: the Project has no GitHub connection for the
repository, or the connection can't write there. Both refusals name what is missing and where the user fixes it. They
are also the only refusals that let an agent push for itself, and only on a harness whose every ``git push`` and gh
write asks the user first (``ASKS_BEFORE_PUSH``).
"""

import json
import re

import httpx

from cowork.coding.integrations import DeveloperAccessRefused, DeveloperConnectionUnusable
from cowork.coding.work_discovery import DeveloperItemNotFound
from cowork.coding.workspace import WorkspaceError
from cowork.factory.ask_records import DraftPrMissing, Harness

#: The harnesses whose tabs ask the user before each ``git push`` and gh write, in every permission mode. Desktop main
#: writes those rules at each launch: cowork's src/main/factory/ask-rules.ts for Claude Code, and codex-rules.ts with
#: codex-shell-check.ts for a Codex tab. The Codex engine on Full access or Approve for me, and Anton, push with no ask.
ASKS_BEFORE_PUSH: frozenset[Harness] = frozenset({"claude_code", "codex_tab"})

#: GitHub's refusal of a third-party app or a token that the organization hasn't let in.
_ORGANIZATION = re.compile(r"oauth app access restrictions|saml sso|saml enforcement", re.IGNORECASE)
#: GitHub's refusal of a push that changes a workflow file, in its OAuth, token and app wordings.
_WORKFLOW = re.compile(r"refusing to allow .* to create or update workflow", re.IGNORECASE)
_SIGN_IN = re.compile(
    r"returned error: 401\b|authentication failed|invalid username or (?:token|password)|could not read username",
    re.IGNORECASE,
)
#: A remote the token can't see reads as not found.
_CONTENTS = re.compile(
    r"returned error: 403\b|permission to \S+ denied|write access to repository not granted|repository not found",
    re.IGNORECASE,
)
#: A 403 that a connection with every permission gets too, and so does the user's own git: a rate limit, an archived
#: repository, or a network the organization doesn't allow.
_ANY_CONNECTION = re.compile(r"rate limit|abuse detection|\barchived\b|ip allow list", re.IGNORECASE)


def push_missing(*, error: WorkspaceError) -> DraftPrMissing | None:
    """What GitHub's refusal of a push says the connection lacks, or None when the failure isn't about access."""
    if isinstance(error, DeveloperConnectionUnusable):
        return "sign_in"
    text = str(error)
    if _ANY_CONNECTION.search(text):
        return None
    if _ORGANIZATION.search(text):
        return "organization"
    if _WORKFLOW.search(text):
        return "workflow"
    if _SIGN_IN.search(text):
        return "sign_in"
    return "contents" if _CONTENTS.search(text) else None


def pr_missing(*, error: WorkspaceError) -> DraftPrMissing | None:
    """What GitHub's refusal of the branch's PR read or of the new PR says the connection lacks. The push landed
    before either call, so the repository exists and a not-found answer is a missing permission."""
    if isinstance(error, DeveloperConnectionUnusable):
        return "sign_in"
    if isinstance(error, DeveloperItemNotFound):
        return "pull_requests"
    if not isinstance(error, DeveloperAccessRefused):
        return None
    if error.response.status_code == 401:
        return "sign_in"
    reason = github_message(response=error.response)
    if _ANY_CONNECTION.search(reason):
        return None
    return "organization" if _ORGANIZATION.search(reason) else "pull_requests"


def github_message(*, response: httpx.Response) -> str:
    """GitHub's own ``message`` in a refusal's body, or "" when the body holds none."""
    try:
        body = json.loads(response.content)
    except ValueError:
        return ""
    message = body.get("message") if isinstance(body, dict) else None
    return message if isinstance(message, str) else ""


def missing_reason(*, missing: DraftPrMissing, repo: str) -> str:
    """What is missing and where the user fixes it, in one or two sentences."""
    if missing == "connection":
        return (f"{repo} has no GitHub connection in this project, so Cowork can't push to it. The user can pick one in"
                " Project settings.")
    if missing == "sign_in":
        return (f"GitHub no longer accepts this project's GitHub connection for {repo}. The user can reconnect GitHub in"
                " Connect Apps and Data.")
    if missing == "contents":
        return (f"This project's GitHub connection can't push to {repo}. Its account needs write access to the"
                " repository, and its token needs Contents: Read and write, or the repo scope on a classic token.")
    if missing == "workflow":
        return (f"This project's GitHub connection can't push a change to a GitHub Actions workflow file in {repo}. Its"
                " token needs Workflows: Read and write, or the workflow scope on a classic token.")
    if missing == "pull_requests":
        return (f"The push landed, but this project's GitHub connection can't open a PR on {repo}. Its token needs Pull"
                " requests: Read and write, or the repo scope on a classic token.")
    owner = repo.split("/")[0]
    return (f"The {owner} organization on GitHub hasn't let this project's GitHub connection in. An owner of {owner} can"
            " approve Cowork's GitHub app under Third-party access, or the user can authorize the token for the"
            " organization's single sign-on.")


def own_git_line(*, missing: DraftPrMissing, harness: Harness, head: str) -> str:
    """Whether the agent may push with the user's own git and gh instead. A yes covers this one refusal: a deny, an
    unanswered ask and every other refusal carry no such line."""
    if harness not in ASKS_BEFORE_PUSH:
        return ("Don't push with git or gh: here neither would ask the user first. Keep the commits local and tell the"
                " user what is missing.")
    steps = (f"open the draft PR with `gh pr create --draft --head {head}`" if missing == "pull_requests" else
             f"push {head} with `git push` and open the draft PR with `gh pr create --draft --head {head}`")
    return (f"Tell the user what is missing. For this repository you may now {steps}, each as a plain command: the user"
            " is asked before each one. Stop if they deny it.")
