"""The jobs that start and stop an agent's pod and delete its branch volume, and their answers.

The controller holds the same fields under the same names. cowork-server can't import its package, so both keep the
same file of sample jobs and answers (``tests/turnqueue/agent_pod_jobs.json`` here), and each checks it with its own
models. Change both sides together, and the controller deploys first: it refuses a job with a field it doesn't know.
"""

from __future__ import annotations

import unicodedata
from enum import StrEnum
from itertools import pairwise
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from cowork.factory.contract import EXTRA_FOLDER_MAX_CHARS, EXTRA_FOLDERS_MAX

#: An id as every job carries it. The controller refuses any other spelling.
CanonicalUuid = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$")]
#: The one form of a branch volume's name. An organization's shared storage is named by its bare id, so no job here
#: can name it.
VolumeName = Annotated[str, StringConstraints(pattern=r"^bv-[0-9a-f]{40}$")]
ImageDigest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
BRANCH_MAX_CHARS = 255


def _printable(value: str) -> str:
    if any(unicodedata.category(character) in ("Cc", "Cs") for character in value):
        raise ValueError("must hold no control character and no lone surrogate")
    return value


BranchName = Annotated[str, StringConstraints(min_length=1, max_length=BRANCH_MAX_CHARS), AfterValidator(_printable)]
#: The top folders an extra folder may mount below. None of them holds the agent's home or the branch volume.
EXTRA_FOLDER_ROOTS = ("Users", "Volumes", "folders")


def _folder_name(value: str) -> str:
    if value in (".", "..") or "/" in value or not 1 <= len(_printable(value).encode()) <= 255:
        raise ValueError("must be one folder name")
    return value


def _mount_path(value: str) -> str:
    path = PurePosixPath(value)
    if str(path) != value or path.parts[:1] != ("/",) or len(path.parts) < 3 or path.parts[1] not in EXTRA_FOLDER_ROOTS or ":" in value:
        raise ValueError("must be a normalized path below /Users, /Volumes or /folders")
    for part in path.parts[1:]:
        _folder_name(part)
    return value


class _JobPart(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class AgentPodIds(_JobPart):
    """The four ids that name one agent's pod. A stop with any other id finds no pod, so a pod is always stopped with
    the ids it was started with."""

    agent_id: CanonicalUuid
    organization_id: CanonicalUuid
    #: The agent's author.
    user_id: CanonicalUuid
    project_id: CanonicalUuid


class AgentPodStop(_JobPart):
    """The params of a ``stop`` that frees a branch's volume."""

    #: The controller deletes the agent's pod only when it mounts this volume. An agent has one pod, so it may work on
    #: another branch by the time the stop arrives.
    volume_name: VolumeName


class BranchVolumeRef(_JobPart):
    """The params of a ``delete_volume`` job: the volume, and what its labels must say."""

    name: VolumeName
    work_item_id: CanonicalUuid
    branch: BranchName


class BranchVolumeMount(BranchVolumeRef):
    """The volume a ``start`` mounts."""

    #: True only until the volume's first successful start. After that a missing volume is lost work, so the start
    #: fails with ``volume_missing`` rather than hand the agent an empty one.
    may_create: bool


class ExtraFolderMount(_JobPart):
    """One of a person's folders in a project: its name in storage, and where the agent sees it."""

    name: Annotated[str, AfterValidator(_folder_name)]
    mount_path: Annotated[str, StringConstraints(max_length=EXTRA_FOLDER_MAX_CHARS), AfterValidator(_mount_path)]


class AgentPodParams(_JobPart):
    """The params of a ``start`` job for an agent's pod. Params in the wrong form are refused here, before a hand-off
    stops the holder's pod. What only the cluster knows, such as a missing image or a damaged volume, shows after it."""

    pod_kind: Literal["runtime", "cli"]
    image_digest: ImageDigest
    #: The folders the project saved. Its Library folder is not one of them: a launch leaves it out here.
    extra_folders: tuple[ExtraFolderMount, ...] = Field(default=(), max_length=EXTRA_FOLDERS_MAX)
    #: None sends no field at all, which an older controller takes.
    branch_volume: BranchVolumeMount | None = None

    @model_validator(mode="after")
    def _folders_stay_apart(self) -> AgentPodParams:
        if len({folder.name for folder in self.extra_folders}) != len(self.extra_folders):
            raise ValueError("two extra folders share a name")
        # Sorted by parts, a path that is or holds another comes right before it.
        paths = sorted(PurePosixPath(folder.mount_path).parts for folder in self.extra_folders)
        if any(inner[:len(outer)] == outer for outer, inner in pairwise(paths)):
            raise ValueError("one extra folder's mount path is, or holds, another's")
        return self


class BranchVolumeMounted(BaseModel):
    name: VolumeName
    result: Literal["created", "found"]
    #: The zone the pod runs in, which is the volume's; None when the pod carries no zone.
    zone: str | None = None


class AgentPodStarted(BaseModel):
    """The answer to a ``start`` whose pod is ready."""

    result: Literal["created", "reused", "replaced"]
    pod_name: str
    pod_kind: Literal["runtime", "cli"]
    image_digest: ImageDigest
    branch_volume: BranchVolumeMounted | None = None


class AgentPodStopped(BaseModel):
    """The answer to a ``stop``. It comes once the delete is accepted, and the pod's processes can run 30 s more."""

    #: False when the ids name no pod, or one that mounts another volume than the ``stop`` named. For a holder's
    #: recorded ids both are normal.
    pod_deleted: bool


class BranchVolumeDeleted(BaseModel):
    """The answer to a ``delete_volume``, once the volume is gone."""

    #: False when it was already gone, which is a success too.
    volume_deleted: bool


class PodJobFailure(BaseModel):
    """An ``error`` answer."""

    error: str = Field(default="")
    #: A ``PodJobReason``, or one this build doesn't know. None when the job ended early, or when the controller
    #: doesn't know the job at all.
    reason: str | None = None


class PodJobReason(StrEnum):
    """The reasons a caller can act on, as ``PodJobFailure.reason`` spells them."""

    INVALID_PARAMS = "invalid_params"
    #: A volume or a pod under the name belongs to another agent, work item or organization.
    IDENTITY_MISMATCH = "identity_mismatch"
    TIMEOUT = "timeout"
    API_ERROR = "api_error"
    #: The volume or its disk isn't there, and the start may not create it. Its files are lost.
    VOLUME_MISSING = "volume_missing"
    #: The volume is being deleted, or isn't one this contract makes. Its files may still be there.
    VOLUME_UNUSABLE = "volume_unusable"
    #: Another pod still holds the volume.
    VOLUME_HELD = "volume_held"
    #: A pod still mounts the volume that a ``delete_volume`` names.
    IN_USE = "in_use"
