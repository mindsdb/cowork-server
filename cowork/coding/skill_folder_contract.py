"""The refusals of the team skill folder routes: a folder source's status, and the read and write of a team skill's
files in the source's own folder (``cowork.coding.skill_folder``).

Mirrored in cowork's ``src/renderer/cowork/code/skillFolderContract.ts``: each code there and its status.
"""

from __future__ import annotations

from enum import StrEnum


class SkillFolderRefusal(StrEnum):
    """Why a team skill folder route refused. The coding router answers the code in ``X-MindsHub-Error-Code``."""

    #: No source has that id.
    SOURCE_NOT_FOUND = "skill_source_not_found"
    #: The source's clone in Cowork's store is gone, so Cowork can't list the source's team skills until the person
    #: reconnects the source in Project settings.
    SOURCE_UNAVAILABLE = "skill_source_unavailable"
    #: No library item has that id, or the item isn't a team skill.
    ITEM_NOT_FOUND = "skill_item_not_found"
    #: The source is a Git URL source, so there is no folder on this computer to read or edit.
    SOURCE_NOT_FOLDER = "skill_source_not_folder"
    #: The source's folder is gone, isn't a Git working tree, or its history lacks the source's applied revision.
    FOLDER_UNAVAILABLE = "skill_folder_unavailable"
    #: A read of the skill folder or one of its files failed for another reason than nothing being there, such as
    #: no permission or an I/O error. The person checks that they can open the folder, then reopens the editor.
    FOLDER_UNREADABLE = "skill_folder_unreadable"
    #: Git couldn't make one of the folder status's reads: the branch, the uncommitted changes, or the source's
    #: branch. A later try can succeed.
    FOLDER_GIT_UNREADABLE = "skill_folder_git_unreadable"
    #: The path isn't one of the files the read lists: it leaves the skill folder, has a dot segment, or passes
    #: through a link.
    FILE_NOT_LISTED = "skill_file_not_listed"
    #: The file on disk no longer holds the bytes the write's ``base_sha256`` names.
    FILE_CHANGED = "skill_file_changed"
    #: The content isn't UTF-8, holds a NUL, or passes the Skills Library's byte cap.
    FILE_INVALID = "skill_file_invalid"
    #: The folder refused the write: no permission, a read-only volume, or no room left. A later try can land once
    #: the person fixes the folder.
    FILE_UNWRITABLE = "skill_file_unwritable"


#: The HTTP status each refusal answers with.
SKILL_FOLDER_REFUSAL_STATUS: dict[SkillFolderRefusal, int] = {
    SkillFolderRefusal.SOURCE_NOT_FOUND: 404,
    SkillFolderRefusal.SOURCE_UNAVAILABLE: 409,
    SkillFolderRefusal.ITEM_NOT_FOUND: 404,
    SkillFolderRefusal.SOURCE_NOT_FOLDER: 409,
    SkillFolderRefusal.FOLDER_UNAVAILABLE: 409,
    SkillFolderRefusal.FOLDER_UNREADABLE: 409,
    SkillFolderRefusal.FOLDER_GIT_UNREADABLE: 503,
    SkillFolderRefusal.FILE_NOT_LISTED: 404,
    SkillFolderRefusal.FILE_CHANGED: 409,
    SkillFolderRefusal.FILE_INVALID: 422,
    SkillFolderRefusal.FILE_UNWRITABLE: 409,
}

#: What each refusal says, in the detail of its answer.
SKILL_FOLDER_REFUSAL_MESSAGE: dict[SkillFolderRefusal, str] = {
    SkillFolderRefusal.SOURCE_NOT_FOUND: "That skill source isn't in the Skills Library.",
    SkillFolderRefusal.SOURCE_UNAVAILABLE: (
        "Cowork can't read this skill source's copy. Reconnect the source in Project settings."
    ),
    SkillFolderRefusal.ITEM_NOT_FOUND: "That team skill isn't in the Skills Library.",
    SkillFolderRefusal.SOURCE_NOT_FOLDER: "This skill source is a Git URL, so it has no folder on this computer to edit.",
    SkillFolderRefusal.FOLDER_UNAVAILABLE: (
        "The skill source's folder is gone, isn't a Git working tree, or no longer holds the revision the "
        "Skills Library applied."
    ),
    SkillFolderRefusal.FOLDER_UNREADABLE: (
        "Cowork can't read the skill's folder. Check that you can open it, then reopen the editor."
    ),
    SkillFolderRefusal.FOLDER_GIT_UNREADABLE: "Cowork couldn't read the Git state of the skill source's folder.",
    SkillFolderRefusal.FILE_NOT_LISTED: "That file isn't one of this skill's editable files.",
    SkillFolderRefusal.FILE_CHANGED: "The file changed on disk since it was read. Reload it and edit again.",
    SkillFolderRefusal.FILE_INVALID: "The content must be UTF-8 text with no NUL, within the Skills Library's size limit.",
    SkillFolderRefusal.FILE_UNWRITABLE: (
        "Cowork couldn't save the file in the skill's folder. Check that the folder is writable and the disk has "
        "room, then try again."
    ),
}


class SkillFolderRefused(Exception):
    """A team skill folder route's refusal, which the coding router answers with the refusal's status
    (``SKILL_FOLDER_REFUSAL_STATUS``) and its code in ``X-MindsHub-Error-Code``."""

    def __init__(self, refusal: SkillFolderRefusal, message: str | None = None) -> None:
        super().__init__(message or SKILL_FOLDER_REFUSAL_MESSAGE[refusal])
        self.refusal = refusal

    @property
    def status(self) -> int:
        return SKILL_FOLDER_REFUSAL_STATUS[self.refusal]
