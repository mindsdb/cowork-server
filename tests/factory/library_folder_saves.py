"""A Save that waits for its run, for tests that check what the Save's listing did.

A Save answers once its write commits and lists the folder on a thread of its own (``save_library_folder``). These
helpers wait for that run and answer what the Save answered before it listed on a thread: the setting with the run's
``listed``, ``unlisted_files``, ``unread_folders`` and ``skipped_files``.
"""

from uuid import UUID

import httpx

from cowork.factory.library_folder import (
    ProjectLibraryFolderListing,
    read_library_folder,
    save_library_folder,
)
from cowork.factory.library_folder_runs import library_folder_run, wait_for_library_folder_run

#: How long a test waits for a Save's run, which lists a few files.
RUN_WAIT_SECONDS = 60.0


def run_id(*, db_uri: str, project_id: str) -> int | None:
    run = library_folder_run(db_uri=db_uri, project_id=project_id)
    return None if run is None else run.id


def listing_after_run(*, db_uri: str, project_id: str, before: int | None) -> ProjectLibraryFolderListing:
    """The project's setting once its run ended, with what the run listed. A Save that started no run, such as one
    of the folder the project already has, leaves the run ``before`` names, and answers 0 for each count."""
    run = wait_for_library_folder_run(db_uri=db_uri, project_id=project_id, timeout=RUN_WAIT_SECONDS)
    setting = read_library_folder(db_uri=db_uri, project_id=UUID(project_id)).model_dump()
    if run is None or run.id == before:
        return ProjectLibraryFolderListing(**setting, listed=0)
    return ProjectLibraryFolderListing(
        **setting, listed=run.listed, unlisted_files=run.unlisted_files, unread_folders=run.unread_folders,
        skipped_files=run.skipped_files,
    )


def save_and_list(**save: object) -> ProjectLibraryFolderListing:
    """``save_library_folder``, then the listing its run made (``listing_after_run``)."""
    db_uri, project_id = str(save["db_uri"]), str(save["project_id"])
    before = run_id(db_uri=db_uri, project_id=project_id)
    save_library_folder(**save)  # type: ignore[arg-type]
    return listing_after_run(db_uri=db_uri, project_id=project_id, before=before)


def listed_response(
    *, response: httpx.Response, db_uri: str, project_id: str, before: int | None,
) -> httpx.Response:
    """A Save route's answer, with what its run listed once it ended. Any answer but 200 comes back as it is.
    ``before`` is the id of the project's run before the Save (``run_id``)."""
    if response.status_code != 200:
        return response
    listing = listing_after_run(db_uri=db_uri, project_id=project_id, before=before)
    return httpx.Response(200, json=listing.model_dump(mode="json"), request=response.request)
