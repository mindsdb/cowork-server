"""Store a findings page directly, for ask tests that open the page's questions themselves."""

from datetime import UTC, datetime

from cowork.factory.library import save_body_blob
from cowork.factory.library_contracts import path_key
from cowork.factory.models import LibraryPageRow, PageVersionRow
from cowork.factory.write_path import write_transaction


def store_findings_page(*, db_uri: str, page_id: str, owner: str, project: str, keys: tuple[str, ...] = ("q1",),
                        question: str, writer: str | None = None) -> str:
    """A findings page at version 1 whose "Needs your word" holds an open item for each key.

    It goes in without ``_save_version``, so no ask opens for its items: the
    test opens its own, as the sidecar's read would. Returns its Markdown."""
    markdown = "\n".join(["## Needs your word", "", *(f"- [{key}] {question}" for key in keys), ""])
    at = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        session.add(LibraryPageRow(
            page_id=page_id, owner_user_id=owner, project_id=project, kind="findings", title="Findings",
            path=f"findings/{page_id}.md", path_key=path_key(path=f"findings/{page_id}.md"), writer_session_id=writer, writer_flow_agent=None, work_item_id=None,
            head_version=1, pending_version=None, created_at=at, updated_at=at,
        ))
        session.flush()
        session.add(PageVersionRow(
            page_id=page_id, version=1, sha256=save_body_blob(session=session, body=markdown.encode()),
            actor={"kind": "session", "id": writer}, base_version=None, created_at=at,
        ))
    return markdown
