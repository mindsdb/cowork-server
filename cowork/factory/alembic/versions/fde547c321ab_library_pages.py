"""Keep Library pages, all their versions, and a note for each existing work item."""

import hashlib
import json
import logging
import re
from uuid import NAMESPACE_URL, uuid5

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.sqlite import insert

revision = "fde547c321ab"
down_revision = "27b8942fa371"
branch_labels = None
depends_on = None

# Backfill results must stay stable when an older store is upgraded by a later build.
MAX_BODY_BYTES = 2 * 1024 * 1024


def upgrade() -> None:
    op.create_table(
        "library_pages",
        sa.Column("page_id", sa.String(), primary_key=True),
        *(sa.Column(name, sa.String(), nullable=False) for name in ("owner_user_id", "project_id", "kind", "title", "path")),
        *(sa.Column(name, sa.String()) for name in ("writer_session_id", "writer_flow_agent", "work_item_id", "asked", "docs_artifact_id")),
        sa.Column("head_version", sa.Integer(), nullable=False),
        sa.Column("pending_version", sa.Integer()),
        sa.Column("open_asks", sa.Integer(), nullable=False),
        sa.Column("read_at", sa.DateTime(timezone=True)),
        sa.Column("remind_later", sa.JSON(none_as_null=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_library_project_updated", "library_pages", ["owner_user_id", "project_id", "updated_at"])
    op.create_index("ix_library_writer_match", "library_pages", ["writer_session_id", "project_id", "work_item_id", "title"])
    op.create_index("ix_library_work_item", "library_pages", ["work_item_id"])
    op.create_table(
        "page_blobs", sa.Column("sha256", sa.String(), primary_key=True),
        sa.Column("body", sa.LargeBinary(), nullable=False),
        sa.CheckConstraint("length(body) <= 2097152", name="ck_page_blob_size"),
    )
    op.create_table(
        "page_versions",
        sa.Column("page_id", sa.String(), sa.ForeignKey("library_pages.page_id"), primary_key=True),
        sa.Column("version", sa.Integer(), primary_key=True),
        sa.Column("sha256", sa.String(), sa.ForeignKey("page_blobs.sha256"), nullable=False),
        sa.Column("base_version", sa.Integer()),
        sa.Column("actor", sa.JSON(), nullable=False),
        sa.Column("summary", sa.String()),
        sa.Column("restored_from", sa.Integer()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("version >= 1", name="ck_page_version_positive"),
    )
    # Write only database records here. The startup hook publishes their pending files
    # after Alembic commits, so a rolled-back upgrade cannot leave orphaned notes.
    _backfill(connection=op.get_bind())


def _backfill(*, connection: sa.Connection) -> None:
    # Reflect the schema as it exists at this revision. A later build can upgrade straight
    # from an old work-item store before the Library columns in that build's models exist.
    schema = sa.MetaData()
    items = sa.Table("factory_work_items", schema, autoload_with=connection)
    pages = sa.Table("library_pages", schema, autoload_with=connection)
    versions = sa.Table("page_versions", schema, autoload_with=connection)
    blobs = sa.Table("page_blobs", schema, autoload_with=connection)
    query = sa.select(items.c.id, items.c.owner_user_id, items.c.project_id, items.c.title, items.c.sources, items.c.created_at)
    for item in connection.execute(query.where(items.c.notes_page_id.is_(None))):
        links = "\n".join(source["url"] for source in item.sources)
        markdown = f"{item.title}\n\n{links}" if links else item.title
        body = markdown.encode("utf-8")
        work_item_id = f"wi_{item.id}"
        if len(body) > MAX_BODY_BYTES:
            # The API refusal line names only an exception class, so record the affected
            # ID locally without including the description or URLs in the log.
            logging.getLogger(__name__).error(
                "The work item's Library description exceeds 2 MiB",
                extra={"event": "factory_library_backfill_too_large", "work_item_id": work_item_id},
            )
            raise ValueError(f"Library description exceeds 2 MiB for {work_item_id}")
        # Desktop can restore the pre-migration database after the head file was published.
        # Replaying the same item must publish to the same path as the first upgrade.
        identity = json.dumps([revision, item.owner_user_id, item.project_id, item.id])
        page_id = f"pg_{uuid5(NAMESPACE_URL, identity).hex}"
        slug = re.sub(r"[^a-z0-9]+", "-", item.title.lower()).strip("-")[:80].rstrip("-") or "page"
        path = f"note/{item.created_at.date()}-{slug}-{page_id}.md"
        digest = hashlib.sha256(body).hexdigest()
        connection.execute(insert(blobs).values(sha256=digest, body=body).on_conflict_do_nothing(index_elements=["sha256"]))
        connection.execute(pages.insert().values(
            page_id=page_id, owner_user_id=item.owner_user_id, project_id=item.project_id, title=item.title,
            kind="note", path=path,
            work_item_id=work_item_id, head_version=1, pending_version=1, open_asks=0,
            created_at=item.created_at, updated_at=item.created_at,
        ))
        connection.execute(versions.insert().values(
            page_id=page_id, version=1, sha256=digest, actor={"kind": "user", "id": item.owner_user_id},
            created_at=item.created_at,
        ))
        connection.execute(items.update().where(items.c.id == item.id).values(notes_page_id=page_id))


def downgrade() -> None:
    op.execute("UPDATE factory_work_items SET notes_page_id = NULL WHERE notes_page_id IN (SELECT page_id FROM library_pages)")
    op.drop_table("page_versions")
    op.drop_table("page_blobs")
    op.drop_table("library_pages")
