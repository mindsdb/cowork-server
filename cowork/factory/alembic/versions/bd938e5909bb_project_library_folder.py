"""Let a Project name its own Library folder, mark where each page's file came
from, key each page's path as APFS compares names, and remember the files
whose listed page was purged."""

import unicodedata

import sqlalchemy as sa
from alembic import op

revision = "bd938e5909bb"
down_revision = "3c7a9e1d5b20"
branch_labels = None
depends_on = None


def _path_key(*, path: str) -> str:
    """``cowork.factory.library_contracts.path_key`` as this revision ships
    it, kept here so the backfill stays the same when a later build changes
    the module."""
    return "/".join(
        unicodedata.normalize("NFC", unicodedata.normalize("NFD", part).casefold()) for part in path.split("/")
    )


def upgrade() -> None:
    op.create_table(
        "factory_project_library_folders",
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("folder", sa.String(4096), nullable=False),
        sa.Column("saved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("over_limit_at", sa.DateTime(timezone=True)),
        sa.Column("over_limit", sa.String()),
        sa.Column("listed_at", sa.DateTime(timezone=True)),
    )
    op.add_column(
        "library_pages", sa.Column("file_origin", sa.String(), nullable=False, server_default="cowork"),
    )
    # SQLite adds a NOT NULL column to a table that has rows only with a
    # default. Every row gets its key below, and the model writes the key of
    # every page it adds.
    op.add_column("library_pages", sa.Column("path_key", sa.String(), nullable=False, server_default=""))
    connection = op.get_bind()
    keys = [
        {"page_id": page_id, "path_key": _path_key(path=path)}
        for page_id, path in connection.exec_driver_sql("SELECT page_id, path FROM library_pages")
    ]
    if keys:
        connection.execute(sa.text("UPDATE library_pages SET path_key = :path_key WHERE page_id = :page_id"), keys)
    op.create_index(
        "ux_library_pages_project_path_key", "library_pages", ["project_id", "path_key"], unique=True,
    )
    op.create_table(
        "library_unlisted_files",
        sa.Column("project_id", sa.String(), primary_key=True),
        sa.Column("path_key", sa.String(), primary_key=True),
        sa.Column("path", sa.String(), nullable=False),
        sa.Column("unlisted_at", sa.DateTime(timezone=True), nullable=False),
    )


#: The pages a listing found in a project's own Library folder.
_LISTED_PAGES = "SELECT page_id FROM library_pages WHERE file_origin = 'folder'"


def _delete_listed_pages() -> None:
    """Delete each page listed from a project's own Library folder, with every
    row that names it. The preceding build places a page's file only at
    ``<kind>/<name>`` in the store's Library folder and raises on any other
    path at start, and without the folder rows no folder holds these pages.
    Migrations run with foreign keys off, so each table is cleared here rather
    than by its cascade. The files stay in the user's folder."""
    op.execute(
        "DELETE FROM library_tray_send_notes "
        f"WHERE send_id IN (SELECT send_id FROM library_tray_sends WHERE page_id IN ({_LISTED_PAGES})) "
        f"OR note_id IN (SELECT note_id FROM library_tray_notes WHERE page_id IN ({_LISTED_PAGES}))"
    )
    for table in ("library_tray_sends", "library_tray_notes", "library_source_requests"):
        op.execute(f"DELETE FROM {table} WHERE page_id IN ({_LISTED_PAGES})")
    # A blob that only these pages' versions name goes with them, as a purge removes it.
    op.execute(
        "DELETE FROM page_blobs "
        f"WHERE sha256 IN (SELECT sha256 FROM page_versions WHERE page_id IN ({_LISTED_PAGES})) "
        "AND NOT EXISTS (SELECT 1 FROM page_versions AS kept WHERE kept.sha256 = page_blobs.sha256 "
        f"AND kept.page_id NOT IN ({_LISTED_PAGES})) "
        "AND NOT EXISTS (SELECT 1 FROM factory_memory_slot_versions AS slot WHERE slot.sha256 = page_blobs.sha256)"
    )
    op.execute(f"DELETE FROM page_versions WHERE page_id IN ({_LISTED_PAGES})")
    op.execute("DELETE FROM library_pages WHERE file_origin = 'folder'")


def _republish_pages_in_own_folders() -> None:
    """Mark each page Cowork made in a project that has its own Library
    folder as waiting for its publish. The preceding build places those
    pages' files in the store's Library folder, where a page copied at the
    Save still has its file from before the Save and a page made since has
    none. Without the mark, that build's start check would keep the older
    file as an ``external`` version on top of the head. With it, the start's
    recovery writes the head there, as a crashed publish's would. A folder
    row's id is the project's UUID as 32 hex digits, and a page's is its
    hyphenated text."""
    op.execute(
        "UPDATE library_pages SET pending_version = head_version "
        "WHERE file_origin = 'cowork' AND head_version > 0 "
        "AND lower(replace(project_id, '-', '')) IN (SELECT lower(project_id) FROM factory_project_library_folders)"
    )


def downgrade() -> None:
    _delete_listed_pages()
    _republish_pages_in_own_folders()
    op.drop_table("library_unlisted_files")
    op.drop_index("ux_library_pages_project_path_key", table_name="library_pages")
    op.drop_column("library_pages", "path_key")
    op.drop_column("library_pages", "file_origin")
    op.drop_table("factory_project_library_folders")
