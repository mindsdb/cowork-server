"""Keep each Library page file's stamp on its page, so the watcher's first look and the start check compare the stamp
instead of reading a file that hasn't changed.

From this revision on, a listing writes a page with no version (``head_version`` 0) until Cowork first reads its
file. A build before it can't open such a page, so the downgrade deletes each one. Each has no version, tray note,
send or thread, which all need a version, and the previous build's next listing lists its file again, with the
file's bytes as version 1. An archived or reminded page among them comes back listed and without its reminder."""

import sqlalchemy as sa
from alembic import op

revision = "552b6368a35d"
down_revision = "bfcf3693f440"
branch_labels = None
depends_on = None

#: The stamp's columns, in ``FileStamp``'s order, with their types.
_STAMP_COLUMNS = (
    ("file_device", sa.String()),
    ("file_inode", sa.String()),
    ("file_links", sa.Integer()),
    ("file_mode", sa.Integer()),
    ("file_size", sa.BigInteger()),
    ("file_mtime_ns", sa.BigInteger()),
    ("file_ctime_ns", sa.BigInteger()),
)


def upgrade() -> None:
    for name, type_ in _STAMP_COLUMNS:
        op.add_column("library_pages", sa.Column(name, type_, nullable=True))


def downgrade() -> None:
    op.execute("DELETE FROM library_pages WHERE head_version = 0")
    for name, _ in reversed(_STAMP_COLUMNS):
        op.drop_column("library_pages", name)
