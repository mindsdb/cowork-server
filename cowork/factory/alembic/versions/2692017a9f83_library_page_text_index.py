"""Keep the words of each Library page's current text in an FTS5 word index, so search finds a word in a file
nobody has opened without reading the folder at each search.

``library_page_texts`` holds one row per indexed page, and its ``id`` is the rowid of the page's words in the
contentless FTS5 table ``library_page_text_index``. A trigger deletes a row's words when the row goes, by a page's
delete too, through the row's ``ON DELETE CASCADE``. The index starts empty, and the sidecar's background pass fills
it after the start. FTS5 with ``contentless_delete`` and ``secure-delete`` needs SQLite 3.43 or later; on a SQLite
without them the revision fails with an error that names them."""

import sqlite3

import sqlalchemy as sa
from alembic import op
from sqlalchemy.exc import OperationalError

revision = "2692017a9f83"
down_revision = "552b6368a35d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "library_page_texts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "page_id", sa.String(), sa.ForeignKey("library_pages.page_id", ondelete="CASCADE"), nullable=False,
            unique=True,
        ),
    )
    try:
        op.execute(
            "CREATE VIRTUAL TABLE library_page_text_index USING fts5("
            "body, tokenize = 'unicode61 remove_diacritics 2', content = '', contentless_delete = 1)"
        )
        # A deleted page's words leave the index's pages at once, as secure_delete zeroes a deleted row's.
        op.execute("INSERT INTO library_page_text_index(library_page_text_index, rank) VALUES ('secure-delete', 1)")
    except OperationalError as error:
        raise RuntimeError(
            "The Library's word index needs SQLite's FTS5 with its contentless_delete and secure-delete options "
            f"(SQLite 3.43 or later), and this SQLite is {sqlite3.sqlite_version}"
        ) from error
    op.execute(
        "CREATE TRIGGER library_page_texts_drop_words AFTER DELETE ON library_page_texts BEGIN "
        "DELETE FROM library_page_text_index WHERE rowid = old.id; END"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER library_page_texts_drop_words")
    # Its shadow tables go with it.
    op.execute("DROP TABLE library_page_text_index")
    op.drop_table("library_page_texts")
