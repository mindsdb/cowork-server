"""Index each Library page's words again, now that the word index keeps text in NFC and sets a break token at
punctuation and line breaks between Chinese, Japanese and Korean characters (``cowork.factory.library_text_index``).

The upgrade deletes every ``library_page_texts`` row, and the trigger ``library_page_texts_drop_words`` deletes its
words, so the sidecar's background pass indexes every page again after the start. A page in NFD, such as a file macOS
named, then matches a query typed in NFC."""

from alembic import op

revision = "9423255bc7fe"
down_revision = "2692017a9f83"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DELETE FROM library_page_texts")


def downgrade() -> None:
    """The build before this revision searches the words this one indexes, so they stay."""
