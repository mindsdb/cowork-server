"""What a publish that asks first would do, and what the person allowed.

publish_artifact works out who a publish opens the page for from its arguments, the page's .published.json entry and,
for an organization, MindsHub's rule, all under the page's publish lock. A caller that must ask a person first passes
a PublishApproval. While that doesn't cover the publish, publish_artifact raises PublishApprovalRequired with a
PublishAsk before anything is uploaded or recorded. The caller shows a card for it and publishes again with what the
person allowed, and the whole ask is compared again under the lock, so a publish that opens the page for other people,
sends other files or connections, or replaces another page isn't made. The contents of the page and its files are not
part of the ask: what goes out is what they hold when the person allows it.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, SecretStr

from cowork.models.artifact_owner_choice import AccessMode
from cowork.services.artifact_access import ArtifactRule


class PublishConnection(BaseModel):
    """A connection whose credentials a full-stack publish uploads."""

    model_config = ConfigDict(frozen=True)

    engine: str
    name: str
    label: str


class PublishAsk(BaseModel):
    """One publish as it would go out now."""

    model_config = ConfigDict(frozen=True)

    #: The artifact's name, which its link shows, or its folder's name.
    title: str
    #: The published file, as ``<folder>/<file>``, or the folder of a full-stack app, as ``<folder>/``.
    page: str
    is_app: bool = False
    #: The files that go out with the page, or all of an app's, by their path in the artifact's folder.
    files: tuple[str, ...] = ()
    mode: AccessMode
    #: Who a restricted page is shared with; None for a page that isn't restricted.
    audience: ArtifactRule | None
    password: SecretStr | None
    #: It goes out through the deployment's shared publish token, not the person's own account.
    shared_account: bool
    #: The live page it replaces; None when it gets a new link.
    report_id: str | None
    #: That page's address in this server's publish history; None when the history doesn't hold it.
    replaces: str | None
    connections: tuple[PublishConnection, ...]
    #: Whether the person hasn't approved sending one of ``connections`` yet.
    new_connections: bool

    @property
    def owner_only(self) -> bool:
        """Whether only the person can open the page. A shared publish token's account isn't theirs."""
        return self.audience is not None and self.audience.names_nobody and not self.shared_account

    @property
    def needs_card(self) -> bool:
        return not self.owner_only or self.new_connections


class PublishApproval(BaseModel):
    """What the person allowed a publish to do. With nothing allowed it covers only a publish that needs no card."""

    model_config = ConfigDict(frozen=True)

    allowed: PublishAsk | None = None
    #: The publish follows an allowed edit of a shared doc, which can rename the doc and change its images. The link's
    #: name, the files and the address on record are then not compared.
    follows_edit: bool = False
    #: Covers nothing, so the publish always stops with its ask.
    asks_only: bool = False

    def covers(self, *, ask: PublishAsk) -> bool:
        if self.asks_only:
            return False
        if not ask.needs_card:
            return True
        allowed = self.allowed
        if allowed is not None and self.follows_edit:
            allowed = allowed.model_copy(update={
                "title": ask.title, "files": ask.files, "replaces": ask.replaces,
            })
        return ask == allowed
