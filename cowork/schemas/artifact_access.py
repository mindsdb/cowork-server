"""Wire shapes of an artifact's sharing: the access a publish takes, one save
of the Share dialog included (ArtifactAccessRequest), the access state the
owner reads back (ArtifactAccessView) or a publish answers
(ArtifactPublishResult), who anyone who may preview it sees it shared with
(ArtifactSharedAudienceView), what Stop sharing answers (UnpublishResult), and the
part of an artifact's card the desktop's GET /api/v1/artifacts/status answers
(ArtifactStatusView).

Who a restricted artifact is shared with goes by MindsHub's artifact rule
names (cowork.services.sharing_contract.AudienceField). The access state is
camelCase on the wire, as every response model here is.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, model_validator
from pydantic_core import ErrorDetails

from cowork.models.artifact_owner_choice import AccessMode
from cowork.models.published_page import PageClaim
from cowork.schemas.base import CamelRequest, CamelResponse
from cowork.services.sharing_contract import AudienceField

if TYPE_CHECKING:
    from cowork.schemas.artifact_card import ArtifactCard
    from cowork.services.artifact_access import ArtifactRule

# anton's publisher's name for the people outside the organization, by
# address: what AudienceField.ALLOWED_EMAILS is called in the access it reads.
PUBLISHER_EMAILS_FIELD = "emails"
# ArtifactAccessRequest's "Notify people", which applies to one save and is
# never part of the access a publish stores.
NOTIFY_FIELD = "notify"
# ArtifactAccessRequest's roles: each principal of a restricted audience's
# role (cowork.services.sharing_contract.ShareRole), which MindsHub's rule
# stores as ``principal_roles``. anton's publisher knows none.
ROLES_FIELD = "roles"
_ALLOWED_EMAILS_REFUSAL = (
    f"{PUBLISHER_EMAILS_FIELD} is not an access field; send {AudienceField.ALLOWED_EMAILS}."
)
# A website is open to everyone at its own address, so a save of one carries
# its mode alone.
_WEBSITE_EXCLUDED_FIELDS = (
    "password", "allowed_emails", "org_allowed", "allowed_team_ids", "allowed_user_ids", "owner_only", NOTIFY_FIELD,
    ROLES_FIELD,
)
WEBSITE_FIELDS_REFUSAL = (
    "A public website is open to everyone: send its mode alone, with no password, people, teams or notify."
)
ROLES_RESTRICTED_REFUSAL = "roles apply only to an artifact shared with specific people (mode restricted)."


class ShareNotifyRequest(CamelRequest):
    """The people a save added and chose to tell ("Notify people"): people in
    the organization by user id, and anyone else by address. MindsHub emails
    them, for this save only."""

    user_ids: list[str] = Field(default_factory=list)
    emails: list[str] = Field(default_factory=list)


class ArtifactAccessRequest(CamelRequest):
    """The access one publish of an artifact takes
    (cowork.services.publish.publish_artifact): a save of its Share dialog
    (PUT .../access), and what every other caller builds: the desktop
    publish route and the agent's publish tool from what they were asked,
    and a live sync, an autopublish or an update from the access the
    artifact keeps (publish.kept_access).

    ``mode`` is who the link opens for; a password save carries
    ``password``. A restricted save names its audience under MindsHub's
    artifact rule names: ``org_allowed``, ``allowed_team_ids`` and
    ``allowed_user_ids`` (MindsHub mode only), and ``allowed_emails`` for
    people outside the organization. In MindsHub mode a field the save
    leaves out (None) keeps what the artifact's rule holds. ``owner_only``
    keeps a rule that names nobody restricted to its owner. ``notify`` names
    the people a Share dialog save added and chose to tell; it is never
    stored, and the publish takes it on its own. ``roles`` (MindsHub mode, a
    restricted save by its owner only) gives each principal of the audience
    its role by principal key (``user:<id>``, ``team:<id>``,
    ``email:<address>``, ``org``): ``viewer`` or ``commenter``, on a doc
    ``editor`` too, and ``commenter`` for one it leaves out; None keeps the roles the rule holds
    (cowork.services.sharing_contract.checked_roles). A website (MindsHub mode only)
    carries ``mode`` alone; ``confirmed_by_owner`` is not a field here, so a
    client or an entry that carries it changes nothing.

    Any other field is ignored, except a top-level ``emails`` (anton's name
    for the outside addresses), which an app tab from an older build still
    sends: it is refused, so that tab can't shrink an audience unnoticed.
    anton's own access reads in with of_publisher, and leaves with
    publisher_access.
    """

    mode: AccessMode | None = None
    password: str | None = None
    allowed_emails: list[str] | None = None
    org_allowed: bool | None = None
    allowed_team_ids: list[str] | None = None
    allowed_user_ids: list[str] | None = None
    owner_only: bool | None = None
    notify: ShareNotifyRequest | None = None
    roles: dict[str, str] | None = None

    @model_validator(mode="before")
    @classmethod
    def _refuse_the_publishers_emails(cls, data: Any) -> Any:
        if isinstance(data, dict) and PUBLISHER_EMAILS_FIELD in data:
            raise ValueError(_ALLOWED_EMAILS_REFUSAL)
        return data

    @model_validator(mode="after")
    def _website_takes_its_mode_alone(self) -> ArtifactAccessRequest:
        if self.mode is AccessMode.WEBSITE and any(
            getattr(self, name) is not None for name in _WEBSITE_EXCLUDED_FIELDS
        ):
            raise ValueError(WEBSITE_FIELDS_REFUSAL)
        if self.roles is not None and self.mode is not AccessMode.RESTRICTED:
            raise ValueError(ROLES_RESTRICTED_REFUSAL)
        return self

    @property
    def restricted(self) -> bool:
        return self.mode is AccessMode.RESTRICTED

    @classmethod
    def of_publisher(cls, access: Mapping[str, Any]) -> ArtifactAccessRequest:
        """``access`` in anton's publisher's shape (``mode``, ``password``,
        ``emails``, ``org_allowed``, ``owner_only``), as anton's
        access_from_owner_side rebuilds it from an entry and the desktop
        publish route takes it, read as this model: its ``emails`` under
        ``allowed_emails``. anton's shape has no roles, so none is read: the
        pod can write the entry this is rebuilt from."""
        fields = dict(access)
        fields.pop(ROLES_FIELD, None)
        if PUBLISHER_EMAILS_FIELD in fields:
            fields[AudienceField.ALLOWED_EMAILS.value] = fields.pop(PUBLISHER_EMAILS_FIELD)
        return cls.model_validate(fields)

    def publisher_access(self) -> dict[str, Any]:
        """This access as anton's publisher reads it: the fields it sets,
        ``allowed_emails`` under the publisher's ``emails``, and never
        ``notify`` or ``roles``. publish_artifact hands it over once, at the
        call into anton's resolve_access."""
        access = self.model_dump(mode="json", exclude_none=True, exclude={NOTIFY_FIELD, ROLES_FIELD})
        if AudienceField.ALLOWED_EMAILS in access:
            access[PUBLISHER_EMAILS_FIELD] = access.pop(AudienceField.ALLOWED_EMAILS)
        return access


# Only the owner: restricted with nobody named. `owner_only` is what keeps
# anton's resolve_access from reading an empty restricted list as public.
OWNER_ONLY_ACCESS = ArtifactAccessRequest(mode=AccessMode.RESTRICTED, allowed_emails=[], owner_only=True)


# How each kind of wrong value reads to the person, by pydantic's error type.
_WRONG_TYPE = {
    "list_type": "must be a list",
    "dict_type": "must be an object",
    "model_type": "must be an object",
    "model_attributes_type": "must be an object",
    "string_type": "must be text",
    "bool_type": "must be true or false",
    "bool_parsing": "must be true or false",
}


def access_refusal(errors: Iterable[ErrorDetails]) -> str:
    """Why an access object isn't an ArtifactAccessRequest, from its
    validation ``errors``, located from inside the object: each error as a
    sentence, a validator's own message as it is, else the field and what is
    wrong with it. What PUT .../access answers as its 400."""
    reasons: list[str] = []
    for error in errors:
        cause = (error.get("ctx") or {}).get("error")
        if error["type"] == "value_error" and cause is not None:
            reasons.append(str(cause))
            continue
        where = ".".join(str(part) for part in error["loc"]) or "access"
        wrong = _WRONG_TYPE.get(error["type"])
        reasons.append(f"{where} {wrong}." if wrong else f"{where}: {error['msg']}.")
    return " ".join(dict.fromkeys(reasons))


class ArtifactAudienceView(CamelResponse):
    """Who a restricted artifact is shared with, under the app's names.
    ``ownerOnly`` is a restricted rule that names nobody. ``roles`` is each
    principal's role by principal key (ArtifactRule.roles)."""

    access_emails: list[str] = Field(default_factory=list)
    org_allowed: bool = False
    owner_only: bool = False
    allowed_team_ids: list[str] = Field(default_factory=list)
    allowed_user_ids: list[str] = Field(default_factory=list)
    roles: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def of(cls, rule: ArtifactRule | None) -> ArtifactAudienceView:
        """Who ``rule`` shares with; nobody for None (a publish that isn't
        restricted)."""
        if rule is None:
            return ArtifactAudienceView()
        return ArtifactAudienceView(
            access_emails=list(rule.allowed_emails),
            org_allowed=rule.org_allowed,
            owner_only=rule.names_nobody,
            allowed_team_ids=list(rule.allowed_team_ids),
            allowed_user_ids=list(rule.allowed_user_ids),
            roles=rule.roles(),
        )


class ArtifactAccessView(CamelResponse):
    """An artifact's access state for its owner: the Share dialog's GET
    .../access and the artifact card's access fields. The plaintext password
    and the email list are the owner's only, so only the owner is answered
    with them.

    Who a restricted artifact is shared with goes under ArtifactAudienceView's
    names, and all six are None when this server doesn't know it
    (audience_unknown): never an empty audience, which would say the
    artifact is shared with nobody. That is a restricted artifact's state as
    its .published.json says it in MindsHub mode, which keeps no copy of the
    audience (cowork.services.artifacts.published_access_view), so its card
    answers null for each of them it carries. GET .../access reads
    MindsHub's rule for a restricted artifact (restricted_to), so it never
    answers None."""

    access_emails: list[str] | None = Field(default_factory=list)
    org_allowed: bool | None = False
    owner_only: bool | None = False
    allowed_team_ids: list[str] | None = Field(default_factory=list)
    allowed_user_ids: list[str] | None = Field(default_factory=list)
    roles: dict[str, str] | None = Field(default_factory=dict)
    access_mode: AccessMode = AccessMode.PUBLIC
    access_protected: bool = False
    access_password: str = ""
    # The key the renderer addresses comment requests by; "" when
    # unpublished or published before the key was kept.
    artifact_key: str = ""
    # The live page's id, for the client's sharing analytics; "" without one.
    report_id: str = ""
    # Whether the Share dialog offers ``editor``. GET .../access alone tells.
    editor_offered: bool = False

    @classmethod
    def audience_unknown(cls, *, artifact_key: str, report_id: str = "") -> ArtifactAccessView:
        """A restricted artifact whose audience this server doesn't know."""
        return cls(
            access_mode=AccessMode.RESTRICTED,
            artifact_key=artifact_key,
            report_id=report_id,
            access_emails=None,
            org_allowed=None,
            owner_only=None,
            allowed_team_ids=None,
            allowed_user_ids=None,
            roles=None,
        )

    def restricted_to(self, rule: ArtifactRule) -> ArtifactAccessView:
        """This state restricted to ``rule``'s audience: what an artifact
        whose rule MindsHub holds is shared with, whatever its entry says."""
        return ArtifactAccessView(
            access_mode=AccessMode.RESTRICTED,
            artifact_key=self.artifact_key,
            report_id=self.report_id,
            **ArtifactAudienceView.of(rule).model_dump(),
        )


class ArtifactSharedAudienceView(CamelResponse):
    """Who an artifact is shared with, as anyone who may preview it reads it
    (GET .../audience): the read-only "Shared with" panel a non-owner opens.

    Built from the access state the owner's GET .../access answers, less what
    is the owner's alone: never the password (there is no field for it), nor
    the live page's ids. ``names`` says whether the audience is listed: a
    member of the artifact's organization sees the teams, people and
    addresses, and each one's role; anyone else sees only how it is shared
    (the mode and the two flags), with every list and the roles empty."""

    access_mode: AccessMode = AccessMode.PUBLIC
    owner_only: bool = False
    org_allowed: bool = False
    allowed_team_ids: list[str] = Field(default_factory=list)
    allowed_user_ids: list[str] = Field(default_factory=list)
    access_emails: list[str] = Field(default_factory=list)
    roles: dict[str, str] = Field(default_factory=dict)
    names: bool = True

    @classmethod
    def of_access(cls, state: ArtifactAccessView, *, names: bool) -> ArtifactSharedAudienceView:
        """``state``'s audience, its lists only when ``names``. A field the
        state doesn't know (None) reads as none."""
        listed = {
            "allowed_team_ids": list(state.allowed_team_ids or []),
            "allowed_user_ids": list(state.allowed_user_ids or []),
            "access_emails": list(state.access_emails or []),
            "roles": dict(state.roles or {}),
        } if names else {}
        return cls(
            access_mode=state.access_mode,
            owner_only=bool(state.owner_only),
            org_allowed=bool(state.org_allowed),
            names=names,
            **listed,
        )


class ArtifactStatusView(CamelResponse):
    """The published, modified, and access part of an artifact's card that
    the desktop's GET /api/v1/artifacts/status answers, the read the preview
    viewer repeats on every open and window focus. It never carries the
    plaintext password the card holds for its owner: of_card reads none of
    the card's other keys. The defaults answer an artifact that can't be
    found or read.

    The audience fields are the card's. One the card answers null for (a
    restricted artifact whose audience this server doesn't know,
    ArtifactAccessView.audience_unknown) stays null, never an empty
    audience."""

    published_url: str = ""
    modified: bool = False
    access_mode: AccessMode = AccessMode.PUBLIC
    access_protected: bool = False
    access_emails: list[str] | None = Field(default_factory=list)
    org_allowed: bool | None = False
    owner_only: bool | None = False
    # The key the renderer addresses comment requests by; "" when
    # unpublished or published before the key was kept.
    artifact_key: str = ""
    # The live page's id, as on the card; "" without one.
    report_id: str = ""
    # False when no owner record ties the live page to this artifact, so
    # Update shares a new link and Stop sharing leaves this one live. None
    # with no live link, or when that can't be read. Not on the card.
    link_owner_recorded: bool | None = None

    @classmethod
    def of_card(cls, card: ArtifactCard) -> ArtifactStatusView:
        """The status part of ``card`` (cowork.services.artifacts.card_for_folder).
        A field the card doesn't carry reads as the card model's default."""
        return cls.of_access(card, published_url=card.published_url, modified=card.modified)

    @classmethod
    def of_access(
        cls,
        access: ArtifactAccessView | ArtifactCard,
        *,
        published_url: str,
        modified: bool = False,
    ) -> ArtifactStatusView:
        """The status of a file with ``access`` state: a file with no
        metadata.json, which has no card, is never modified. A card carries
        the access view's fields under the same names."""
        return cls(
            published_url=published_url,
            modified=modified,
            access_mode=access.access_mode,
            access_protected=access.access_protected,
            access_emails=access.access_emails,
            org_allowed=access.org_allowed,
            owner_only=access.owner_only,
            artifact_key=access.artifact_key,
            report_id=access.report_id,
        )


class ArtifactPublishResult(ArtifactAudienceView):
    """What a publish answers: the link, who it opens for, and anton's
    publisher's own result (less the bundle it uploaded)."""

    status: Literal["ok"] = "ok"
    url: str
    access_mode: AccessMode = AccessMode.PUBLIC
    access_protected: bool = False
    # The key the renderer addresses comment requests by.
    artifact_key: str = ""
    # The old link, when this publish shared a new one because no owner
    # record names the old page, which stays live with the earlier version.
    replaced_link: str | None = None
    # Whether MindsHub took the request to email the people this save added:
    # None when the save asked to email nobody. Taking the request is not
    # delivery; MindsHub sends the email afterwards.
    notified: bool | None = None
    result: dict[str, Any] = Field(default_factory=dict)
    # Saved connections the backend went without because nobody approved
    # them: metadata.json named them after the approval check.
    unapproved_datasources: list[dict[str, str]] = Field(default_factory=list)


class UnpublishResult(CamelResponse):
    """What Stop sharing answers: whether it took the artifact's page down,
    and, when it left a link live that Cowork can't take down, that link and
    why."""

    status: Literal["ok"] = "ok"
    taken_down: bool
    live_link: str | None = None
    reason: PageClaim | None = None
